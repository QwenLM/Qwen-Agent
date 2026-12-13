"""Offline evaluation and explicitly approved planning strategy selection."""
import copy
import json
import math
from dataclasses import dataclass
from typing import Callable, Iterable

from qwen_agent.agents.fncall_agent import FnCallAgent


@dataclass(frozen=True)
class Strategy:
    version: str
    generate_cfg_json: str

    @classmethod
    def create(cls, version, generate_cfg):
        if not version or not isinstance(generate_cfg, dict):
            raise ValueError('A version and generation configuration are required')
        return cls(version, json.dumps(generate_cfg, sort_keys=True, allow_nan=False))

    @property
    def generate_cfg(self):
        return json.loads(self.generate_cfg_json)


@dataclass(frozen=True)
class Metrics:
    quality: float
    tool_quality: float
    latency_ms: float
    tokens: int

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.quality, self.tool_quality, self.latency_ms, self.tokens)):
            raise ValueError('Metrics must be finite')
        if not 0 <= self.quality <= 1 or not 0 <= self.tool_quality <= 1:
            raise ValueError('Quality metrics must be between zero and one')
        if self.latency_ms < 0 or self.tokens < 0:
            raise ValueError('Resource metrics must be nonnegative')


@dataclass(frozen=True)
class Evaluation:
    baseline: Strategy
    candidate: Strategy
    baseline_metrics: tuple
    candidate_metrics: tuple

    @staticmethod
    def mean(metrics, name):
        return sum(getattr(m, name) for m in metrics) / len(metrics)


class StrategySelector:
    """Compare fixed strategies on the same offline cases; never change live agents automatically."""

    def __init__(self, baseline: Strategy):
        self._active = baseline
        self._history = []
        self._proposal = None
        self._versions = {baseline.version: baseline}

    @property
    def active(self):
        return self._active

    def evaluate(self, candidate: Strategy, cases: Iterable,
                 evaluator: Callable[[Strategy, object], Metrics]) -> Evaluation:
        self._proposal = None
        if candidate.version in self._versions and self._versions[candidate.version] != candidate:
            raise ValueError('Strategy versions are immutable')
        if candidate.version == self.active.version:
            raise ValueError('Candidate must have a distinct version')
        self._versions[candidate.version] = candidate
        cases = list(cases)
        if not cases:
            raise ValueError('At least one evaluation case is required')
        baseline_metrics, candidate_metrics = [], []
        for case in cases:
            baseline_metrics.append(evaluator(self.active, copy.deepcopy(case)))
            candidate_metrics.append(evaluator(candidate, copy.deepcopy(case)))
        return Evaluation(self.active, candidate, tuple(baseline_metrics), tuple(candidate_metrics))

    def propose(self, report: Evaluation, *, min_gain=0.0, min_quality=0.8,
                max_latency_ratio=1.2, max_token_ratio=1.2):
        self._proposal = None
        if (report.baseline != self.active or report.candidate == self.active or
                self._versions.get(report.candidate.version) != report.candidate or
                not report.baseline_metrics or len(report.baseline_metrics) != len(report.candidate_metrics)):
            raise ValueError('Invalid or stale evaluation')
        if not all(math.isfinite(v) and v >= 0 for v in
                   (min_gain, min_quality, max_latency_ratio, max_token_ratio)) or min_quality > 1:
            raise ValueError('Invalid evaluation thresholds')
        old, new = report.baseline_metrics, report.candidate_metrics
        avg = report.mean
        passed = (avg(new, 'quality') >= max(min_quality, avg(old, 'quality') + min_gain)
                  and avg(new, 'tool_quality') >= avg(old, 'tool_quality')
                  and avg(new, 'latency_ms') <= avg(old, 'latency_ms') * max_latency_ratio
                  and avg(new, 'tokens') <= avg(old, 'tokens') * max_token_ratio)
        if passed:
            self._proposal = report.candidate
        return passed

    def approve(self, version):
        """An application must call this only after its explicit human approval step."""
        if self._proposal is None or self._proposal.version != version:
            raise ValueError('No matching evaluation-gated proposal')
        self._history.append(self.active)
        self._active = self._proposal
        self._proposal = None
        return self.active

    def rollback(self):
        self._proposal = None
        if not self._history:
            raise ValueError('No approved previous strategy')
        self._active = self._history.pop()
        return self.active


class EvaluatedPlanningAgent(FnCallAgent):
    """Use a fixed, caller-selected planning configuration for an agent instance."""

    def __init__(self, *args, strategy: Strategy, **kwargs):
        super().__init__(*args, **kwargs)
        self.planning_strategy = strategy

    def _call_llm(self, messages, functions=None, stream=True, extra_generate_cfg=None):
        config = self.planning_strategy.generate_cfg
        config.update(extra_generate_cfg or {})
        return super()._call_llm(messages, functions=functions, stream=stream, extra_generate_cfg=config)
