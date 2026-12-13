import pytest

from qwen_agent.agents.evaluated_planning import Metrics, Strategy, StrategySelector


def _strategies():
    return Strategy.create('v1', {'temperature': 0.1}), Strategy.create('v2', {'temperature': 0.2})


def test_approval_and_rollback():
    baseline, candidate = _strategies()
    selector = StrategySelector(baseline)
    report = selector.evaluate(candidate, ['a', 'b'],
                               lambda strategy, case: Metrics(0.9 if strategy == candidate else 0.8,
                                                              0.9, 10, 20))
    assert selector.propose(report, min_gain=0.05)
    assert selector.active == baseline
    assert selector.approve('v2') == candidate
    assert selector.rollback() == baseline


def test_resource_regression_blocks_approval():
    baseline, candidate = _strategies()
    selector = StrategySelector(baseline)
    report = selector.evaluate(candidate, ['a'],
                               lambda strategy, case: Metrics(0.9, 0.9, 100 if strategy == candidate else 10, 20))
    assert not selector.propose(report)
    with pytest.raises(ValueError):
        selector.approve('v2')


def test_versions_are_immutable_and_invalid_metrics_fail():
    baseline, candidate = _strategies()
    selector = StrategySelector(baseline)
    selector.evaluate(candidate, [1], lambda strategy, case: Metrics(1, 1, 1, 1))
    with pytest.raises(ValueError):
        selector.evaluate(Strategy.create('v2', {}), [1], lambda strategy, case: Metrics(1, 1, 1, 1))
    with pytest.raises(ValueError):
        Metrics(float('nan'), 1, 1, 1)
    config = candidate.generate_cfg
    config['temperature'] = 99
    assert candidate.generate_cfg['temperature'] == 0.2
