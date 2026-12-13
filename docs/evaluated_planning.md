# Evaluation-driven planning (experimental)

Create versioned strategies with `Strategy.create("v1", {"temperature": 0.1})`.
Use `StrategySelector(baseline)` and `evaluate(candidate, cases, evaluator)` on fixed,
offline fixtures. The evaluator supplies quality, tool quality, latency and token metrics;
it should use mocked or read-only tools and identical test cases for each strategy.
Call `propose(report)` to apply quality and resource gates. Only after human review,
call `approve(candidate.version)` and instantiate `EvaluatedPlanningAgent(..., strategy=selector.active)`.
`rollback()` restores the previous approved strategy for future agent instances.
No autonomous code modification, live experimentation, or automatic approval is performed.
History is in memory; applications needing durable approval records must persist them externally.
