# Checkpointed agent (experimental)

Use `CheckpointedFnCallAgent(..., checkpoint_store=SQLiteCheckpointStore("state.sqlite"))` and call
`agent.run(messages, run_id="job-1")`. Resume with the same inputs, run ID, tool configuration and
generation settings. The memory store is useful for tests; SQLite persists across process restarts.
Only one writer may run or reconcile a given ID at a time. Inspect the stored phase for completion
or budget exhaustion. If a tool starts but its result is not committed, execution stops on resume;
verify its external outcome and call `agent.reconcile_tool("job-1", result)` before continuing.
This does not provide exactly-once execution of external side effects. Protect stored transcripts,
and manage checkpoint retention externally. No change to the default agent.
