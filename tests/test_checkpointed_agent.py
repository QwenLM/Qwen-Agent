import pytest

from qwen_agent.agents import checkpointed_agent as module
from qwen_agent.agents.checkpointed_agent import (CheckpointedFnCallAgent, MemoryCheckpointStore,
                                                  SQLiteCheckpointStore, UncertainToolOutcome)
from qwen_agent.llm.schema import ASSISTANT, USER, FunctionCall, Message


def _agent(store, outputs, tool):
    agent = object.__new__(CheckpointedFnCallAgent)
    agent.checkpoint_store = store
    agent.function_map = {}
    outputs = iter(outputs)
    agent._call_llm = lambda **kwargs: iter([next(outputs)])
    agent._call_tool = tool
    return agent


def _call():
    return Message(role=ASSISTANT, content='', function_call=FunctionCall(name='lookup', arguments='{}'),
                   extra={'function_id': 'one'})


def test_resume_after_committed_tool_does_not_repeat(monkeypatch):
    monkeypatch.setattr(module, 'MAX_LLM_CALL_PER_RUN', 3)
    store = MemoryCheckpointStore()
    inputs = [Message(role=USER, content='lookup')]
    calls = []
    agent = _agent(store, [[_call()]], lambda *args, **kwargs: calls.append(args) or 'value')
    stream = agent._run(inputs, run_id='r')
    next(stream)
    next(stream)
    stream.close()
    resumed = _agent(store, [[Message(role=ASSISTANT, content='done')]], agent._call_tool)
    assert list(resumed._run(inputs, run_id='r'))[-1][-1].content == 'done'
    assert len(calls) == 1
    assert store.load('r')['phase'] == 'complete'


def test_uncertain_tool_requires_reconciliation(monkeypatch):
    monkeypatch.setattr(module, 'MAX_LLM_CALL_PER_RUN', 3)
    store = MemoryCheckpointStore()
    inputs = [Message(role=USER, content='lookup')]

    def fail(*args, **kwargs):
        raise RuntimeError('interrupted')

    agent = _agent(store, [[_call()]], fail)
    with pytest.raises(RuntimeError, match='interrupted'):
        list(agent._run(inputs, run_id='r'))
    with pytest.raises(UncertainToolOutcome):
        list(agent._run(inputs, run_id='r'))
    agent.reconcile_tool('r', 'verified result')
    resumed = _agent(store, [[Message(role=ASSISTANT, content='done')]], fail)
    result = list(resumed._run(inputs, run_id='r'))[-1]
    assert result[-2].content == 'verified result'


def test_sqlite_round_trip(tmp_path):
    path = tmp_path / 'state.sqlite'
    store = SQLiteCheckpointStore(path)
    store.save('r', {'version': 1, 'phase': 'complete'})
    store.close()
    reopened = SQLiteCheckpointStore(path)
    assert reopened.load('r')['phase'] == 'complete'
    reopened.close()
