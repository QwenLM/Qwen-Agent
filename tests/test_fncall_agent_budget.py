from types import SimpleNamespace

from qwen_agent.agents import fncall_agent
from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, USER, FunctionCall, Message


def _agent(responses):
    calls = []
    tools = []
    responses = iter(responses)

    def call_llm(**kwargs):
        calls.append(kwargs)
        return iter([next(responses)])

    def call_tool(name, args, **kwargs):
        tools.append((name, args))
        return 'result'

    agent = SimpleNamespace(function_map={}, _call_llm=call_llm, _call_tool=call_tool,
                            _detect_tool=lambda msg: (msg.function_call is not None,
                                                      'lookup', '{}', None))
    return agent, calls, tools


def _tool_call():
    return Message(role=ASSISTANT, content='', function_call=FunctionCall(name='lookup', arguments='{}'),
                   extra={'function_id': 'call-1'})


def test_budget_exhaustion_preserves_tool_result(monkeypatch):
    monkeypatch.setattr(fncall_agent, 'MAX_LLM_CALL_PER_RUN', 1)
    agent, calls, tools = _agent([[_tool_call()]])
    snapshots = list(FnCallAgent._run(agent, [Message(role=USER, content='lookup')]))
    assert len(calls) == len(tools) == 1
    assert snapshots[-1][-1].role == FUNCTION
    assert snapshots[-1][-1].content == 'result'
    assert snapshots[-1][-1].extra == {'function_id': 'call-1', 'termination_reason': 'max_llm_calls'}
    assert 'termination_reason' not in snapshots[-2][-1].extra


def test_completion_on_last_allowed_call_is_not_exhaustion(monkeypatch):
    monkeypatch.setattr(fncall_agent, 'MAX_LLM_CALL_PER_RUN', 2)
    agent, calls, tools = _agent([[_tool_call()], [Message(role=ASSISTANT, content='done')]])
    final = list(FnCallAgent._run(agent, [Message(role=USER, content='lookup')]))[-1]
    assert len(calls) == 2
    assert len(tools) == 1
    assert final[-1].content == 'done'
    assert not final[-1].extra


def test_zero_budget_reports_exhaustion_without_calling_model(monkeypatch):
    monkeypatch.setattr(fncall_agent, 'MAX_LLM_CALL_PER_RUN', 0)
    agent, calls, tools = _agent([])
    final = list(FnCallAgent._run(agent, [Message(role=USER, content='lookup')]))[-1]
    assert not calls and not tools
    assert final[-1].extra['termination_reason'] == 'max_llm_calls'
