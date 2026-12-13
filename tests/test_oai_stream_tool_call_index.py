from types import SimpleNamespace

from qwen_agent.llm.oai import TextChatAtOAI


def _tool(index, call_id=None, name=None, arguments=None):
    return SimpleNamespace(index=index, id=call_id,
                           function=SimpleNamespace(name=name, arguments=arguments))


def _chunk(*calls):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=calls))])


def test_interleaved_tool_calls_keep_arguments_and_ids(monkeypatch):
    model = TextChatAtOAI({'api_key': 'test'})
    chunks = [
        _chunk(_tool(1, 'second', 'beta', '{"n":')),
        _chunk(_tool(0, 'first', 'alpha', '{"n":')),
        _chunk(_tool(1, arguments='2}'), _tool(0, arguments='1}')),
    ]
    monkeypatch.setattr(model, '_chat_complete_create', lambda **kwargs: iter(chunks))
    snapshots = list(model._chat_stream([], delta_stream=False, generate_cfg={}))
    final = snapshots[-1]
    assert [m.extra['function_id'] for m in final] == ['first', 'second']
    assert [m.function_call.name for m in final] == ['alpha', 'beta']
    assert [m.function_call.arguments for m in final] == ['{"n":1}', '{"n":2}']
    assert snapshots[0][0].function_call.arguments == '{"n":'


def test_single_legacy_tool_without_index(monkeypatch):
    model = TextChatAtOAI({'api_key': 'test'})
    chunks = [_chunk(_tool(None, 'one', 'lookup', None)),
              _chunk(_tool(None, arguments='{}'))]
    monkeypatch.setattr(model, '_chat_complete_create', lambda **kwargs: iter(chunks))
    final = list(model._chat_stream([], delta_stream=False, generate_cfg={}))[-1]
    assert len(final) == 1
    assert final[0].function_call.arguments == '{}'
    assert final[0].extra['function_id'] == 'one'
