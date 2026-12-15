# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from types import SimpleNamespace

from qwen_agent.llm.oai import TextChatAtOAI
from qwen_agent.llm.schema import Message


def _chunk(*tool_calls):
    delta = SimpleNamespace(content=None, reasoning_content=None, tool_calls=list(tool_calls))
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def _tool_call(index, call_id=None, name=None, arguments=None):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=call_id, function=function)


def test_chat_stream_keeps_interleaved_parallel_tool_calls_separate():
    llm = object.__new__(TextChatAtOAI)
    llm.model = 'test-model'
    llm.convert_messages_to_dicts = lambda messages: []
    llm._chat_complete_create = lambda **kwargs: iter([
        _chunk(
            _tool_call(0, 'call-0', 'first', '{"a":'),
            _tool_call(1, 'call-1', 'second', '{"b":'),
        ),
        _chunk(
            _tool_call(1, None, None, '2}'),
            _tool_call(0, None, None, '1}'),
        ),
    ])

    responses = list(llm._chat_stream([Message('user', 'run')], False, {}))
    tool_calls = responses[-1]

    assert [call.function_call.name for call in tool_calls] == ['first', 'second']
    assert [call.function_call.arguments for call in tool_calls] == ['{"a":1}', '{"b":2}']


def _collect_tool_calls(chunks):
    llm = object.__new__(TextChatAtOAI)
    llm.model = 'test-model'
    llm.convert_messages_to_dicts = lambda messages: []
    llm._chat_complete_create = lambda **kwargs: iter(chunks)
    return list(llm._chat_stream([Message('user', 'run')], False, {}))[-1]


def test_chat_stream_keeps_late_tool_call_id():
    calls = _collect_tool_calls([
        _chunk(_tool_call(0, None, 'echo', '{')),
        _chunk(_tool_call(0, 'call-0', None, '}')),
    ])
    assert len(calls) == 1
    assert calls[0].function_call.arguments == '{}'
    assert calls[0].extra['function_id'] == 'call-0'


def test_chat_stream_merges_anonymous_fragments_without_indices():
    calls = _collect_tool_calls([
        _chunk(_tool_call(None, None, 'echo', '{')),
        _chunk(_tool_call(None, None, None, '}')),
    ])
    assert len(calls) == 1
    assert calls[0].function_call.name == 'echo'
    assert calls[0].function_call.arguments == '{}'


def test_chat_stream_anonymous_continuation_uses_actual_last_call():
    calls = _collect_tool_calls([
        _chunk(_tool_call(5, 'call-5', 'echo', '{')),
        _chunk(_tool_call(None, None, None, '}')),
    ])
    assert len(calls) == 1
    assert calls[0].function_call.arguments == '{}'


def test_chat_stream_id_only_delta_and_later_function():
    calls = _collect_tool_calls([
        _chunk(SimpleNamespace(index=0, id='call-0', function=None)),
        _chunk(_tool_call(0, None, 'echo', '{}')),
    ])
    assert len(calls) == 1
    assert calls[0].function_call.name == 'echo'
    assert calls[0].extra['function_id'] == 'call-0'


def test_chat_stream_indices_and_id_fallback_do_not_collide():
    calls = _collect_tool_calls([
        _chunk(_tool_call(None, 'fallback', 'first', '{}')),
        _chunk(_tool_call(0, 'indexed', 'second', '{')),
        _chunk(_tool_call(None, 'indexed', None, '}')),
    ])
    assert len(calls) == 2
    assert [call.function_call.name for call in calls] == ['first', 'second']
    assert [call.function_call.arguments for call in calls] == ['{}', '{}']


def test_chat_stream_can_add_index_to_previously_id_only_call():
    calls = _collect_tool_calls([
        _chunk(_tool_call(None, 'call-0', 'echo', '{')),
        _chunk(_tool_call(0, 'call-0', None, '}')),
    ])
    assert len(calls) == 1
    assert calls[0].function_call.arguments == '{}'
