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
