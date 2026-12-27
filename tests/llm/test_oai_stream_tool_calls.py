# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

from qwen_agent.llm.oai import TextChatAtOAI
from qwen_agent.llm.schema import Message


def _chunk(tool_call):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[tool_call]))])


def _tool_call(index, call_id=None, name=None, arguments=''):
    return SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def _collect(monkeypatch, chunks):
    llm = TextChatAtOAI({'model': 'gpt-4o-mini', 'api_key': 'x'})
    monkeypatch.setattr(llm, '_chat_complete_create', lambda **kwargs: iter(chunks))
    outputs = list(llm._chat_stream([Message(role='user', content='hi')], delta_stream=False, generate_cfg={}))
    return [(m.function_call['name'], m.function_call['arguments']) for m in outputs[-1] if m.function_call]


def test_interleaved_tool_call_fragments_use_their_index(monkeypatch):
    chunks = [
        _chunk(_tool_call(0, 'call_a', 'get_weather', '{"city":')),
        _chunk(_tool_call(1, 'call_b', 'get_time', '{"tz":')),
        _chunk(_tool_call(0, arguments='"Paris"}')),
        _chunk(_tool_call(1, arguments='"UTC"}')),
    ]

    calls = _collect(monkeypatch, chunks)

    assert calls == [
        ('get_weather', '{"city":"Paris"}'),
        ('get_time', '{"tz":"UTC"}'),
    ]


def test_sequential_tool_call_fragments_still_merge(monkeypatch):
    chunks = [
        _chunk(_tool_call(0, 'call_a', 'get_weather', '{"city":')),
        _chunk(_tool_call(0, arguments='"Paris"}')),
        _chunk(_tool_call(1, 'call_b', 'get_time', '{"tz":')),
        _chunk(_tool_call(1, arguments='"UTC"}')),
    ]

    calls = _collect(monkeypatch, chunks)

    assert calls == [
        ('get_weather', '{"city":"Paris"}'),
        ('get_time', '{"tz":"UTC"}'),
    ]
