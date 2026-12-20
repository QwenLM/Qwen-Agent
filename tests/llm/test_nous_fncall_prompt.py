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

import pytest

from qwen_agent.llm.fncall_prompts.nous_fncall_prompt import NousFnCallPrompt
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, SYSTEM, USER, ContentItem, Message


def test_postprocess_resets_thought_state_across_content_items():
    prompt = NousFnCallPrompt()
    msg = Message(
        role=ASSISTANT,
        content=[
            ContentItem(text='<think>Need weather info.</think>'),
            ContentItem(text='<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>'),
        ],
    )

    out = prompt.postprocess_fncall_messages([msg])
    fn_calls = [m.function_call for m in out if m.function_call is not None]
    assert len(fn_calls) == 1
    assert fn_calls[0].name == 'get_weather'
    assert fn_calls[0].arguments == '{"city": "NYC"}'


def test_postprocess_resets_thought_state_across_messages():
    prompt = NousFnCallPrompt()
    messages = [
        Message(role=ASSISTANT, content=[ContentItem(text='<think>Step 1.</think>Checking.')]),
        Message(
            role=ASSISTANT,
            content=[ContentItem(text='<tool_call>\n{"name": "search", "arguments": {"q": "qwen"}}\n</tool_call>')],
        ),
    ]

    out = prompt.postprocess_fncall_messages(messages)
    fn_calls = [m.function_call for m in out if m.function_call is not None]
    assert len(fn_calls) == 1
    assert fn_calls[0].name == 'search'
    assert fn_calls[0].arguments == '{"q": "qwen"}'


def test_postprocess_keeps_tool_call_inside_think_unparsed():
    prompt = NousFnCallPrompt()
    msg = Message(
        role=ASSISTANT,
        content=[
            ContentItem(text='<think><tool_call>\n{"name": "ignored", "arguments": {}}\n</tool_call></think>'),
            ContentItem(text='<tool_call>\n{"name": "actual", "arguments": {"x": 1}}\n</tool_call>'),
        ],
    )

    out = prompt.postprocess_fncall_messages([msg])
    fn_calls = [m.function_call for m in out if m.function_call is not None]
    assert len(fn_calls) == 1
    assert fn_calls[0].name == 'actual'


@pytest.mark.parametrize('payload', ['123', 'true', '"hello"', '["name", "arguments"]'])
def test_postprocess_ignores_non_dict_json_tool_call(payload):
    prompt = NousFnCallPrompt()
    msg = Message(role=ASSISTANT, content=[ContentItem(text=f'<tool_call>\n{payload}\n</tool_call>')])

    out = prompt.postprocess_fncall_messages([msg])
    assert [m.function_call for m in out if m.function_call is not None] == []


def test_preprocess_handles_leading_function_message():
    prompt = NousFnCallPrompt()
    messages = [
        Message(role=FUNCTION, name='tool_a', content=[ContentItem(text='result_a')]),
        Message(role=FUNCTION, name='tool_b', content=[ContentItem(text='result_b')]),
    ]

    out = prompt.preprocess_fncall_messages(messages=messages, functions=[], lang='en')
    assert out[0].role == SYSTEM
    assert len(out) == 2
    assert out[1].role == USER
    merged = ''.join(item.text for item in out[1].content if item.text is not None)
    assert '<tool_response>\nresult_a\n</tool_response>' in merged
    assert '<tool_response>\nresult_b\n</tool_response>' in merged
