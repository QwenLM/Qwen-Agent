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

from qwen_agent.llm.base import BaseChatModel
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, USER, Message


def _conv(messages):
    return BaseChatModel._conv_qwen_agent_messages_to_oai(messages)


def test_leading_assistant_message_is_kept():
    assert _conv([{'role': ASSISTANT, 'content': 'hi'}]) == [{'role': ASSISTANT, 'content': 'hi'}]


def test_consecutive_assistant_text_is_concatenated():
    out = _conv([
        {'role': USER, 'content': 'q'},
        {'role': ASSISTANT, 'content': 'first'},
        {'role': ASSISTANT, 'content': 'second'},
    ])
    assert out == [
        {'role': USER, 'content': 'q'},
        {'role': ASSISTANT, 'content': 'firstsecond'},
    ]


def test_consecutive_assistant_multimodal_content_is_not_lost():
    out = _conv([
        {'role': ASSISTANT, 'content': [{'text': 'a'}, {'image': 'x'}]},
        {'role': ASSISTANT, 'content': 'b'},
    ])
    assert out == [{'role': ASSISTANT, 'content': [{'text': 'a'}, {'image': 'x'}, {'text': 'b'}]}]


def test_assistant_text_and_function_call_share_one_message():
    out = _conv([
        Message(role=ASSISTANT, content='thought'),
        Message(role=ASSISTANT, content='', function_call={'name': 'fn', 'arguments': '{"a":1}'}),
        {'role': FUNCTION, 'content': '{"ok": true}', 'extra': {'function_id': 'call-1'}},
    ])
    assert out == [{
        'role': ASSISTANT,
        'content': 'thought',
        'tool_calls': [{
            'id': '1',
            'type': 'function',
            'function': {
                'name': 'fn',
                'arguments': '{"a":1}'
            }
        }]
    }, {
        'role': 'tool',
        'content': '{"ok": true}',
        'extra': {
            'function_id': 'call-1'
        },
        'id': 'call-1'
    }]
