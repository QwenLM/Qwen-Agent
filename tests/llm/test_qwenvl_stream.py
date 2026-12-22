# Copyright 2026 The Qwen team, Alibaba Group. All rights reserved.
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

import dashscope
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, MultiModalConversationResponse

from qwen_agent.llm import get_chat_model
from qwen_agent.llm.schema import Message


def _chunk(content, tool_calls=None):
    message = {'role': 'assistant', 'content': content}
    if tool_calls:
        message['tool_calls'] = tool_calls
    response = DashScopeAPIResponse(status_code=200, output={'choices': [{'message': message}]})
    return MultiModalConversationResponse.from_api_response(response)


def _tool_call(call_id, index, function):
    return {'id': call_id, 'index': index, 'type': 'function', 'function': function}


def test_native_multimodal_stream_preserves_earlier_text(monkeypatch):
    image_url = 'https://example.invalid/diagram.png'
    first_frame = _chunk([{'image': image_url}, {'text': 'Look at'}])
    last_frame = _chunk([{'text': ' the diagram.'}])
    frames = [first_frame, last_frame]
    monkeypatch.setattr(dashscope.MultiModalConversation, 'call', lambda *args, **kwargs: iter(frames))
    model = get_chat_model({'model': 'qwen-vl-max', 'generate_cfg': {'use_raw_api': True}})

    batches = model.chat([Message('user', 'Describe the diagram.')])
    first = next(batches)[0]
    assert first.content[1].text == 'Look at'

    final = next(batches)[0]
    assert final.content[0].image == image_url
    assert final.content[1].text == 'Look at the diagram.'
    assert first.content[0].image == image_url
    assert first.content[1].text == 'Look at'


def test_native_multimodal_stream_preserves_earlier_tool_calls(monkeypatch):
    first_call = _tool_call('lookup-1', 0, {'name': 'lookup_', 'arguments': '{"id":'})
    continuation = _tool_call('', 0, {'name': 'record', 'arguments': ' 42}'})
    second_call = _tool_call('lookup-2', 1, {'name': 'lookup_record', 'arguments': '{"id": 43}'})
    frames = [_chunk([], [call]) for call in (first_call, continuation, second_call)]
    monkeypatch.setattr(dashscope.MultiModalConversation, 'call', lambda *args, **kwargs: iter(frames))
    model = get_chat_model({'model': 'qwen-vl-max', 'generate_cfg': {'use_raw_api': True}})
    functions = [{'name': 'lookup_record', 'description': 'Look up a record', 'parameters': {'type': 'object'}}]

    batches = model.chat([Message('user', 'Read two records.')], functions=functions)
    first = next(batches)[0]
    assert (first.function_call.name, first.function_call.arguments) == ('lookup_', '{"id":')

    final = list(batches)[-1]
    assert [msg.function_call.name for msg in final] == ['lookup_record', 'lookup_record']
    assert [(msg.extra['function_id'], msg.function_call.arguments) for msg in final] == [
        ('lookup-1', '{"id": 42}'),
        ('lookup-2', '{"id": 43}'),
    ]
    assert (first.function_call.name, first.function_call.arguments) == ('lookup_', '{"id":')
