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
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, GenerationResponse

from qwen_agent.llm import get_chat_model
from qwen_agent.llm.schema import Message


def _chunk(call_id, function):
    call = {'id': call_id, 'index': 0, 'type': 'function', 'function': function}
    message = {'role': 'assistant', 'content': '', 'tool_calls': [call]}
    response = DashScopeAPIResponse(status_code=200, output={'choices': [{'message': message}]})
    return GenerationResponse.from_api_response(response)


def test_native_tool_stream_preserves_earlier_snapshots(monkeypatch):
    first_chunk = _chunk('lookup-1', {'name': 'lookup_record', 'arguments': '{"id":'})
    last_chunk = _chunk('', {'arguments': ' 42}'})
    frames = [first_chunk, last_chunk]
    monkeypatch.setattr(dashscope.Generation, 'call', lambda *args, **kwargs: iter(frames))
    model = get_chat_model({'model': 'qwen-turbo'})
    functions = [{'name': 'lookup_record', 'description': 'Look up a record', 'parameters': {'type': 'object'}}]

    batches = model.chat([Message('user', 'Look up record 42')], functions=functions)
    first = next(batches)[0]
    assert first.function_call.arguments == '{"id":'

    last = list(batches)[-1][0]

    assert (last.function_call.name, last.function_call.arguments) == ('lookup_record', '{"id": 42}')
    assert first.function_call.arguments == '{"id":'
    assert last.extra['function_id'] == 'lookup-1'
