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
import pytest
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, GenerationResponse

from qwen_agent.llm import get_chat_model
from qwen_agent.llm.schema import Message


def _response(**message):
    choice = {'message': {'role': 'assistant', **message}}
    response = DashScopeAPIResponse(status_code=200, output={'choices': [choice]})
    return GenerationResponse.from_api_response(response)


@pytest.mark.parametrize('delta_stream', [True, False])
def test_text_stream_without_reasoning(monkeypatch, delta_stream):
    frames = [_response(content='Hello'), _response(content=' world')]
    monkeypatch.setattr(dashscope.Generation, 'call', lambda *args, **kwargs: iter(frames))
    model = get_chat_model({'model': 'qwen-turbo', 'generate_cfg': {'use_raw_api': False}})

    actual = list(model.chat([Message('user', 'Say hello')], delta_stream=delta_stream))

    expected = ['Hello', ' world'] if delta_stream else ['Hello', 'Hello world']
    assert [batch[0].content for batch in actual] == expected
    assert all(batch[0].reasoning_content is None for batch in actual)


def test_delta_stream_keeps_reasoning_when_present(monkeypatch):
    frames = [_response(content='', reasoning_content='Thinking')]
    monkeypatch.setattr(dashscope.Generation, 'call', lambda *args, **kwargs: iter(frames))
    model = get_chat_model({'model': 'qwen-turbo', 'generate_cfg': {'use_raw_api': False}})

    actual = list(model.chat([Message('user', 'Say hello')], delta_stream=True))

    assert [batch[0].reasoning_content for batch in actual] == ['Thinking']
