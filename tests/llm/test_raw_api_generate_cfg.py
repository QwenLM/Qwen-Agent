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
"""Offline tests: with `use_raw_api`, Qwen-Agent's function-calling options are mapped to native parameters."""

import json

import httpx
import openai
import pytest

from qwen_agent.llm import get_chat_model

FUNCTIONS = [{
    'name': 'get_weather',
    'description': 'Get the weather for a city',
    'parameters': {
        'type': 'object',
        'properties': {
            'city': {
                'type': 'string'
            }
        },
        'required': ['city'],
    },
}]
MESSAGES = [{'role': 'user', 'content': 'Weather in Paris?'}]


@pytest.fixture
def oai_requests(monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        chunk = {
            'id': 'chatcmpl-1',
            'object': 'chat.completion.chunk',
            'created': 0,
            'model': 'qwen3.6-plus',
            'choices': [{
                'index': 0,
                'delta': {
                    'role': 'assistant',
                    'content': 'Sunny.'
                },
                'finish_reason': 'stop'
            }],
        }
        body = f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=body, headers={'content-type': 'text/event-stream'})

    original_init = openai.OpenAI.__init__

    def patched_init(self, *args, **kwargs):
        kwargs['http_client'] = httpx.Client(transport=httpx.MockTransport(handler))
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(openai.OpenAI, '__init__', patched_init)
    return requests


def _oai_llm():
    return get_chat_model({
        'model': 'qwen3.6-plus',
        'model_server': 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
        'api_key': 'test-key',
        'generate_cfg': {
            'use_raw_api': True
        },
    })


@pytest.mark.parametrize('extra_cfg,expected', [
    (dict(function_choice='none'), {
        'tool_choice': 'none'
    }),
    (dict(function_choice='auto'), {
        'tool_choice': 'auto'
    }),
    (dict(function_choice='get_weather'), {
        'tool_choice': {
            'type': 'function',
            'function': {
                'name': 'get_weather'
            }
        }
    }),
    (dict(parallel_function_calls=True), {
        'parallel_tool_calls': True
    }),
    (dict(thought_in_content=True), {}),
])
def test_raw_api_maps_fncall_options(oai_requests, extra_cfg, expected):
    *_, response = _oai_llm().chat(MESSAGES, functions=FUNCTIONS, stream=True, extra_generate_cfg=extra_cfg)

    assert response[-1]['content'] == 'Sunny.'
    body = oai_requests[0]
    assert body['tools'][0]['function']['name'] == 'get_weather'
    for key in ('function_choice', 'parallel_function_calls', 'thought_in_content'):
        assert key not in body
    for key, value in expected.items():
        assert body[key] == value


def test_raw_api_non_stream(oai_requests):
    response = _oai_llm().chat(MESSAGES, functions=FUNCTIONS, stream=False)

    assert isinstance(response, list)
    assert response[-1]['content'] == 'Sunny.'
    assert len(oai_requests) == 1


def test_raw_api_dashscope_native_maps_function_choice(monkeypatch):
    import dashscope
    from dashscope.api_entities.dashscope_response import GenerationResponse

    calls = []

    class _ApiResponse:
        status_code = 200
        request_id = 'req-1'
        code = ''
        message = ''
        headers = {}
        usage = {}
        output = {'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'Sunny.'}}]}

    def fake_call(model, **kwargs):
        calls.append(kwargs)
        return iter([GenerationResponse.from_api_response(_ApiResponse())])

    monkeypatch.setattr(dashscope.Generation, 'call', fake_call)
    llm = get_chat_model({'model': 'qwen-plus', 'model_server': 'dashscope', 'api_key': 'test-key'})
    assert llm.use_raw_api

    response = llm.chat(MESSAGES, functions=FUNCTIONS, stream=False, extra_generate_cfg=dict(function_choice='none'))

    assert response[-1]['content'] == 'Sunny.'
    assert calls[0]['tool_choice'] == 'none'
    assert 'function_choice' not in calls[0]
