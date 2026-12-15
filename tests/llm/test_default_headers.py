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

import json
from unittest.mock import Mock

import httpx
import openai
import pytest

from qwen_agent.llm.azure import TextChatAtAzure
from qwen_agent.llm.oai import TextChatAtOAI
from qwen_agent.llm.qwenvl_oai import QwenVLChatAtOAI
from qwen_agent.llm.schema import Message


@pytest.mark.parametrize('backend, stream', [
    ('oai', False),
    ('oai', True),
    ('azure', False),
    ('azure', True),
    ('qwenvl_oai', False),
    ('qwenvl_oai', True),
    ('completion', False),
])
@pytest.mark.parametrize('headers', [None, {}, {'X-GW-Authorization': 'test-gateway-token'}])
def test_default_headers_reach_http_requests(monkeypatch, backend, stream, headers):
    requests = []

    def handle(request):
        requests.append(request)
        if backend == 'completion':
            body = {
                'id': 'test',
                'object': 'text_completion',
                'created': 0,
                'model': 'test',
                'choices': [{
                    'index': 0,
                    'text': 'ok',
                    'finish_reason': 'stop'
                }]
            }
        else:
            body = {
                'id': 'test',
                'object': 'chat.completion',
                'created': 0,
                'model': 'test',
                'choices': [{
                    'index': 0,
                    'message': {
                        'role': 'assistant',
                        'content': 'ok'
                    },
                    'finish_reason': 'stop'
                }]
            }
        if stream:
            body['object'] = 'chat.completion.chunk'
            body['choices'][0]['delta'] = body['choices'][0].pop('message')
            payload = 'data: ' + json.dumps(body) + '\n\ndata: [DONE]\n\n'
            return httpx.Response(200, text=payload, headers={'content-type': 'text/event-stream'})
        return httpx.Response(200, json=body)

    clients = []
    client_type = openai.AzureOpenAI if backend == 'azure' else openai.OpenAI

    def create_client(**kwargs):
        client = client_type(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)))
        clients.append(client)
        return client

    factory = Mock(side_effect=create_client)
    monkeypatch.setattr(openai, 'AzureOpenAI' if backend == 'azure' else 'OpenAI', factory)
    cfg = {'model': 'test', 'api_key': 'test-key', 'generate_cfg': {'use_raw_api': False}}
    if backend == 'azure':
        cfg.update(azure_endpoint='https://example.invalid', api_version='2024-06-01')
    else:
        cfg['model_server'] = 'https://example.invalid/v1'
    if headers is not None:
        cfg['default_headers'] = headers.copy()
    model_class = {'azure': TextChatAtAzure, 'qwenvl_oai': QwenVLChatAtOAI}.get(backend, TextChatAtOAI)
    llm = model_class(cfg)
    if headers:
        # The model owns its header configuration even if the caller changes cfg.
        cfg['default_headers']['X-GW-Authorization'] = 'changed-after-init'
    try:
        if backend == 'completion':
            assert llm._complete_create(model='test', prompt='hello').choices[0].text == 'ok'
        else:
            response = llm.chat([Message('user', 'hello')], stream=stream)
            if stream:
                response = list(response)[-1]
            assert response[0].content == 'ok'
        assert len(requests) == 1
        assert requests[0].headers.get('X-GW-Authorization') == (headers or {}).get('X-GW-Authorization')
        assert 'default_headers' not in json.loads(requests[0].content)
        if headers is None:
            assert 'default_headers' not in factory.call_args.kwargs
        else:
            assert factory.call_args.kwargs['default_headers'] == headers
    finally:
        for client in clients:
            client.close()
