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
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from qwen_agent.llm import get_chat_model


@pytest.fixture
def server():
    peers = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'  # keep-alive

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get('Content-Length', 0)))
            peers.append(self.client_address)
            body = json.dumps({
                'id': 'x',
                'object': 'chat.completion',
                'created': 0,
                'model': 'm',
                'choices': [{
                    'index': 0,
                    'finish_reason': 'stop',
                    'message': {
                        'role': 'assistant',
                        'content': 'hi'
                    }
                }],
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{httpd.server_address[1]}', peers
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize('model_type', ['oai', 'azure'])
def test_consecutive_calls_reuse_one_connection(server, model_type):
    url, peers = server
    cfg = {'model': 'm', 'model_type': model_type, 'model_server': url, 'api_key': 'k'}
    llm = get_chat_model(cfg)

    for _ in range(3):
        rsp = llm.chat([{'role': 'user', 'content': 'hello'}], stream=False)
        assert rsp[-1]['content'] == 'hi'

    assert len(peers) == 3
    assert len(set(peers)) == 1, 'every call opened a new connection instead of reusing the pooled one'
