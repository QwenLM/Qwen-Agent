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

from qwen_agent.llm.base import BaseChatModel
from qwen_agent.llm.schema import ASSISTANT, USER, Message


class _FakeCache:

    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value):
        self.store[key] = value


class _FakeModel(BaseChatModel):

    def __init__(self):
        super().__init__(cfg={})
        self.cache = _FakeCache()
        self.calls = 0

    def _chat_stream(self, messages, delta_stream, generate_cfg):
        self.calls += 1
        if delta_stream:
            for fragment in ('Hello', ' from', ' Qwen'):
                yield [Message(role=ASSISTANT, content=fragment)]
        else:
            for text in ('Hello', 'Hello from', 'Hello from Qwen'):
                yield [Message(role=ASSISTANT, content=text)]

    def _chat_no_stream(self, messages, generate_cfg):
        raise NotImplementedError

    def _chat_with_functions(self, messages, functions, stream, delta_stream, generate_cfg, lang):
        raise NotImplementedError


def test_delta_stream_caches_complete_response():
    model = _FakeModel()
    messages = [Message(role=USER, content='hi')]

    fragments = list(model.chat(messages=messages, stream=True, delta_stream=True))
    assert ''.join(batch[0].content for batch in fragments) == 'Hello from Qwen'
    assert model.calls == 1

    # The second identical request must be served the complete response from
    # the cache, not just the final delta fragment (' Qwen').
    cached = list(model.chat(messages=messages, stream=True, delta_stream=True))
    assert model.calls == 1
    assert cached[0][0].content == 'Hello from Qwen'


def test_cumulative_stream_still_caches_complete_response():
    model = _FakeModel()
    messages = [Message(role=USER, content='hi')]

    list(model.chat(messages=messages, stream=True, delta_stream=False))
    assert model.calls == 1

    cached = list(model.chat(messages=messages, stream=True, delta_stream=False))
    assert model.calls == 1
    assert cached[0][0].content == 'Hello from Qwen'
