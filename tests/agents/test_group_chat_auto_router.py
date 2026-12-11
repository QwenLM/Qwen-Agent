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

from typing import Iterator, List

from qwen_agent.agent import Agent
from qwen_agent.agents.group_chat_auto_router import GroupChatAutoRouter
from qwen_agent.llm.base import BaseChatModel
from qwen_agent.llm.schema import ASSISTANT, USER, Message


class _RecordingLLM(BaseChatModel):

    def __init__(self, reply: str = 'Al'):
        super().__init__({'model': 'stub', 'model_type': 'stub'})
        self.reply = reply
        self.recorded_messages: List[Message] = []

    def _chat_stream(self, messages, delta_stream, generate_cfg) -> Iterator[List[Message]]:
        self.recorded_messages = messages
        yield [Message(role=ASSISTANT, content=self.reply)]

    def _chat_no_stream(self, messages, generate_cfg) -> List[Message]:
        self.recorded_messages = messages
        return [Message(role=ASSISTANT, content=self.reply)]

    def _chat_with_functions(self, messages, functions, stream, delta_stream, generate_cfg, lang):
        return self.chat(messages, functions=functions, stream=stream, delta_stream=delta_stream)

    def chat(self, messages, functions=None, stream=True, delta_stream=False, extra_generate_cfg=None):
        self.recorded_messages = messages
        turn = [Message(role=ASSISTANT, content=self.reply)]
        if stream:
            return iter([turn])
        return turn


class _DummyAgent(Agent):

    def _run(self, messages, lang='en', **kwargs):
        yield [Message(role=ASSISTANT, content='ok', name=self.name)]


def test_auto_router_does_not_merge_speaker_whose_name_is_prefix_of_previous():
    llm = _RecordingLLM(reply='Al')
    alice = _DummyAgent(llm=llm, name='Alice', description='Senior engineer')
    al = _DummyAgent(llm=llm, name='Al', description='Product manager')
    router = GroupChatAutoRouter(llm=llm, agents=[alice, al])

    history = [
        Message(role=ASSISTANT, name='Alice', content='I finished the API.'),
        Message(role=ASSISTANT, name='Al', content='Great, let us ship it.'),
    ]
    list(router.run(messages=history))

    dialogue_prompt = llm.recorded_messages[-1].content
    assert dialogue_prompt == 'Alice: I finished the API.\nAl: Great, let us ship it.'


def test_auto_router_still_merges_consecutive_messages_from_same_speaker():
    llm = _RecordingLLM(reply='Alice')
    alice = _DummyAgent(llm=llm, name='Alice', description='Senior engineer')
    al = _DummyAgent(llm=llm, name='Al', description='Product manager')
    router = GroupChatAutoRouter(llm=llm, agents=[alice, al])

    history = [
        Message(role=USER, name='Alice', content='First line.'),
        Message(role=ASSISTANT, name='Alice', content='Second line.'),
    ]
    list(router.run(messages=history))

    dialogue_prompt = llm.recorded_messages[-1].content
    assert dialogue_prompt == 'Alice: First line.\nSecond line.'
