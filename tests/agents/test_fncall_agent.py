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
from typing import Iterator, List

from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm.base import BaseChatModel
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, FunctionCall, Message
from qwen_agent.tools.base import BaseTool


class _EchoTool(BaseTool):
    name = 'echo_tool'
    description = 'Echo the provided text.'
    parameters = {
        'type': 'object',
        'properties': {
            'text': {
                'type': 'string'
            },
        },
        'required': ['text'],
    }

    def call(self, params, **kwargs) -> str:
        parsed = self._verify_json_format_args(params)
        return json.dumps({'echo': parsed['text']})


class _StubLLM(BaseChatModel):

    def __init__(self, turns: List[List[Message]]):
        super().__init__({'model': 'stub', 'model_type': 'stub'})
        self._turns = list(turns)

    def _chat_stream(self, messages, delta_stream, generate_cfg) -> Iterator[List[Message]]:
        yield self._turns.pop(0)

    def _chat_no_stream(self, messages, generate_cfg) -> List[Message]:
        return self._turns.pop(0)

    def _chat_with_functions(self, messages, functions, stream, delta_stream, generate_cfg, lang):
        return self.chat(messages, functions=functions, stream=stream, delta_stream=delta_stream)

    def chat(self, messages, functions=None, stream=True, delta_stream=False, extra_generate_cfg=None):
        turn = self._turns.pop(0)
        if stream:
            return iter([turn])
        return turn


def test_fncall_agent_handles_tool_call_message_with_none_extra():
    llm = _StubLLM([
        [
            Message(
                role=ASSISTANT,
                content='',
                function_call=FunctionCall(name='echo_tool', arguments='{"text": "hello"}'),
                extra=None,
            )
        ],
        [Message(role=ASSISTANT, content='done')],
    ])
    agent = FnCallAgent(function_list=[_EchoTool()], llm=llm)

    responses = list(agent.run(messages=[{'role': 'user', 'content': 'run echo'}]))
    final = responses[-1]

    assert final[1]['role'] == FUNCTION
    assert final[1]['name'] == 'echo_tool'
    assert json.loads(final[1]['content']) == {'echo': 'hello'}
    assert final[1]['extra'] == {'function_id': '1'}
    assert final[-1]['content'] == 'done'


def test_fncall_agent_preserves_explicit_function_id():
    llm = _StubLLM([
        [
            Message(
                role=ASSISTANT,
                content='',
                function_call=FunctionCall(name='echo_tool', arguments='{"text": "hi"}'),
                extra={'function_id': 'call_42'},
            )
        ],
        [Message(role=ASSISTANT, content='done')],
    ])
    agent = FnCallAgent(function_list=[_EchoTool()], llm=llm)

    responses = list(agent.run(messages=[{'role': 'user', 'content': 'run echo'}]))
    final = responses[-1]

    assert final[1]['role'] == FUNCTION
    assert final[1]['extra'] == {'function_id': 'call_42'}
