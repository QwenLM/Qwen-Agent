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

from unittest.mock import Mock

import pytest

from qwen_agent.agents import Assistant
from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm import get_chat_model
from qwen_agent.llm.schema import FunctionCall, Message
from qwen_agent.tools import BaseTool


class EchoTool(BaseTool):
    name = 'echo'
    description = 'Echo a supplied value.'
    parameters = {
        'type': 'object',
        'properties': {
            'value': {
                'type': 'string'
            }
        },
        'required': ['value'],
    }

    def __init__(self):
        super().__init__()
        self.calls = []

    def call(self, params, **kwargs):
        assert 'return_tool_results' not in kwargs
        value = self._verify_json_format_args(params)['value']
        self.calls.append(value)
        return value


def make_agent(agent_class):
    # Construct a real model and tool; mock only model responses, with no service calls.
    llm = get_chat_model({'model': 'test', 'model_server': 'https://example.invalid/v1', 'api_key': 'test'})
    tool = EchoTool()
    return agent_class(llm=llm, function_list=[tool]), tool


@pytest.mark.parametrize('agent_class', [FnCallAgent, Assistant])
@pytest.mark.parametrize('message_type', ['dict', 'message'])
@pytest.mark.parametrize('mode', [None, False, True])
def test_return_tool_results_preserves_batch_and_skips_followup(agent_class, message_type, mode):
    agent, tool = make_agent(agent_class)
    if isinstance(agent, Assistant):
        agent.mem.run = Mock(wraps=agent.mem.run)
    calls = [
        Message(role='assistant',
                content='',
                function_call=FunctionCall(name='echo', arguments='{"value":"first"}'),
                extra={'function_id': 'call-1'}),
        Message(role='assistant',
                content='',
                function_call=FunctionCall(name='echo', arguments='{"value":"second"}'),
                extra={'function_id': 'call-2'}),
    ]
    agent._call_llm = Mock(side_effect=[iter([calls]), iter([[Message('assistant', 'summary')]])])
    messages = [Message('user', 'echo two values')]
    if message_type == 'dict':
        messages = [message.model_dump() for message in messages]
    run_kwargs = {} if mode is None else {'return_tool_results': mode}

    responses = list(agent.run(messages, **run_kwargs))
    result = responses[-1]

    assert tool.calls == ['first', 'second']
    assert agent._call_llm.call_count == (1 if mode else 2)
    tool_results = [message for message in result if message['role'] == 'function']
    assert [message['content'] for message in tool_results] == ['first', 'second']
    assert [message['name'] for message in tool_results] == ['echo', 'echo']
    assert [message['extra']['function_id'] for message in tool_results] == ['call-1', 'call-2']
    assert [message['role'] for message in result] == (['assistant', 'assistant', 'function', 'function'] if mode else
                                                       ['assistant', 'assistant', 'function', 'function', 'assistant'])
    if not mode:
        assert result[-1]['content'] == 'summary'
    assert len(messages) == 1
    if isinstance(agent, Assistant):
        assert 'return_tool_results' not in agent.mem.run.call_args.kwargs


@pytest.mark.parametrize('agent_class', [FnCallAgent, Assistant])
def test_return_tool_results_keeps_normal_answers_without_tools(agent_class):
    agent, tool = make_agent(agent_class)
    agent._call_llm = Mock(return_value=iter([[Message('assistant', 'normal answer')]]))

    result = agent.run_nonstream([Message('user', 'hello')], return_tool_results=True)

    assert result[-1].content == 'normal answer'
    assert agent._call_llm.call_count == 1
    assert tool.calls == []
