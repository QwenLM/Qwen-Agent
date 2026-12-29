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

from qwen_agent.agents import fncall_agent
from qwen_agent.llm.schema import Message


def make_agent(monkeypatch, *streams):
    monkeypatch.setattr(fncall_agent, 'MAX_LLM_CALL_PER_RUN', len(streams))
    agent = fncall_agent.FnCallAgent(llm=Mock(model='test'))
    agent._call_llm = Mock(side_effect=streams)
    agent._call_tool = Mock(return_value='42')
    return agent


def tool_stream():
    return [[Message(role='assistant', content='', function_call={'name': 'read', 'arguments': '{}'},
                     extra={'function_id': 'abc'})]]


@pytest.mark.parametrize('limit', [1, 2])
def test_exhausted_after_tools(monkeypatch, limit):
    agent = make_agent(monkeypatch, *(tool_stream() for _ in range(limit)))
    reasons = []
    chunks = list(agent.run([{'role': 'user', 'content': 'read'}], on_termination=reasons.append))
    assert reasons == ['max_llm_calls_after_tool']
    assert agent._call_llm.call_count == agent._call_tool.call_count == limit
    assert 'on_termination' not in agent._call_tool.call_args.kwargs
    assert [len(chunk) for chunk in chunks] == list(range(1, 2 * limit + 1))
    for result in chunks[-1][1::2]:
        assert result['role'] == 'function'
        assert result['content'] == '42'
        assert result['extra'] == {'function_id': 'abc'}


@pytest.mark.parametrize('limit', [0, 1, 2])
def test_no_output(monkeypatch, limit):
    agent = make_agent(monkeypatch, *([[]] * limit))
    reasons = []
    assert agent.run_nonstream([Message(role='user', content='read')], on_termination=reasons.append) == []
    assert reasons == ['max_llm_calls_no_output']
    assert agent._call_llm.call_count == limit


def test_last_call_completes(monkeypatch):
    answer = [[Message(role='assistant', content=text)] for text in ('4', '42')]
    agent = make_agent(monkeypatch, tool_stream(), answer)
    reasons = []
    chunks = list(agent.run([Message(role='user', content='read')], on_termination=reasons.append))
    assert reasons == ['completed']
    assert [chunk[-1].content for chunk in chunks[-2:]] == ['4', '42']
    assert agent._call_llm.call_count == 2


def test_exhaustion_without_callback(monkeypatch):
    agent = make_agent(monkeypatch, tool_stream(), [])
    result = agent.run_nonstream([Message(role='user', content='read')])
    assert [message.role for message in result] == ['assistant', 'function']
    assert result[-1].content == '42'
    assert agent._call_llm.call_count == 2
