import copy

import dashscope
import pytest
from dashscope.api_entities.dashscope_response import (DashScopeAPIResponse, GenerationResponse,
                                                       MultiModalConversationResponse)

from qwen_agent.llm import get_chat_model
from qwen_agent.llm.schema import Message


@pytest.mark.parametrize('model_type,stream,raw', [
    ('qwen_dashscope', True, False),
    ('qwen_dashscope', False, False),
    ('qwen_dashscope', True, True),
    ('qwenvl_dashscope', True, False),
    ('qwenvl_dashscope', False, False),
    ('qwenvl_dashscope', True, True),
])
@pytest.mark.parametrize('continuation', [True, False])
def test_dashscope_partial_message(monkeypatch, model_type, stream, raw, continuation):
    is_vl = model_type == 'qwenvl_dashscope'
    model = 'qwen-vl-max' if is_vl else 'qwen-plus'
    monkeypatch.setattr(dashscope, 'api_key', 'offline-test')
    llm = get_chat_model({
        'model': model,
        'model_type': model_type,
        'api_key': 'offline-test',
        'generate_cfg': {
            'use_raw_api': raw,
        },
    })
    messages = [Message('user', 'Hello'), Message('assistant', 'Hi'), Message('user', 'Complete: the sum is')]
    if continuation:
        messages.append(Message('assistant', 'The sum is'))
    original = copy.deepcopy(messages)
    calls = []

    def fake_call(*args, **kwargs):
        calls.append(kwargs['messages'])
        response_type = MultiModalConversationResponse if is_vl else GenerationResponse
        response = response_type.from_api_response(
            DashScopeAPIResponse(status_code=200,
                                 output={
                                     'choices': [{
                                         'message': {
                                             'role': 'assistant',
                                             'content': [{
                                                 'text': ' 2'
                                             }] if is_vl else ' 2',
                                             'reasoning_content': '',
                                         },
                                         'finish_reason': 'stop',
                                     }],
                                 },
                                 usage={
                                     'input_tokens': 4,
                                     'output_tokens': 1
                                 }))
        return iter([response]) if stream else response

    service = dashscope.MultiModalConversation if is_vl else dashscope.Generation
    monkeypatch.setattr(service, 'call', fake_call)
    result = llm.chat(messages, stream=stream)
    if stream:
        result = list(result)[-1]

    assert len(calls) == 1
    sent = calls[0]
    assert all('partial' not in msg for msg in sent[:-1])
    if continuation:
        assert sent[-1]['role'] == 'assistant'
        assert sent[-1]['partial'] is True
    else:
        assert sent[-1]['role'] == 'user'
        assert 'partial' not in sent[-1]
    content = result[-1].content
    assert (content[0].text if isinstance(content, list) else content) == ' 2'
    assert messages == original
