import copy
import json

import dashscope
import pytest
from dashscope.api_entities.dashscope_response import (DashScopeAPIResponse, GenerationResponse,
                                                       MultiModalConversationResponse)
from openai.types.chat import ChatCompletionChunk

from qwen_agent.llm import get_chat_model
from qwen_agent.llm.schema import Message


@pytest.mark.parametrize('raw', [True, False])
@pytest.mark.parametrize('input_type', ['dict', 'message', 'mixed'])
@pytest.mark.parametrize('model_type', ['qwen_dashscope', 'qwenvl_dashscope'])
def test_chat_preserves_input_message_type(monkeypatch, raw, input_type, model_type):
    is_vl = model_type == 'qwenvl_dashscope'
    monkeypatch.setattr(dashscope, 'api_key', 'offline-test')
    monkeypatch.delenv('QWEN_AGENT_USE_RAW_API', raising=False)
    generate_cfg = {}
    if is_vl or not raw:
        generate_cfg['use_raw_api'] = raw
    llm = get_chat_model({
        'model': 'qwen-vl-max' if is_vl else 'qwen-plus',
        'model_type': model_type,
        'api_key': 'offline-test',
        'generate_cfg': generate_cfg,
    })
    assert llm.use_raw_api is raw

    messages = [{'role': 'system', 'content': 'Be concise.'}, {'role': 'user', 'content': 'Say hello.'}]
    if input_type == 'message':
        messages = [Message(**msg) for msg in messages]
    elif input_type == 'mixed':
        messages[0] = Message(**messages[0])
    original = copy.deepcopy(messages)

    response_type = MultiModalConversationResponse if is_vl else GenerationResponse

    def fake_call(*args, **kwargs):
        assert kwargs['stream']
        for text in ('hello', ' world'):
            yield response_type.from_api_response(
                DashScopeAPIResponse(status_code=200,
                                     output={
                                         'choices': [{
                                             'message': {
                                                 'role': 'assistant',
                                                 'content': [{
                                                     'text': text
                                                 }] if is_vl else text,
                                                 'reasoning_content': '',
                                             },
                                             'finish_reason': 'stop',
                                         }],
                                     },
                                     usage={
                                         'input_tokens': 4,
                                         'output_tokens': 1
                                     }))

    service = dashscope.MultiModalConversation if is_vl else dashscope.Generation
    monkeypatch.setattr(service, 'call', fake_call)
    expected_type = dict if input_type == 'dict' else Message
    seen = []
    for response in llm.chat(messages):
        assert all(isinstance(msg, expected_type) for msg in response)
        if expected_type is dict:
            assert json.loads(json.dumps(response)) == response
        content = response[-1]['content']
        seen.append(content if isinstance(content, str) else content[0]['text'])
    assert seen == ['hello', 'hello world']
    assert messages == original


@pytest.mark.parametrize('as_dict', [True, False])
def test_raw_tool_calls_keep_nested_fields(monkeypatch, as_dict):
    llm = get_chat_model({
        'model': 'qwen3-coder',
        'model_server': 'http://127.0.0.1:1/v1',
        'api_key': 'offline-test',
        'generate_cfg': {
            'use_raw_api': True
        },
    })

    def fake_create(**kwargs):
        assert kwargs['stream']
        assert kwargs['tools'][0]['function']['name'] == 'weather'
        yield ChatCompletionChunk(id='test',
                                  created=1,
                                  object='chat.completion.chunk',
                                  model='qwen3-coder',
                                  choices=[{
                                      'index': 0,
                                      'delta': {
                                          'role':
                                              'assistant',
                                          'tool_calls': [{
                                              'id': 'call_1',
                                              'index': 0,
                                              'type': 'function',
                                              'function': {
                                                  'name': 'weather',
                                                  'arguments': '{"city":"Paris"}'
                                              },
                                          }],
                                      },
                                      'finish_reason': 'tool_calls',
                                  }])

    monkeypatch.setattr(llm, '_chat_complete_create', fake_create)
    messages = [{'role': 'user', 'content': 'Weather in Paris?'}]
    if not as_dict:
        messages = [Message(**msg) for msg in messages]
    functions = [{'name': 'weather', 'description': 'Get the weather.', 'parameters': {'type': 'object'}}]
    response = list(llm.chat(messages, functions=functions))[-1]
    assert isinstance(response[0], dict if as_dict else Message)
    if as_dict:
        response = json.loads(json.dumps(response))
        assert isinstance(response[0]['function_call'], dict)
    assert response[0]['function_call']['name'] == 'weather'
    assert json.loads(response[0]['function_call']['arguments']) == {'city': 'Paris'}
    assert response[0]['extra']['function_id'] == 'call_1'
