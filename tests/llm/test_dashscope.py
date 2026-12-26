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

from unittest.mock import patch

import pytest
from dashscope.api_entities.dashscope_response import MultiModalConversationOutput, MultiModalConversationResponse

from qwen_agent.llm import ModelServiceError, get_chat_model
from qwen_agent.llm.schema import Message

functions = [{
    'name': 'image_gen',
    'name_for_human': 'AI绘画',
    'description': 'AI绘画（图像生成）服务，输入文本描述和图像分辨率，返回根据文本信息绘制的图片URL。',
    'parameters': {
        'type': 'object',
        'properties': {
            'prompt': {
                'type': 'string',
                'description': '详细描述了希望生成的图像具有什么内容，例如人物、环境、动作等细节描述，使用英文',
            },
        },
        'required': ['prompt'],
    },
    'args_format': '参数为json格式'
}]


@pytest.mark.parametrize('stream', [True, False])
@pytest.mark.parametrize('model', ['qwen-audio-turbo-latest', 'qwen-vl-max'])
def test_dashscope_audio_input(model, stream):
    llm = get_chat_model({'model': model, 'generate_cfg': {'use_raw_api': False}})
    audio = {'audio': 'https://example.com/welcome.mp3'}
    prompt = {'text': 'What is the speaker saying?'}
    messages = [{'role': 'user', 'content': [audio, prompt]}]
    output = MultiModalConversationOutput(choices=[{'message': {'role': 'assistant', 'content': [{'text': 'Hi'}]}}])
    response = MultiModalConversationResponse(status_code=200, output=output)

    with patch('dashscope.MultiModalConversation.call', return_value=iter([response]) if stream else response) as call:
        result = llm.chat(messages=messages, stream=stream)
        if stream:
            list(result)

    content = call.call_args.kwargs['messages'][-1]['content']
    if model == 'qwen-audio-turbo-latest':
        assert content == [audio, prompt]
    else:
        assert audio not in content
        assert prompt in content


@pytest.mark.parametrize('functions', [None, functions])
@pytest.mark.parametrize('stream', [True, False])
@pytest.mark.parametrize('delta_stream', [True, False])
def test_vl_mix_text(functions, stream, delta_stream):
    if delta_stream:
        pytest.skip('Skipping this combination')

    # setting
    llm_cfg_vl = {'model': 'qwen-vl-max', 'model_server': 'dashscope'}

    # Chat with vl llm
    llm_vl = get_chat_model(llm_cfg_vl)
    messages = [{
        'role':
            'user',
        'content': [{
            'text': '框出太阳'
        }, {
            'image': 'https://dashscope.oss-cn-beijing.aliyuncs.com/images/dog_and_girl.jpeg'
        }]
    }]
    response = llm_vl.chat(messages=messages, functions=None, stream=stream, delta_stream=delta_stream)
    if stream:
        response = list(response)[-1]

    assert isinstance(response[-1]['content'], str)


@pytest.mark.parametrize('functions', [None, functions])
@pytest.mark.parametrize('stream', [True, False])
@pytest.mark.parametrize('delta_stream', [False])
def test_llm_dashscope(functions, stream, delta_stream):
    if not stream and delta_stream:
        pytest.skip('Skipping this combination')

    if delta_stream and functions:
        pytest.skip('Skipping this combination')

    # setting
    llm_cfg = {'model': 'qwen-max', 'model_server': 'dashscope'}

    # Chat with text llm
    llm = get_chat_model(llm_cfg)
    messages = [Message('user', 'draw a cute cat')]
    response = llm.chat(messages=messages, functions=functions, stream=stream, delta_stream=delta_stream)
    if stream:
        response = list(response)[-1]
    assert isinstance(response[-1]['content'], str)
    if functions:
        assert response[-1].function_call.name == 'image_gen'
    else:
        assert response[-1].function_call is None


@pytest.mark.parametrize('stream', [True, False])
@pytest.mark.parametrize('delta_stream', [True, False])
def test_llm_retry_failure(stream, delta_stream):
    llm_cfg = {'model': 'qwen-turbo', 'api_key': 'invalid', 'generate_cfg': {'max_retries': 3}}

    llm = get_chat_model(llm_cfg)
    assert llm.max_retries == 3

    messages = [Message('user', 'hello')]
    with pytest.raises(ModelServiceError):
        response = llm.chat(messages=messages, stream=stream, delta_stream=delta_stream)
        if stream:
            list(response)
