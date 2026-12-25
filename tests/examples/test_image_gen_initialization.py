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
"""Offline regressions for the built-in image generation tool and examples."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import dashscope
import pandas as pd
import pytest
import requests
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, MultiModalConversationResponse

from qwen_agent.agents import Assistant
from qwen_agent.llm import ModelServiceError, QwenVLoChatAtDS, get_chat_model
from qwen_agent.llm.schema import ContentItem, Message
from qwen_agent.tools import AmapWeather, ImageGen

IMAGE_URL = 'https://example.invalid/generated.png'
IMAGE_CFG = {'model': 'qwen-image-2.0', 'model_type': 'qwenvlo_dashscope'}
EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'


def response(content):
    return MultiModalConversationResponse.from_api_response(
        DashScopeAPIResponse(
            status_code=200,
            output={'choices': [{
                'message': {
                    'role': 'assistant',
                    'content': content
                },
                'finish_reason': 'stop'
            }]}))


@pytest.fixture
def provider(monkeypatch, tmp_path):
    # Exercise the real agents, registered tools and model adapters, but
    # never contact a model, weather service, or download the city table.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'EMPTY')
    monkeypatch.setenv('AMAP_TOKEN', 'offline-test')
    monkeypatch.setenv('QWEN_AGENT_USE_RAW_API', 'false')
    monkeypatch.setattr(dashscope, 'api_key', None)
    monkeypatch.setattr(requests.sessions.Session, 'request', Mock(side_effect=AssertionError('unexpected HTTP')))
    monkeypatch.setattr(dashscope.Generation, 'call', Mock(side_effect=AssertionError('unexpected chat request')))
    monkeypatch.setattr(pd, 'read_excel', Mock(return_value=pd.DataFrame()))
    call = Mock(return_value=response([{'image': IMAGE_URL}]))
    monkeypatch.setattr(dashscope.MultiModalConversation, 'call', call)
    return call


@pytest.mark.parametrize('example,chat_model', [('assistant_weather_bot', 'qwen-max'), ('assistant_qwq', 'qwq-32b')])
@pytest.mark.parametrize('image_model', [None, '  ', 'qwen-image-2.0-pro'])
def test_examples_initialize_and_generate_image(monkeypatch, provider, example, chat_model, image_model):
    # A global raw-chat setting must not affect the synchronous image backend.
    monkeypatch.setenv('QWEN_AGENT_USE_RAW_API', 'true')
    if image_model is None:
        monkeypatch.delenv('QWEN_AGENT_IMAGE_GEN_MODEL', raising=False)
    else:
        monkeypatch.setenv('QWEN_AGENT_IMAGE_GEN_MODEL', image_model)

    # GUI is not used by init_agent_service(). Load a fresh module with
    # the optional GUI dependency stubbed, without changing its real code.
    gui = ModuleType('qwen_agent.gui')
    gui.WebUI = Mock()
    monkeypatch.setitem(sys.modules, 'qwen_agent.gui', gui)
    spec = importlib.util.spec_from_file_location(example, EXAMPLES / f'{example}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    bot = module.init_agent_service()
    assert isinstance(bot, Assistant)
    assert bot.llm.model == chat_model
    assert isinstance(bot.function_map['image_gen'], ImageGen)
    assert isinstance(bot.function_map['image_gen'].llm, QwenVLoChatAtDS)
    if example == 'assistant_weather_bot':
        assert isinstance(bot.function_map['amap_weather'], AmapWeather)
    assert provider.call_count == 0

    content = bot._call_tool('image_gen', '{"prompt": "a cat"}', messages=[])
    assert content == [ContentItem(image=IMAGE_URL)]
    provider.assert_called_once()
    kwargs = provider.call_args.kwargs
    assert kwargs['model'] == ((image_model or '').strip() or IMAGE_CFG['model'])
    assert kwargs['stream'] is False
    assert kwargs['result_format'] == 'message'
    assert kwargs['messages'] == [{'role': 'user', 'content': [{'text': 'a cat'}]}]
    assert 'incremental_output' not in kwargs


def test_image_gen_default_stream_unchanged(provider):
    provider.return_value = iter([
        response([{
            'text': 'Drawing...'
        }]),
        response([{
            'image': IMAGE_URL
        }]),
    ])
    tool = ImageGen({'llm_cfg': dict(IMAGE_CFG, model='test-streaming-image-model')})
    assert tool.call({'prompt': 'a cat'}, messages=[]) == [ContentItem(text='Drawing...'), ContentItem(image=IMAGE_URL)]
    assert provider.call_args.kwargs['stream'] is True


def test_image_gen_nonstream_preserves_all_image_and_text_items(provider):
    second_url = 'https://example.invalid/second.png'
    provider.return_value = response([{'image': IMAGE_URL}, {'text': 'Done'}, {'image': second_url}])
    tool = ImageGen({'llm_cfg': IMAGE_CFG, 'stream': False})
    assert tool.call({'prompt': 'a cat'}, messages=[]) == [
        ContentItem(image=IMAGE_URL),
        ContentItem(text='Done'), ContentItem(image=second_url)
    ]
    assert provider.call_args.kwargs['stream'] is False


def test_vlo_nonstream_preserves_image_items(provider):
    model = get_chat_model(IMAGE_CFG)
    result = model.chat([Message(role='user', content='a cat')], stream=False)
    assert result[-1].content == [ContentItem(image=IMAGE_URL)]


@pytest.mark.parametrize('model_type', ['qwenvl_dashscope', 'qwenvlo_dashscope'])
def test_nonstream_text_response_unchanged(provider, model_type):
    provider.return_value = response([{'text': 'Hello'}])
    model = get_chat_model({'model': 'test-model', 'model_type': model_type})
    result = model.chat([Message(role='user', content='Hello')], stream=False)
    assert result[-1].content == ([ContentItem(text='Hello')] if model.support_multimodal_output else 'Hello')
    assert provider.call_args.kwargs['stream'] is False


def test_image_gen_nonstream_preserves_provider_error(provider):
    provider.return_value = MultiModalConversationResponse.from_api_response(
        DashScopeAPIResponse(status_code=400, code='InvalidParameter', message='bad request'))
    tool = ImageGen({'llm_cfg': IMAGE_CFG, 'stream': False})
    with pytest.raises(ModelServiceError) as exc:
        tool.call({'prompt': 'a cat'}, messages=[])
    assert exc.value.code == 'InvalidParameter'
    assert provider.call_args.kwargs['stream'] is False
