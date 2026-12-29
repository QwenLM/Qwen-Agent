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

import copy
import wave

import dashscope
import pytest
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, MultiModalConversationResponse

from qwen_agent.agents import Assistant
from qwen_agent.llm import get_chat_model


@pytest.mark.parametrize('stream, entrypoint', [(True, 'chat'), (False, 'chat'), (True, 'assistant')])
@pytest.mark.parametrize('model_name', ['qwen-audio-turbo-latest', 'qwen-vl-max'])
def test_dashscope_audio_capability_forwards_supported_audio(tmp_path, monkeypatch, stream, entrypoint, model_name):
    # Valid local audio; no external file fetch.
    audio = tmp_path / 'sample.wav'
    with wave.open(str(audio), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b'\x00\x00' * 160)
    messages = [{'role': 'user', 'content': [{'audio': str(audio)}, {'text': 'Describe the audio.'}]}]
    original = copy.deepcopy(messages)
    observed = []

    def fake_call(*args, **kwargs):
        observed.extend(copy.deepcopy(kwargs['messages']))
        response = MultiModalConversationResponse.from_api_response(
            DashScopeAPIResponse(status_code=200,
                                 output={
                                     'choices': [{
                                         'message': {
                                             'role': 'assistant',
                                             'content': [{
                                                 'text': 'done'
                                             }]
                                         },
                                         'finish_reason': 'stop'
                                     }]
                                 },
                                 usage={
                                     'input_tokens': 1,
                                     'output_tokens': 1
                                 }))
        return iter([response]) if kwargs['stream'] else response

    monkeypatch.setattr(dashscope, 'api_key', 'offline-test')
    monkeypatch.setattr(dashscope.MultiModalConversation, 'call', fake_call)
    model = get_chat_model({'model': model_name, 'api_key': 'offline-test', 'generate_cfg': {'use_raw_api': False}})
    if entrypoint == 'assistant':
        result = list(Assistant(llm=model).run(messages))[-1]
    else:
        result = model.chat(messages, stream=stream)
        if stream:
            result = list(result)[-1]
    assert result[0]['content'] == 'done'
    content = observed[-1]['content']
    audio_items = [item['audio'] for item in content if 'audio' in item]
    if model_name.startswith('qwen-audio'):
        assert audio_items == ['file://' + str(audio)]
    else:
        assert not audio_items
    assert any('Describe the audio.' in item.get('text', '') for item in content)
    assert messages == original
