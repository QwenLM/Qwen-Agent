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

from PIL import Image

from qwen_agent.llm.qwenvl_oai import QwenVLChatAtOAI
from qwen_agent.llm.schema import Message


def test_video_frames_use_image_encoding_in_order(tmp_path):
    frame = tmp_path / 'frame.png'
    Image.new('RGB', (4, 4), 'blue').save(frame)
    remote = 'https://example.org/next.jpg'
    inline = 'data:image/png;base64,AAAA'
    video = 'https://example.org/clip.mp4'
    content = [{'image': str(frame)}, {'video': [remote, str(frame), inline]}, {'video': video}]
    message = Message(role='user', content=content)

    model = QwenVLChatAtOAI({'model': 'test', 'api_key': 'unused'})
    image, frames, clip = model.convert_messages_to_dicts([message])[0]['content']

    encoded = image['image_url']['url']
    assert encoded.startswith('data:image/')
    assert frames == {'type': 'video', 'video': [remote, encoded, inline]}
    assert clip == {'type': 'video_url', 'video_url': {'url': video}}
