import base64
from io import BytesIO

import pytest
from PIL import Image

from qwen_agent.llm.qwenvl_oai import QwenVLChatAtOAI
from qwen_agent.llm.schema import ContentItem, Message


def _encoded_image(path):
    model = QwenVLChatAtOAI({
        'model': 'offline',
        'model_server': 'https://example.invalid/v1',
        'api_key': 'offline',
    })
    messages = model.convert_messages_to_dicts([Message('user', [ContentItem(image=str(path))])])
    url = messages[0]['content'][0]['image_url']['url']
    header, data = url.split(',', 1)
    assert header == 'data:image/jpeg;base64'
    return Image.open(BytesIO(base64.b64decode(data)))


@pytest.mark.parametrize('size,expected', [((48, 24), (24, 48)), ((2240, 1120), (1080, 2160))])
def test_local_photo_orientation(tmp_path, size, expected):
    path = tmp_path / 'photo.jpg'
    photo = Image.new('RGB', size, 'white')
    photo.paste('black', (0, 0, size[0] // 2, size[1]))
    exif = photo.getexif()
    exif[274] = 6  # 90 degrees clockwise
    photo.save(path, exif=exif)
    with _encoded_image(path) as encoded:
        assert encoded.size == expected
        assert max(encoded.getpixel((encoded.width // 2, encoded.height // 4))) < 10
        assert min(encoded.getpixel((encoded.width // 2, 3 * encoded.height // 4))) > 245
