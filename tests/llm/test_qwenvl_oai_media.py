import base64
import wave
from pathlib import Path

import pytest

from qwen_agent.llm.qwenvl_oai import QwenVLChatAtOAI
from qwen_agent.llm.schema import USER, ContentItem, Message


@pytest.mark.parametrize(
    'reference',
    [Path.as_uri, lambda path: f'file://{path.as_posix()}', str],
    ids=['encoded-uri', 'legacy-uri', 'path'],
)
def test_convert_messages_accepts_local_audio_references(tmp_path, reference):
    audio = tmp_path / 'sample audio.wav'
    with wave.open(str(audio), 'wb') as wav:
        wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
        wav.writeframes(b'\x00\x00')
    message = Message(role=USER, content=[ContentItem(audio={'data': reference(audio), 'format': 'wav'})])
    model = QwenVLChatAtOAI({'model': 'test-vl', 'api_key': 'test-key'})

    [converted] = model.convert_messages_to_dicts([message])

    [item] = converted['content']
    assert item['type'] == 'input_audio'
    assert item['input_audio']['format'] == 'wav'
    assert item['input_audio']['data'] == 'data:;base64,' + base64.b64encode(audio.read_bytes()).decode('ascii')
