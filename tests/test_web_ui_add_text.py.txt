from types import SimpleNamespace
import sys
from unittest.mock import MagicMock

import pytest

from qwen_agent.llm.schema import AUDIO, CONTENT, FILE, IMAGE, NAME, ROLE, USER, VIDEO
from qwen_agent.gui.web_ui import WebUI


def _run_add_text(files):
    fake_gr = MagicMock()
    fake_gr.update.return_value = {'interactive': False, 'value': None}
    fake_gradio_dep = SimpleNamespace(gr=fake_gr, mgr=MagicMock(), ms=MagicMock())

    ui = WebUI.__new__(WebUI)
    ui.user_config = {NAME: ''}

    user_input = SimpleNamespace(text='hello', files=files)
    chatbot = []
    history = []

    old_mod = sys.modules.get('qwen_agent.gui.gradio_dep')
    sys.modules['qwen_agent.gui.gradio_dep'] = fake_gradio_dep
    try:
        list(ui.add_text(user_input, None, chatbot, history))
    finally:
        if old_mod is None:
            sys.modules.pop('qwen_agent.gui.gradio_dep', None)
        else:
            sys.modules['qwen_agent.gui.gradio_dep'] = old_mod

    return history[-1][CONTENT]


@pytest.mark.parametrize(
    'mime_type, path, expected',
    [
        (None, '/tmp/notes.md', {FILE: '/tmp/notes.md'}),
        ('', '/tmp/events.jsonl', {FILE: '/tmp/events.jsonl'}),
        ('image/png', '/tmp/pic.png', {IMAGE: 'file:///tmp/pic.png'}),
        ('audio/wav', '/tmp/clip.wav', {AUDIO: 'file:///tmp/clip.wav'}),
        ('video/mp4', '/tmp/movie.mp4', {VIDEO: 'file:///tmp/movie.mp4'}),
        ('application/pdf', '/tmp/doc.pdf', {FILE: '/tmp/doc.pdf'}),
    ],
)
def test_add_text_handles_missing_and_known_mime_types(mime_type, path, expected):
    file_item = SimpleNamespace(path=path, mime_type=mime_type)
    content = _run_add_text([file_item])
    assert content == [{'text': 'hello'}, expected]
