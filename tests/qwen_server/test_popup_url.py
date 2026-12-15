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

import importlib
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import jsonlines
import pytest

import qwen_agent
import qwen_agent.agents
import qwen_server


class UIError(Exception):
    pass


@pytest.fixture
def assistant_server(monkeypatch, tmp_path):
    # Import the complete module while suppressing model and GUI startup.
    previous_modules = set(sys.modules)
    gui = ModuleType('qwen_agent.gui')
    gui.__path__ = [str(Path(qwen_agent.__file__).parent / 'gui')]
    gui.gr = MagicMock()
    gui.gr.Error = UIError
    monkeypatch.setitem(sys.modules, 'qwen_agent.gui', gui)
    monkeypatch.setattr(qwen_agent, 'gui', gui, raising=False)
    monkeypatch.setattr(qwen_server, 'assistant_server', None, raising=False)
    monkeypatch.setattr(qwen_agent.agents, 'Assistant', MagicMock())
    monkeypatch.delitem(sys.modules, 'qwen_server.assistant_server', raising=False)
    try:
        server = importlib.import_module('qwen_server.assistant_server')
        monkeypatch.setattr(server, 'cache_file_popup_url', str(tmp_path / 'popup_url.jsonl'))
        yield server
    finally:
        for name in set(sys.modules) - previous_modules:
            if name.startswith('qwen_agent.gui.') or name == 'qwen_server.assistant_server':
                sys.modules.pop(name, None)


def test_missing_popup_cache_raises_user_facing_error(assistant_server):
    with pytest.raises(UIError, match='Please open a page'):
        assistant_server.set_url()
    assert not Path(assistant_server.cache_file_popup_url).exists()


def test_empty_popup_cache_raises_user_facing_error(assistant_server):
    Path(assistant_server.cache_file_popup_url).write_text('', encoding='utf-8')
    with pytest.raises(UIError, match='Please open a page'):
        assistant_server.set_url()


def test_popup_cache_returns_latest_url(assistant_server):
    with jsonlines.open(assistant_server.cache_file_popup_url, mode='w') as writer:
        writer.write_all([{'url': 'https://example.com/first'}, {'url': 'https://example.com/latest'}])

    assert assistant_server.set_url() == 'https://example.com/latest'
