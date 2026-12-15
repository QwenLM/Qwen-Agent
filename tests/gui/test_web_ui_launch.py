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
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

import qwen_agent


@pytest.fixture
def web_ui(monkeypatch):
    # Exercise UI launch wiring without installing GUI packages or starting a server.
    previous_modules = set(sys.modules)
    dependencies = ModuleType('qwen_agent.gui.gradio_dep')
    dependencies.gr = MagicMock()
    dependencies.mgr = MagicMock()
    dependencies.ms = MagicMock()
    monkeypatch.setitem(sys.modules, dependencies.__name__, dependencies)
    monkeypatch.setattr(qwen_agent, 'gui', None, raising=False)
    try:
        web_ui_module = importlib.import_module('qwen_agent.gui.web_ui')
        agent = SimpleNamespace(name='assistant', description='test agent')
        ui = web_ui_module.WebUI(agent)
        monkeypatch.setattr(ui, '_create_agent_info_block', MagicMock())
        monkeypatch.setattr(ui, '_create_agent_plugins_block', MagicMock())
        yield ui, dependencies.gr
    finally:
        for name in set(sys.modules) - previous_modules:
            if name == 'qwen_agent.gui' or name.startswith('qwen_agent.gui.'):
                sys.modules.pop(name, None)


@pytest.mark.parametrize('root_path', ['', '/qwen', 'https://example.com/qwen'])
def test_web_ui_forwards_root_path_to_launch(web_ui, root_path):
    ui, gr = web_ui

    ui.run(root_path=root_path, server_name='127.0.0.1', server_port=7860, seed=42)

    demo = gr.Blocks.return_value.__enter__.return_value
    demo.queue.return_value.launch.assert_called_once_with(share=False,
                                                           server_name='127.0.0.1',
                                                           server_port=7860,
                                                           root_path=root_path)
    assert ui.run_kwargs == {'seed': 42}


def test_web_ui_leaves_default_root_path_to_gradio(web_ui):
    ui, gr = web_ui

    ui.run(seed=42)

    demo = gr.Blocks.return_value.__enter__.return_value
    demo.queue.return_value.launch.assert_called_once_with(share=False,
                                                           server_name=None,
                                                           server_port=None,
                                                           root_path=None)
    assert ui.run_kwargs == {'seed': 42}
