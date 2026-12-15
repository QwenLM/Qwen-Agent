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
def ui_module(monkeypatch):
    previous_modules = set(sys.modules)
    dependencies = ModuleType('qwen_agent.gui.gradio_dep')
    dependencies.gr = MagicMock()
    dependencies.gr.update.side_effect = lambda **kwargs: kwargs
    dependencies.mgr = MagicMock()
    dependencies.ms = MagicMock()
    monkeypatch.setitem(sys.modules, dependencies.__name__, dependencies)
    # Restore the parent attribute as well as sys.modules after importing GUI modules.
    monkeypatch.setattr(qwen_agent, 'gui', None, raising=False)
    try:
        module = importlib.import_module('qwen_agent.gui.web_ui')
        yield module, dependencies
    finally:
        for name in set(sys.modules) - previous_modules:
            if name == 'qwen_agent.gui' or name.startswith('qwen_agent.gui.'):
                sys.modules.pop(name, None)


@pytest.mark.parametrize('agent_count, enable_mention', [(1, False), (2, False), (2, True)])
def test_clear_button_resets_session_and_cancels_agent_stream(ui_module, monkeypatch, agent_count, enable_mention):
    module, dependencies = ui_module
    agents = [SimpleNamespace(name=f'agent{i}', description='test') for i in range(agent_count)]
    ui = module.WebUI(agents)
    monkeypatch.setattr(ui, '_create_agent_info_block', MagicMock())
    monkeypatch.setattr(ui, '_create_agent_plugins_block', MagicMock())

    ui.run(enable_mention=enable_mention)

    button = dependencies.gr.Button.return_value
    dependencies.gr.Button.assert_called_once_with('Clear conversation')
    callback = button.click.call_args.kwargs
    submit = dependencies.mgr.MultimodalInput.return_value.submit.return_value
    stream_event = submit.then.return_value
    if agent_count > 1 and enable_mention:
        stream_event = stream_event.then.return_value
    assert callback['cancels'] == [stream_event]
    assert callback['queue'] is False
    assert callback['outputs'] == [
        dependencies.mgr.Chatbot.return_value,
        dependencies.gr.State.return_value,
        dependencies.mgr.MultimodalInput.return_value,
        dependencies.gr.Audio.return_value,
    ]
    chatbot, history, input_update, audio = callback['fn']()
    assert chatbot == []
    assert history == []
    assert input_update == {'value': None, 'interactive': True}
    assert audio is None

    # A new turn starts with just the new input after clearing.
    user_input = SimpleNamespace(text='new conversation', files=[])
    list(ui.add_text(user_input, None, chatbot, history))
    assert history == [{'role': 'user', 'content': [{'text': 'new conversation'}], 'name': 'user'}]
    assert chatbot == [[user_input, None]]
    fresh_chatbot, fresh_history, _, _ = ui.clear_conversation()
    assert fresh_chatbot == [] and fresh_history == []
    assert fresh_chatbot is not fresh_history
