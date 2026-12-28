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

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPEN_TAG = chr(60) + 'think' + chr(62)
CLOSE_TAG = chr(60) + '/think' + chr(62)
NL = chr(10)


def _load_gui_utils():
    """Import gui.utils without requiring the optional gradio extras."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if 'qwen_agent.gui' not in sys.modules:
        pkg = types.ModuleType('qwen_agent.gui')
        pkg.__path__ = [str(ROOT / 'qwen_agent' / 'gui')]
        sys.modules['qwen_agent.gui'] = pkg
    from qwen_agent.gui import utils
    return utils


gui_utils = _load_gui_utils()


def _render(content: str) -> str:
    messages = gui_utils.convert_fncall_to_text([{'role': 'assistant', 'content': content}])
    return messages[0]['content']


def test_closed_think_block_drops_closing_tag():
    rendered = _render('Thinking' + OPEN_TAG + 'plan' + CLOSE_TAG + 'Final answer')
    expected = ('Thinking' + gui_utils.THINK.format(thought='plan') + 'Final answer').strip(NL)
    assert rendered == expected
    assert CLOSE_TAG not in rendered


def test_closing_tag_before_opening_tag_does_not_duplicate_text():
    rendered = _render('prefix' + CLOSE_TAG + 'mid' + OPEN_TAG + 'plan')
    expected = ('prefix' + CLOSE_TAG + 'mid' + gui_utils.THINK.format(thought='plan')).strip(NL)
    assert rendered == expected


def test_unclosed_think_block_wraps_the_rest():
    rendered = _render(OPEN_TAG + 'unclosed thought')
    expected = gui_utils.THINK.format(thought='unclosed thought').strip(NL)
    assert rendered == expected
