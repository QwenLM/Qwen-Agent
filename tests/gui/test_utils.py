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

import importlib.util
from pathlib import Path

from qwen_agent.llm.schema import ASSISTANT, CONTENT, ROLE

_GUI_UTILS_PATH = Path(__file__).resolve().parents[2] / 'qwen_agent' / 'gui' / 'utils.py'
_SPEC = importlib.util.spec_from_file_location('qwen_agent_gui_utils', _GUI_UTILS_PATH)
_GUI_UTILS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GUI_UTILS)
convert_fncall_to_text = _GUI_UTILS.convert_fncall_to_text


def test_convert_fncall_to_text_strips_closing_think_tag():
    messages = [{
        ROLE: ASSISTANT,
        CONTENT: '<think>step 1\nstep 2</think>\nFinal answer.',
    }]
    converted = convert_fncall_to_text(messages)
    assert len(converted) == 1
    rendered = converted[0][CONTENT]
    assert '<think>' not in rendered
    assert '</think>' not in rendered
    assert '<summary>Thinking ...</summary>' in rendered
    assert 'step 1\nstep 2' in rendered
    assert 'Final answer.' in rendered


def test_convert_fncall_to_text_strips_empty_think_block():
    messages = [{
        ROLE: ASSISTANT,
        CONTENT: '<think>   </think>Just the answer.',
    }]
    converted = convert_fncall_to_text(messages)
    rendered = converted[0][CONTENT]
    assert '<think>' not in rendered
    assert '</think>' not in rendered
    assert '<details>' not in rendered
    assert rendered == 'Just the answer.'


def test_convert_fncall_to_text_handles_multiple_think_blocks_and_unclosed():
    messages = [{
        ROLE: ASSISTANT,
        CONTENT: '<think>first</think>mid<think>second</think>end',
    }]
    converted = convert_fncall_to_text(messages)
    rendered = converted[0][CONTENT]
    assert '<think>' not in rendered
    assert '</think>' not in rendered
    assert rendered.count('<summary>Thinking ...</summary>') == 2
    assert 'mid' in rendered
    assert 'end' in rendered

    unclosed = convert_fncall_to_text([{ROLE: ASSISTANT, CONTENT: '<think>streaming thought'}])
    assert '<summary>Thinking ...</summary>' in unclosed[0][CONTENT]
    assert 'streaming thought' in unclosed[0][CONTENT]


def test_convert_fncall_to_text_ignores_stray_closing_tag_before_think():
    messages = [{
        ROLE: ASSISTANT,
        CONTENT: 'prefix </think> <think>real thought</think> suffix',
    }]
    converted = convert_fncall_to_text(messages)
    rendered = converted[0][CONTENT]
    assert '<think>' not in rendered
    assert 'real thought' in rendered
    assert 'suffix' in rendered
