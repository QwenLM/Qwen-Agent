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
import sys
import types
from types import SimpleNamespace


def _ensure_stub(name, attrs=None):
    if name in sys.modules:
        return
    if '.' not in name and importlib.util.find_spec(name) is not None:
        return
    mod = types.ModuleType(name)
    mod.__path__ = []
    for k, v in (attrs or {}).items():
        setattr(mod, k, v)
    sys.modules[name] = mod


def _import_convert():
    import json
    import re

    _ensure_stub('openai', {'__version__': '1.50.0', 'OpenAIError': Exception, 'OpenAI': lambda **kw: None})
    _ensure_stub(
        'tiktoken',
        {
            'Encoding': lambda *a, **k: SimpleNamespace(
                n_vocab=151851,
                eot_token=151643,
                encode=lambda s, **kw: [],
                decode=lambda t, **kw: '',
            ),
            'get_encoding': lambda *a, **k: None,
        },
    )
    _ensure_stub('soundfile', {})
    _ensure_stub('json5', {'loads': json.loads, 'dumps': json.dumps})
    _ensure_stub(
        'dashscope',
        {
            'api_key': '',
            'base_http_api_url': '',
            'Generation': object,
            'MultiModalConversation': object,
            'AioGeneration': object,
        },
    )
    _ensure_stub('regex', {'search': re.search})
    _ensure_stub('tqdm', {'tqdm': lambda x, **k: x})
    _ensure_stub('gradio', {'__version__': '5.0.0', 'update': lambda **kw: kw})
    _ensure_stub('modelscope_studio', {'__version__': '1.0.0'})
    _ensure_stub('modelscope_studio.components', {})
    _ensure_stub('modelscope_studio.components.base', {})
    _ensure_stub('modelscope_studio.components.legacy', {})
    _ensure_stub('modelscope_studio.components.legacy.Chatbot', {})

    from qwen_agent.gui.utils import convert_fncall_to_text

    return convert_fncall_to_text


def test_normal_think_block_strips_closing_tag():
    convert_fncall_to_text = _import_convert()
    out = convert_fncall_to_text([{'role': 'assistant', 'content': '<think>plan</think>Final answer'}])
    assert out[0]['content'] == (
        '<details>\n  <summary>Thinking ...</summary>\nplan\n</details>\nFinal answer'
    )


def test_closing_tag_before_opening_tag_no_duplication():
    convert_fncall_to_text = _import_convert()
    out = convert_fncall_to_text([{'role': 'assistant', 'content': 'prefix</think>mid<think>plan'}])
    assert out[0]['content'] == (
        'prefix</think>mid\n<details>\n  <summary>Thinking ...</summary>\nplan\n</details>'
    )
    assert out[0]['content'].count('mid') == 1


def test_empty_think_block_removed_cleanly():
    convert_fncall_to_text = _import_convert()
    out = convert_fncall_to_text([{'role': 'assistant', 'content': '<think></think>Final answer'}])
    assert out[0]['content'] == 'Final answer'


def test_unclosed_think_block_renders_details():
    convert_fncall_to_text = _import_convert()
    out = convert_fncall_to_text([{'role': 'assistant', 'content': '<think>still thinking'}])
    assert out[0]['content'] == '<details>\n  <summary>Thinking ...</summary>\nstill thinking\n</details>'
