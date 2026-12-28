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
from http import HTTPStatus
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


class _FakeOpenAIError(Exception):
    pass


def _import_adapters():
    import json
    import re

    _ensure_stub('openai', {'__version__': '1.50.0', 'OpenAIError': _FakeOpenAIError, 'OpenAI': lambda **kw: None})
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

    from qwen_agent.llm.oai import TextChatAtOAI
    from qwen_agent.llm.qwen_dashscope import QwenChatAtDS
    from qwen_agent.llm.qwenvl_dashscope import QwenVLChatAtDS

    return TextChatAtOAI, QwenChatAtDS, QwenVLChatAtDS


def _oai_chunk(index, tc_id, name, arguments):
    tc = SimpleNamespace(
        index=index,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )
    delta = SimpleNamespace(reasoning_content=None, content=None, tool_calls=[tc])
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class _FakeDSMessage(dict):

    @property
    def reasoning_content(self):
        return self.get('reasoning_content', '')

    @property
    def content(self):
        return self.get('content', '')


class _FakeDSChunk:

    def __init__(self, tool_calls):
        self.status_code = HTTPStatus.OK
        self.output = SimpleNamespace(choices=[SimpleNamespace(message=_FakeDSMessage({'tool_calls': tool_calls}))])

    def __str__(self):
        return '{}'


def _ds_chunk(index, tc_id, name, arguments, include_index=True):
    tc = {
        'id': tc_id,
        'function': {
            'name': name,
            'arguments': arguments,
        },
    }
    if include_index:
        tc['index'] = index
    return _FakeDSChunk([tc])


def _extract_calls(messages):
    return [
        (m['extra']['function_id'], m.function_call['name'], m.function_call['arguments'])
        for m in messages
        if m.function_call is not None
    ]


def test_oai_interleaved_parallel_tool_calls():
    TextChatAtOAI, _, _ = _import_adapters()
    llm = TextChatAtOAI({'model': 'gpt-4o-mini'})
    chunks = [
        _oai_chunk(0, 'call_0', 'get_weather', '{"city":'),
        _oai_chunk(1, 'call_1', 'get_time', '{"tz":'),
        _oai_chunk(0, None, '', ' "NYC"}'),
        _oai_chunk(1, None, '', ' "UTC"}'),
    ]
    llm._chat_complete_create = lambda **kw: iter(chunks)
    last = list(llm._chat_stream([], delta_stream=False, generate_cfg={}))[-1]
    assert _extract_calls(last) == [
        ('call_0', 'get_weather', '{"city": "NYC"}'),
        ('call_1', 'get_time', '{"tz": "UTC"}'),
    ]


def test_oai_reused_index_distinct_id_opens_new_slot():
    TextChatAtOAI, _, _ = _import_adapters()
    llm = TextChatAtOAI({'model': 'gpt-4o-mini'})
    chunks = [
        _oai_chunk(0, 'call_a', 'get_weather', '{"city":'),
        _oai_chunk(0, None, '', ' "SF"}'),
        _oai_chunk(0, 'call_b', 'get_time', '{"tz":'),
        _oai_chunk(0, None, '', ' "PST"}'),
    ]
    llm._chat_complete_create = lambda **kw: iter(chunks)
    last = list(llm._chat_stream([], delta_stream=False, generate_cfg={}))[-1]
    assert _extract_calls(last) == [
        ('call_a', 'get_weather', '{"city": "SF"}'),
        ('call_b', 'get_time', '{"tz": "PST"}'),
    ]


def test_oai_none_name_and_arguments_normalized():
    TextChatAtOAI, _, _ = _import_adapters()
    llm = TextChatAtOAI({'model': 'gpt-4o-mini'})
    chunks = [
        _oai_chunk(0, 'call_0', None, None),
        _oai_chunk(0, None, 'get_weather', '{"city": "NYC"}'),
    ]
    llm._chat_complete_create = lambda **kw: iter(chunks)
    last = list(llm._chat_stream([], delta_stream=False, generate_cfg={}))[-1]
    assert _extract_calls(last) == [
        ('call_0', 'get_weather', '{"city": "NYC"}'),
    ]


def test_oai_id_only_stream_without_index():
    TextChatAtOAI, _, _ = _import_adapters()
    llm = TextChatAtOAI({'model': 'gpt-4o-mini'})
    chunks = [
        _oai_chunk(None, 'call_a', 'f1', '{"a":'),
        _oai_chunk(None, 'call_a', '', '1}'),
        _oai_chunk(None, 'call_b', 'f2', '{"b":2}'),
    ]
    llm._chat_complete_create = lambda **kw: iter(chunks)
    last = list(llm._chat_stream([], delta_stream=False, generate_cfg={}))[-1]
    assert _extract_calls(last) == [
        ('call_a', 'f1', '{"a":1}'),
        ('call_b', 'f2', '{"b":2}'),
    ]


def test_oai_first_chunk_none_id_adopts_later_id():
    TextChatAtOAI, _, _ = _import_adapters()
    llm = TextChatAtOAI({'model': 'gpt-4o-mini'})
    chunks = [
        _oai_chunk(0, None, 'get_weather', '{"city":'),
        _oai_chunk(0, 'call_0', '', ' "NYC"}'),
    ]
    llm._chat_complete_create = lambda **kw: iter(chunks)
    last = list(llm._chat_stream([], delta_stream=False, generate_cfg={}))[-1]
    assert _extract_calls(last) == [
        ('call_0', 'get_weather', '{"city": "NYC"}'),
    ]


def test_dashscope_interleaved_reused_index_and_none():
    _, QwenChatAtDS, _ = _import_adapters()
    chunks_interleaved = [
        _ds_chunk(0, 'call_0', 'get_weather', '{"city":'),
        _ds_chunk(1, 'call_1', 'get_time', '{"tz":'),
        _ds_chunk(0, None, '', ' "NYC"}'),
        _ds_chunk(1, None, '', ' "UTC"}'),
    ]
    last = list(QwenChatAtDS._full_stream_output(chunks_interleaved))[-1]
    assert _extract_calls(last) == [
        ('call_0', 'get_weather', '{"city": "NYC"}'),
        ('call_1', 'get_time', '{"tz": "UTC"}'),
    ]

    chunks_reused = [
        _ds_chunk(0, 'call_a', 'get_weather', '{"city": "SF"}'),
        _ds_chunk(0, 'call_b', 'get_time', '{"tz": "PST"}'),
    ]
    last_reused = list(QwenChatAtDS._full_stream_output(chunks_reused))[-1]
    assert _extract_calls(last_reused) == [
        ('call_a', 'get_weather', '{"city": "SF"}'),
        ('call_b', 'get_time', '{"tz": "PST"}'),
    ]

    chunks_none = [
        _ds_chunk(0, 'call_0', None, None),
        _ds_chunk(0, None, 'get_weather', '{"city": "NYC"}'),
    ]
    last_none = list(QwenChatAtDS._full_stream_output(chunks_none))[-1]
    assert _extract_calls(last_none) == [
        ('call_0', 'get_weather', '{"city": "NYC"}'),
    ]


def test_qwenvl_dashscope_interleaved_reused_index_and_none():
    _, _, QwenVLChatAtDS = _import_adapters()
    import dashscope
    from qwen_agent.llm.schema import Message

    llm = QwenVLChatAtDS({'model': 'qwen-vl-max'})
    msgs = [Message(role='user', content='hi')]

    chunks_interleaved = [
        _ds_chunk(0, 'call_0', 'get_weather', '{"city":'),
        _ds_chunk(1, 'call_1', 'get_time', '{"tz":'),
        _ds_chunk(0, None, '', ' "NYC"}'),
        _ds_chunk(1, None, '', ' "UTC"}'),
    ]
    dashscope.MultiModalConversation = SimpleNamespace(call=lambda **kw: iter(chunks_interleaved))
    last = list(llm._chat_stream(msgs, delta_stream=False, generate_cfg={}))[-1]
    assert _extract_calls(last) == [
        ('call_0', 'get_weather', '{"city": "NYC"}'),
        ('call_1', 'get_time', '{"tz": "UTC"}'),
    ]

    chunks_reused = [
        _ds_chunk(0, 'call_a', 'get_weather', '{"city": "SF"}'),
        _ds_chunk(0, 'call_b', 'get_time', '{"tz": "PST"}'),
    ]
    dashscope.MultiModalConversation = SimpleNamespace(call=lambda **kw: iter(chunks_reused))
    last_reused = list(llm._chat_stream(msgs, delta_stream=False, generate_cfg={}))[-1]
    assert _extract_calls(last_reused) == [
        ('call_a', 'get_weather', '{"city": "SF"}'),
        ('call_b', 'get_time', '{"tz": "PST"}'),
    ]

    chunks_none = [
        _ds_chunk(0, 'call_0', None, None),
        _ds_chunk(0, None, 'get_weather', '{"city": "NYC"}'),
    ]
    dashscope.MultiModalConversation = SimpleNamespace(call=lambda **kw: iter(chunks_none))
    last_none = list(llm._chat_stream(msgs, delta_stream=False, generate_cfg={}))[-1]
    assert _extract_calls(last_none) == [
        ('call_0', 'get_weather', '{"city": "NYC"}'),
    ]
