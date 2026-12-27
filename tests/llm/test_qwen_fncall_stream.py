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

from types import SimpleNamespace

from qwen_agent.llm import get_chat_model
from qwen_agent.llm.fncall_prompts.qwen_fncall_prompt import QwenFnCallPrompt

FUNCTIONS = [{'name': 'get_weather', 'description': 'w', 'parameters': {'type': 'object', 'properties': {}}}]


def _chunk(content, reasoning=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content,
                                                                          reasoning_content=reasoning,
                                                                          tool_calls=None))])


def _run(monkeypatch, chunks, extra_generate_cfg=None):
    llm = get_chat_model({'model': 'x', 'model_server': 'http://127.0.0.1:1/v1', 'api_key': 'x',
                          'generate_cfg': {'fncall_prompt_type': 'qwen'}})
    monkeypatch.setattr(llm, '_chat_complete_create', lambda *args, **kwargs: iter(chunks))
    return list(llm.chat([{'role': 'user', 'content': 'hi'}], functions=FUNCTIONS,
                         extra_generate_cfg=extra_generate_cfg))[-1]


def test_empty_first_stream_chunk_is_ignored(monkeypatch):
    last = _run(monkeypatch, [_chunk(''), _chunk('Let me check')])

    assert last == [{'role': 'assistant', 'content': 'Let me check'}]


def test_reasoning_stream_keeps_forced_function_choice(monkeypatch):
    last = _run(monkeypatch, [_chunk(None, 'think'), _chunk('\n✿ARGS✿: {"city": "Paris"}')],
                extra_generate_cfg={'function_choice': 'get_weather'})

    assert last == [
        {'role': 'assistant', 'content': '', 'reasoning_content': 'think'},
        {'role': 'assistant', 'content': '', 'function_call': {'name': 'get_weather', 'arguments': '{"city": "Paris"}'}},
    ]


def test_postprocess_accepts_empty_message_list():
    assert QwenFnCallPrompt.postprocess_fncall_messages([]) == []
