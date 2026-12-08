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
"""Offline tests for streaming function calling with fncall_prompt_type='qwen'."""

from types import SimpleNamespace

from qwen_agent.llm import get_chat_model
from qwen_agent.llm.fncall_prompts.qwen_fncall_prompt import QwenFnCallPrompt

FUNCTIONS = [{
    'name': 'get_current_weather',
    'description': 'Get the current weather in a given location',
    'parameters': {
        'type': 'object',
        'properties': {
            'location': {
                'type': 'string'
            }
        },
        'required': ['location'],
    },
}]


def _chunk(content, reasoning_content=None):
    delta = SimpleNamespace(content=content, reasoning_content=reasoning_content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def _make_llm(pieces):
    llm = get_chat_model({
        'model': 'qwen2.5-7b-instruct',
        'model_server': 'http://127.0.0.1:1/v1',
        'api_key': 'EMPTY',
        'generate_cfg': {
            'fncall_prompt_type': 'qwen'
        },
    })
    # OpenAI-compatible servers (OpenAI, vLLM, DashScope compatible mode, ...) start a stream with a chunk that only
    # carries the role and an empty content string.
    chunks = [p if isinstance(p, SimpleNamespace) else _chunk(p) for p in pieces]
    llm._chat_complete_create = lambda *args, **kwargs: iter(chunks)
    return llm


def test_postprocess_accepts_empty_snapshot():
    assert QwenFnCallPrompt.postprocess_fncall_messages([]) == []


def test_stream_starting_with_empty_chunk_text_reply():
    llm = _make_llm(['', 'It is', ' sunny.'])
    responses = list(llm.chat([{'role': 'user', 'content': 'hi'}], functions=FUNCTIONS, stream=True))
    last = responses[-1]
    assert len(last) == 1
    assert (last[0]['role'], last[0]['content']) == ('assistant', 'It is sunny.')


def test_stream_starting_with_empty_chunk_function_call():
    llm = _make_llm(['', '✿FUNCTION✿: get_current_weather\n', '✿ARGS✿: {"location": "Paris"}'])
    responses = list(llm.chat([{'role': 'user', 'content': 'Weather in Paris?'}], functions=FUNCTIONS, stream=True))
    last = responses[-1]
    assert len(last) == 1
    assert last[0]['function_call'] == {'name': 'get_current_weather', 'arguments': '{"location": "Paris"}'}


def test_stream_keeps_reasoning_content():
    llm = _make_llm([
        _chunk(None, reasoning_content='The user wants'),
        _chunk(None, reasoning_content=' the weather.'),
        '✿FUNCTION✿: get_current_weather\n',
        '✿ARGS✿: {"location": "Paris"}',
    ])
    responses = list(llm.chat([{'role': 'user', 'content': 'Weather in Paris?'}], functions=FUNCTIONS, stream=True))
    last = responses[-1]
    assert len(last) == 2
    assert last[0]['reasoning_content'] == 'The user wants the weather.'
    assert last[1]['function_call'] == {'name': 'get_current_weather', 'arguments': '{"location": "Paris"}'}


def test_stream_with_reasoning_keeps_forced_function_choice():
    # With function_choice set, the prompt already ends with "✿FUNCTION✿: get_current_weather",
    # so the model only generates the arguments.
    llm = _make_llm([
        _chunk(None, reasoning_content='Need the weather.'),
        '\n✿ARGS✿: {"location": "Paris"}',
    ])
    responses = list(
        llm.chat([{
            'role': 'user',
            'content': 'Weather in Paris?'
        }],
                 functions=FUNCTIONS,
                 stream=True,
                 extra_generate_cfg={'function_choice': 'get_current_weather'}))
    last = responses[-1]
    assert len(last) == 2
    assert last[0]['reasoning_content'] == 'Need the weather.'
    assert last[1]['function_call'] == {'name': 'get_current_weather', 'arguments': '{"location": "Paris"}'}


def test_postprocess_keeps_reasoning_content_without_streaming():
    from qwen_agent.llm.schema import ContentItem, Message
    output = QwenFnCallPrompt.postprocess_fncall_messages(
        [Message(role='assistant', content=[ContentItem(text='It is sunny.')], reasoning_content='Answer directly.')])
    assert [(m.reasoning_content, m.content) for m in output] == [
        ('Answer directly.', ''),
        (None, [ContentItem(text='It is sunny.')]),
    ]
