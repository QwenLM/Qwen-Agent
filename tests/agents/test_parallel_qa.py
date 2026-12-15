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

import json
from unittest.mock import patch

import pytest

from qwen_agent.agents.doc_qa import ParallelDocQA
from qwen_agent.llm.base import ModelServiceError
from qwen_agent.llm.function_calling import BaseFnCallModel
from qwen_agent.llm.schema import ContentItem, Message
from qwen_agent.tools import doc_parser, simple_doc_parser
from qwen_agent.utils.utils import extract_text_from_message


def test_parallel_qa():
    llm_cfg = {'model': 'qwen-max', 'api_key': '', 'model_server': 'dashscope'}
    agent = ParallelDocQA(llm=llm_cfg)
    messages = [{
        'role':
            'user',
        'content': [{
            'text': 'FastAPI适合IO密集任务吗'
        }, {
            'file': 'https://www.runoob.com/fastapi/fastapi-tutorial.html'
        }, {
            'file': 'https://www.runoob.com/fastapi/fastapi-install.html'
        }]
    }]
    *_, last = agent.run(messages)

    assert len(last[-1]['content']) > 0


class ParallelQAStubModel(BaseFnCallModel):

    def __init__(self, keyword_reply):
        super().__init__()
        self.keyword_reply = keyword_reply
        self.prompts = []

    def _chat_no_stream(self, messages, generate_cfg):
        prompt = '\n'.join(extract_text_from_message(message, add_upload_info=False) for message in messages)
        self.prompts.append(prompt)
        if len(self.prompts) == 1:
            reply = '{"res":"ans","content":"The inspection found marker west-pier."}'
        elif len(self.prompts) == 2:
            if self.keyword_reply is None:
                raise ModelServiceError(code='503', message='Keyword service unavailable')
            reply = self.keyword_reply
        else:
            reply = 'The inspected span was the west pier.'
        return [Message('assistant', reply)]

    def _chat_stream(self, messages, delta_stream, generate_cfg):
        yield self._chat_no_stream(messages, generate_cfg)


@pytest.mark.parametrize('keyword_reply',
                         [None, 'No keywords found', '{"keywords_en":["inspection"],"keywords_zh":[]}'])
def test_parallel_qa_retrieves_after_keyword_generation(tmp_path, monkeypatch, keyword_reply):
    monkeypatch.setattr(doc_parser, 'DEFAULT_WORKSPACE', str(tmp_path))
    monkeypatch.setattr(simple_doc_parser, 'DEFAULT_WORKSPACE', str(tmp_path))
    document = tmp_path / 'inspection.txt'
    document.write_text('The bridge inspection report identifies west-pier as the affected span.', encoding='utf-8')
    model = ParallelQAStubModel(keyword_reply)
    agent = ParallelDocQA(llm=model)
    messages = [
        Message('user', [
            ContentItem(text='Which span did the inspection identify?'),
            ContentItem(file=document.as_posix()),
        ])
    ]

    retrieval = agent.function_map['retrieval']
    with patch.object(retrieval, 'call', wraps=retrieval.call) as retrieve:
        result = list(agent.run(messages))[-1][-1]

    query = retrieve.call_args.args[0]['query']
    plain_query = 'Which span did the inspection identify?\n\nThe inspection found marker west-pier.'
    if keyword_reply is not None and keyword_reply.startswith('{'):
        assert json.loads(query) == {'keywords_en': ['inspection'], 'keywords_zh': [], 'text': plain_query}
    else:
        assert query == plain_query

    assert len(model.prompts) == 3
    assert 'The inspection found marker west-pier.' in model.prompts[1]
    assert 'The bridge inspection report identifies west-pier' in model.prompts[2]
    assert result.content == 'The inspected span was the west pier.'
