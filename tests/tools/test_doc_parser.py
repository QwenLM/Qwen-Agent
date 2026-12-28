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

from qwen_agent.tools import DocParser
from qwen_agent.utils.tokenization_qwen import count_tokens


def test_page_marker_after_chunk_overlap(tmp_path):
    tool = DocParser({'path': str(tmp_path)})

    def paragraph(text):
        return {'text': text, 'token': count_tokens(text)}

    first = [paragraph('long paragraph ' * 20), paragraph('end of page one')]
    budget = sum(p['token'] for p in first)
    doc = [
        {'page_num': 1, 'content': first},
        {'page_num': 2, 'content': [paragraph('start of page two')]},
    ]

    chunks = tool.split_doc_to_chunk(doc, path='example.pdf', parser_page_size=budget)

    assert len(chunks) == 2
    assert '[page: 2]' not in chunks[0].content
    assert chunks[1].content.splitlines() == ['[page: 1]', 'end of page one', '[page: 2]', 'start of page two']

    same_page = [{'page_num': 1, 'content': first + [paragraph('still on page one')]}]
    chunks = tool.split_doc_to_chunk(same_page, path='example.pdf', parser_page_size=budget)
    assert chunks[1].content.splitlines() == ['[page: 1]', 'end of page one', 'still on page one']


def test_doc_parser():
    tool = DocParser()
    res = tool.call({'url': 'https://qianwen-res.oss-cn-beijing.aliyuncs.com/QWEN_TECHNICAL_REPORT.pdf'})
    print(res)


if __name__ == '__main__':
    test_doc_parser()
