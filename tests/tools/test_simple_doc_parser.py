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

from unittest.mock import Mock

from qwen_agent.tools import SimpleDocParser
from qwen_agent.tools.simple_doc_parser import parse_pdf


def test_parse_pdf_extracts_tables_once_per_page(monkeypatch):
    from pdfminer.layout import LTPage, LTRect

    pages = [LTPage(i, (0, 0, 100, 100)) for i in range(1, 4)]
    pages[0].add(LTRect(1, (0, 0, 10, 10)))
    pages[0].add(LTRect(1, (20, 20, 30, 30)))
    pages[1].add(LTRect(1, (0, 0, 50, 50)))
    monkeypatch.setattr('pdfminer.high_level.extract_pages', lambda path: pages)
    pdf = Mock(pages=[Mock(), Mock(), Mock()])
    pdf.pages[0].extract_tables.return_value = []
    pdf.pages[1].extract_tables.return_value = [[['A', 'B']]]
    monkeypatch.setattr('pdfplumber.open', lambda path: pdf)

    doc = parse_pdf('test.pdf')

    pdf.pages[0].extract_tables.assert_called_once_with()
    assert doc[1]['content'] == [{'table': '|A|B|'}]
    pdf.pages[2].extract_tables.assert_not_called()


def test_simple_doc_parser():
    tool = SimpleDocParser()
    res = tool.call({'url': 'https://qianwen-res.oss-cn-beijing.aliyuncs.com/QWEN_TECHNICAL_REPORT.pdf'})
    print(res)


if __name__ == '__main__':
    test_simple_doc_parser()
