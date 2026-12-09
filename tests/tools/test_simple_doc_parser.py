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

from unittest.mock import patch

import pytest

from qwen_agent.tools import SimpleDocParser


def test_simple_doc_parser():
    tool = SimpleDocParser()
    res = tool.call({'url': 'https://qianwen-res.oss-cn-beijing.aliyuncs.com/QWEN_TECHNICAL_REPORT.pdf'})
    print(res)


def test_excel_loads_workbook_once(tmp_path):
    openpyxl = pytest.importorskip('openpyxl')
    workbook = openpyxl.Workbook()
    summary = workbook.active
    summary.title = 'Summary'
    summary.append(['Item'])
    summary.append(['Total'])
    details = workbook.create_sheet('Details')
    details.append(['Item'])
    details.append(['Apples'])
    path = tmp_path / 'report.xlsx'
    workbook.save(path)
    workbook.close()

    tool = SimpleDocParser({'path': str(tmp_path / 'cache'), 'structured_doc': True})
    with patch.object(openpyxl, 'load_workbook', wraps=openpyxl.load_workbook) as load_workbook:
        pages = tool.call({'url': str(path)})

    load_workbook.assert_called_once()
    assert [page['page_num'] for page in pages] == [1, 2]
    for page, (sheet, value) in zip(pages, [('Summary', 'Total'), ('Details', 'Apples')]):
        table = page['content'][0]['table'].splitlines()
        assert table[0] == f'### Sheet: {sheet}'
        assert table[1].strip('| ') == 'Item'
        assert table[-1].strip('| ') == value


if __name__ == '__main__':
    test_simple_doc_parser()
