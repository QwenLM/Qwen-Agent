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

from openpyxl import Workbook

from qwen_agent.tools.simple_doc_parser import parse_excel


def _write_workbook(path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(['Account ID', 'Amount'])
    sheet.append(['00123', 7.5])
    sheet.append(['00456', 12])
    workbook.save(path)


def test_excel_text_cells_keep_leading_zeros(tmp_path):
    path = tmp_path / 'orders.xlsx'
    _write_workbook(path)

    pages = parse_excel(str(path))
    table = pages[0]['content'][0]['table']

    assert '| 00123 | 7.5 |' in table
    assert '| 00456 | 12 |' in table
    assert '| 123 | 7.5 |' not in table
