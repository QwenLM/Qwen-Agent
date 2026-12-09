# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from qwen_agent.tools import SimpleDocParser


def test_excel_keeps_leading_zeros_in_text_cells(tmp_path):
    pytest.importorskip('pandas')
    pytest.importorskip('tabulate')
    openpyxl = pytest.importorskip('openpyxl')

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(['Account ID', 'Amount'])
    sheet.append(['00123', 7.5])
    sheet.append(['00456', 12])
    path = tmp_path / 'orders.xlsx'
    workbook.save(path)

    parser = SimpleDocParser({'path': str(tmp_path / 'parser-cache')})
    markdown = parser.call({'url': str(path)})

    assert '| 00123 | 7.5 |' in markdown
    assert '| 00456 | 12 |' in markdown
