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

import pytest

from qwen_agent.tools import SimpleDocParser


@pytest.mark.parametrize('extension', ['docx', 'pptx'])
def test_office_table_cells_keep_their_row_and_column(tmp_path, extension):
    surrounding_text = 'Unchanged surrounding text'
    if extension == 'docx':
        docx = pytest.importorskip('docx')
        document = docx.Document()
        document.add_paragraph(surrounding_text)
        table = document.add_table(rows=3, cols=2)
    else:
        pptx = pytest.importorskip('pptx')
        from pptx.util import Inches

        document = pptx.Presentation()
        slide = document.slides.add_slide(document.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)).text = surrounding_text
        table = slide.shapes.add_table(3, 2, Inches(1), Inches(2), Inches(5), Inches(2)).table

    rows = [('Name', 'Notes'), ('Valve | part', 'line 1\nline 2'), ('Pump', r'C:\folder\|suffix')]
    for row, values in enumerate(rows):
        for column, text in enumerate(values):
            table.cell(row, column).text = text

    document_path = tmp_path / f'table.{extension}'
    document.save(document_path)
    workspace_path = str(tmp_path / 'parser-cache')
    params = {'url': str(document_path)}
    structured = SimpleDocParser({'path': workspace_path, 'structured_doc': True}).call(params)

    table_text = '\n'.join(['|Name|Notes|', r'|Valve \| part|line 1 line 2|', r'|Pump|C:\\folder\\\|suffix|'])
    content = structured[0]['content']
    assert [item.get('text', item.get('table')) for item in content] == [surrounding_text, table_text]
    assert SimpleDocParser({'path': workspace_path}).call(params) == f'{surrounding_text}\n{table_text}'
