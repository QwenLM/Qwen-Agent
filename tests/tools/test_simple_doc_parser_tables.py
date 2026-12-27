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

from pathlib import Path
from tempfile import TemporaryDirectory

from qwen_agent.tools import SimpleDocParser
from qwen_agent.tools.simple_doc_parser import escape_md_table_cell

ROWS = [('Name', 'Notes'), ('Valve | part', 'line 1\nline 2'), ('Pump', r'C:\folder\|suffix')]


def _table_text(path: Path) -> str:
    tool = SimpleDocParser({'path': str(path.parent / 'cache'), 'structured_doc': True})
    pages = tool.call({'url': str(path)})
    table, = [item['table'] for page in pages for item in page['content'] if 'table' in item]
    return table


def _write_docx(path: Path) -> None:
    from docx import Document
    document = Document()
    table = document.add_table(rows=len(ROWS), cols=2)
    for row_index, row in enumerate(ROWS):
        for column_index, text in enumerate(row):
            table.cell(row_index, column_index).text = text
    document.save(path)


def _write_pptx(path: Path) -> None:
    from pptx import Presentation
    from pptx.util import Inches
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    table = slide.shapes.add_table(len(ROWS), 2, Inches(1), Inches(1), Inches(5), Inches(2)).table
    for row_index, row in enumerate(ROWS):
        for column_index, text in enumerate(row):
            table.cell(row_index, column_index).text = text
    deck.save(path)


def test_escape_md_table_cell():
    assert escape_md_table_cell('Valve | part') == r'Valve \| part'
    assert escape_md_table_cell('line 1\nline 2') == 'line 1<br>line 2'
    assert escape_md_table_cell(r'C:\folder\|suffix') == r'C:\\folder\\\|suffix'


def test_docx_table_cells_keep_rows_and_escapes():
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'sample.docx'
        _write_docx(path)
        table = _table_text(path)

    assert table.splitlines() == [
        '|Name|Notes|',
        r'|Valve \| part|line 1<br>line 2|',
        r'|Pump|C:\\folder\\\|suffix|',
    ]


def test_pptx_table_cells_keep_rows_and_escapes():
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'sample.pptx'
        _write_pptx(path)
        table = _table_text(path)

    assert table.splitlines() == [
        '|Name|Notes|',
        r'|Valve \| part|line 1<br>line 2|',
        r'|Pump|C:\\folder\\\|suffix|',
    ]
