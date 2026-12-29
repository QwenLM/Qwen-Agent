from pathlib import Path

import pytest
from docx import Document
from pptx import Presentation
from pptx.util import Inches

from qwen_agent.tools.simple_doc_parser import parse_ppt, parse_word


ROWS = [("Name", "Notes"), ("Valve | part", "line 1\nline 2"), ("Pump", r"C:\folder\|suffix")]


def _assert_table(table: str):
    lines = table.splitlines()
    assert len(lines) == 3
    assert r"Valve \| part" in lines[1]
    assert "line 1<br>line 2" in lines[1]
    assert r"C:\\folder\\\|suffix" in lines[2]


def test_docx_table_cells_are_escaped(tmp_path: Path):
    document = Document()
    table = document.add_table(rows=3, cols=2)
    for row_index, row in enumerate(ROWS):
        for column_index, text in enumerate(row):
            table.cell(row_index, column_index).text = text
    path = tmp_path / "sample.docx"
    document.save(path)
    pages = parse_word(str(path))
    _assert_table(pages[0]["content"][0]["table"])


@pytest.mark.parametrize("line_break", ["\n", "\v"])
def test_pptx_table_cells_are_escaped(tmp_path: Path, line_break: str):
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    table = slide.shapes.add_table(3, 2, Inches(1), Inches(1), Inches(5), Inches(2)).table
    for row_index, row in enumerate(ROWS):
        for column_index, text in enumerate(row):
            table.cell(row_index, column_index).text = text.replace("\n", line_break)
    path = tmp_path / "sample.pptx"
    deck.save(path)
    pages = parse_ppt(str(path))
    _assert_table(pages[0]["content"][0]["table"])
