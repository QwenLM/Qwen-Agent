from pathlib import Path

from openpyxl import Workbook

from qwen_agent.tools.simple_doc_parser import parse_excel


def test_excel_text_cells_keep_leading_zeros(tmp_path: Path):
    path = tmp_path / "orders.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Account ID", "Amount"])
    sheet.append(["00123", 7.5])
    sheet.append(["00456", 12])
    workbook.save(path)

    pages = parse_excel(str(path))
    table = pages[0]["content"][0]["table"]
    assert "00123" in table
    assert "00456" in table
    assert "7.5" in table
