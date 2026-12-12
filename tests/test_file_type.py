from unittest.mock import patch

from qwen_agent.utils.utils import get_file_type


def test_office_download_without_extension():
    url = 'https://example.org/download?id=42'
    cases = {
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
        'application/vnd.openxmlformats-officedocument.presentationml.presentation': 'pptx',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'xlsx',
        'application/vnd.ms-excel': 'xls',
        'Application/PDF; charset=binary': 'pdf',
        'application/msword': 'docx',
        'application/octet-stream': 'html',
    }
    for content_type, expected in cases.items():
        with patch('qwen_agent.utils.utils.get_content_type_by_head_request', return_value=content_type):
            assert get_file_type(url) == expected


def test_explicit_extension_skips_head():
    with patch('qwen_agent.utils.utils.get_content_type_by_head_request') as head:
        assert get_file_type('https://example.org/report.PDF?id=42') == 'pdf'
        head.assert_not_called()
