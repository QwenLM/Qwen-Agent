import pytest

from qwen_agent.utils.utils import get_file_type


@pytest.mark.parametrize('content, expected', [
    ('<html><p>Hello</p></html>', 'html'),
    ('<HTML><P>Hello</P></HTML>', 'html'),
    ('<DiV class="note">Hello</DiV>', 'html'),
    ('List<Pair>', 'txt'),
])
def test_local_html_tag_case(tmp_path, content, expected):
    path = tmp_path / 'sample.html'
    path.write_text(content, encoding='utf-8')
    assert get_file_type(str(path)) == expected
