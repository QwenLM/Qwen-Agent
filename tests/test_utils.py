import pytest

from qwen_agent.utils.utils import get_basename_from_url


@pytest.mark.parametrize(
    "value, expected",
    [
        ("", ""),
        ("/", ""),
        ("/mnt/a/b/c", "c"),
        ("https://github.com/here?k=v", "here"),
        ("https://github.com/", "github.com"),
        ("https://github.com/?k=v", "github.com"),
        ("https://github.com/path/", "github.com"),
    ],
)
def test_get_basename_from_url(value, expected):
    assert get_basename_from_url(value) == expected
