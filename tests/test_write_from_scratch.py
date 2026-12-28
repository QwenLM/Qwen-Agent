import pytest

from qwen_agent.agents.write_from_scratch import is_roman_numeral


@pytest.mark.parametrize("value", ["I", "V", "III. Methods", "IV)", "II、"])
def test_roman_numeral_headings(value):
    assert is_roman_numeral(value)


@pytest.mark.parametrize("value", ["Introduction", "Methods", "Various", "Details", "Conclusion", ""])
def test_ordinary_words_are_not_roman_numerals(value):
    assert not is_roman_numeral(value)
