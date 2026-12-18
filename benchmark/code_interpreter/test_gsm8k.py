from metrics.gsm8k import INVALID_ANS, extract_answer, is_correct


def test_numeric_answers_at_line_boundaries():
    assert is_correct('42', '#### 42')
    assert is_correct('We start with 10.\n-3', '#### -3')
    assert is_correct('1,234\n', '#### 1234')


def test_trailing_zero_is_part_of_the_decimal():
    assert is_correct('The total is $12.50.', '#### 12.5')
    assert not is_correct('The total is $12.50.', '#### 12')
    assert extract_answer('No answer') == INVALID_ANS
