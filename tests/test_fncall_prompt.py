import json

from qwen_agent.llm.fncall_prompts.qwen_fncall_prompt import remove_trailing_comment_of_fn_args


def test_removes_comment_with_braces():
    raw = '{"code": "print(1)"} <!-- e.g. {"x": 2} -->'
    cleaned = remove_trailing_comment_of_fn_args(raw)
    assert cleaned == '{"code": "print(1)"}'
    assert json.loads(cleaned) == {"code": "print(1)"}


def test_keeps_braces_inside_strings():
    raw = '{"text": "curly } brace", "n": 1} <!-- note {"k": 2} -->'
    cleaned = remove_trailing_comment_of_fn_args(raw)
    assert cleaned == '{"text": "curly } brace", "n": 1}'
    assert json.loads(cleaned) == {"text": "curly } brace", "n": 1}


def test_keeps_nested_objects():
    raw = '{"a": {"b": 1}} <!-- c -->'
    assert remove_trailing_comment_of_fn_args(raw) == '{"a": {"b": 1}}'


def test_unbalanced_input_unchanged():
    raw = '{"a": 1'
    assert remove_trailing_comment_of_fn_args(raw) == raw
