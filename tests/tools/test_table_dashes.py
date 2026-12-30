import pytest

from qwen_agent.tools.simple_doc_parser import df_to_md


def test_dash_runs_are_only_shortened_in_markdown_separator():
    pd = pytest.importorskip('pandas')
    pytest.importorskip('tabulate')
    table = df_to_md(pd.DataFrame({'long header': ['--------', ':---------:']}))
    _, separator, first, second = table.splitlines()
    assert '------' not in separator
    assert '--------' in first
    assert ':---------:' in second
