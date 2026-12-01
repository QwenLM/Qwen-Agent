import json
from unittest.mock import Mock

import pytest

from qwen_agent.agents.keygen_strategies.split_query_then_gen_keyword import SplitQueryThenGenKeyword
from qwen_agent.llm.schema import ASSISTANT, USER, Message


@pytest.mark.parametrize(
    'split_batches, expected_query',
    [
        ([], 'Explain the example'),
        ([[]], 'Explain the example'),
        ([[Message(role=ASSISTANT, content='')]], 'Explain the example'),
        ([[Message(role=ASSISTANT, content='{"information": ["the example"]}')], []], 'the example'),
    ],
)
def test_keyword_generation_handles_empty_split_batches(split_batches, expected_query):
    keywords = Message(role=ASSISTANT, content='{"keywords_en": ["example"], "keywords_zh": []}')
    llm = Mock()
    llm.chat.side_effect = [iter(split_batches), iter([[keywords]])]
    agent = SplitQueryThenGenKeyword(llm=llm)

    responses = list(agent.run([Message(role=USER, content='Explain the example')], lang='en'))

    assert json.loads(responses[-1][-1].content)['text'] == expected_query
