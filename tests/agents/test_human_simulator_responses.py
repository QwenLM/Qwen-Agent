from unittest.mock import Mock

import pytest

from qwen_agent.agents.human_simulator import STOP, HumanSimulator
from qwen_agent.llm.schema import ASSISTANT, USER, ContentItem, Message


@pytest.mark.parametrize(
    'content',
    [
        '[]',
        'null',
        '{"question": "What happened?"}',
        '"What happened?"',
        '[42]',
        'Unparseable reply',
        [ContentItem(text='What happened?')],
    ],
)
def test_human_simulator_stops_on_unusable_questions(content):
    llm = Mock()
    llm.chat.return_value = iter([[Message(role=ASSISTANT, content=content)]])
    simulator = HumanSimulator(llm=llm)

    response = simulator.run_nonstream([Message(role=USER, content='Start')])

    assert response[-1].content == STOP


def test_human_simulator_selects_question_from_valid_list():
    llm = Mock()
    llm.chat.return_value = iter([[
        Message(role=ASSISTANT, content='["What happened?", "What happens next?"]'),
    ]])
    simulator = HumanSimulator(llm=llm)

    response = simulator.run_nonstream([Message(role=USER, content='Start')], seed=1)

    assert response[-1].content == 'What happened?'
