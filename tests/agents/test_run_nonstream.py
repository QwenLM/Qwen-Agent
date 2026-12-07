import gc
import weakref

import pytest

from qwen_agent import Agent
from qwen_agent.llm.schema import Message


def test_run_nonstream_releases_intermediate_responses():

    class StreamingAgent(Agent):

        def _run(self, messages, **kwargs):
            first = Message('assistant', 'a')
            first_ref = weakref.ref(first)
            yield [first]
            del first
            yield [Message('assistant', 'ab')]
            gc.collect()
            assert first_ref() is None
            yield [Message('assistant', 'abc')]

    result = StreamingAgent().run_nonstream([Message('user', 'hello')])
    assert result == [Message('assistant', 'abc')]


def test_run_nonstream_returns_an_empty_final_response():

    class StreamingAgent(Agent):

        def _run(self, messages, **kwargs):
            yield [Message('assistant', 'partial')]
            yield []

    assert StreamingAgent().run_nonstream([{'role': 'user', 'content': 'hello'}]) == []


def test_run_nonstream_empty_stream():

    class EmptyAgent(Agent):

        def _run(self, messages, **kwargs):
            return iter(())

    with pytest.raises(ValueError):
        EmptyAgent().run_nonstream([])
