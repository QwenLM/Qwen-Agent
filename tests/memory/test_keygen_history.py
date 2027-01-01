import json
from unittest.mock import Mock

import pytest

from qwen_agent.agents.keygen_strategies import gen_keyword_with_knowledge
from qwen_agent.llm.schema import ContentItem, FunctionCall, Message
from qwen_agent.memory import Memory
from qwen_agent.utils.tokenization_qwen import count_tokens


def run_keygen(messages, **rag_cfg):
    llm = Mock()
    responses = ['{"keywords_en": ["Everest"]}']
    if rag_cfg.get('rag_keygen_strategy', '').startswith('SplitQuery'):
        responses.insert(0, '{"information": ["高度"]}')
    llm.chat.side_effect = [[[Message('assistant', text)]] for text in responses]
    mem = Memory(llm=llm, files=['guide.pdf'], rag_cfg=rag_cfg)
    retrieval = Mock(return_value=[])
    mem.function_map['retrieval'].call = retrieval
    mem.run_nonstream(messages)
    return [call.kwargs['messages'] for call in llm.chat.call_args_list], retrieval.call_args.args[0]['query']


@pytest.mark.parametrize(
    'strategy',
    ['GenKeyword', 'SplitQueryThenGenKeyword', 'GenKeywordWithKnowledge', 'SplitQueryThenGenKeywordWithKnowledge'])
def test_keygen_sees_only_recent_text_turns(strategy, monkeypatch):
    monkeypatch.setattr(gen_keyword_with_knowledge.GenKeywordWithKnowledge, '_call_tool', lambda *args: 'Everest')
    question, answer = '世界最高峰是什么？', '珠穆朗玛峰。'
    messages = [
        Message('system', 'Private instructions'),
        Message('user', 'Old topic'),
        Message('assistant', 'Old answer'),
        Message('user', [ContentItem(text=question), ContentItem(image='map.png')]),
        Message('assistant', '', function_call=FunctionCall('lookup', '{}')),
        Message('function', 'Internal result', name='lookup'),
        Message('assistant', answer, reasoning_content='Private reasoning'),
        Message('user', '它有多高？'),
    ]
    prompts, query = run_keygen(messages,
                                rag_keygen_strategy=strategy,
                                rag_keygen_history_tokens=count_tokens(question) + count_tokens(answer))

    split = strategy.startswith('SplitQuery')
    assert len(prompts) == (2 if split else 1)
    for prompt in prompts:
        assert prompt[:-1] == [Message('user', question), Message('assistant', answer)]
    assert '它有多高？' in prompts[0][-1].content
    expected = '高度' if split else '它有多高？'
    assert expected in prompts[-1][-1].content
    assert json.loads(query)['text'] == expected


@pytest.mark.parametrize('cfg', [{}, {'rag_keygen_history_tokens': 0}, {'rag_keygen_history_tokens': 1}])
def test_keygen_does_not_send_partial_turns(cfg):
    messages = [Message('user', 'Which mountain is the tallest?'), Message('assistant', 'Everest')]
    follow_up = Message('user', 'How high is it?')
    assert run_keygen(messages + [follow_up], **cfg) == run_keygen([follow_up])


def test_history_preserves_turn_order_and_stops_at_an_unanswered_question():
    history = [
        Message('user', 'First'),
        Message('assistant', 'One'),
        Message('user', 'Next'),
        Message('assistant', 'Two')
    ]
    question = Message('user', 'Compare them.')
    prompts, _ = run_keygen(history + [question], rag_keygen_history_tokens=100)
    assert prompts[0][:-1] == history
    prompts, _ = run_keygen(history + [Message('user', 'New topic'), question], rag_keygen_history_tokens=100)
    assert len(prompts[0]) == 1


def test_keygen_history_does_not_change_raw_retrieval():
    prompts, query = run_keygen(
        [Message('user', 'Everest'), Message('user', 'How high is it?')],
        rag_keygen_strategy='None',
        rag_keygen_history_tokens=100)
    assert not prompts
    assert query == 'How high is it?'


def test_history_leaves_only_the_remaining_budget_for_vocabulary(monkeypatch):
    cls = gen_keyword_with_knowledge.GenKeywordWithKnowledge
    monkeypatch.setattr(cls, '_call_tool', lambda *args: 'alpha beta gamma delta')
    messages = [Message('user', 'Which peak?'), Message('assistant', 'Everest'), Message('user', 'How high?')]
    budget = count_tokens(cls.PROMPT_TEMPLATE['en']) + sum(count_tokens(m.content) for m in messages) + 100
    monkeypatch.setattr(gen_keyword_with_knowledge, 'DEFAULT_MAX_INPUT_TOKENS', budget + 1)
    prompts, _ = run_keygen(messages, rag_keygen_strategy='GenKeywordWithKnowledge', rag_keygen_history_tokens=100)
    assert prompts[0][:-1] == messages[:-1]
    assert 'alpha' in prompts[0][-1].content
    assert 'beta' not in prompts[0][-1].content


def test_follow_up_keywords_reach_document_search():
    from qwen_agent.tools import KeywordSearch

    # Stand in for a model that resolves the subject from the preceding answer.
    def chat(messages, **kwargs):
        keywords = [messages[-2].content] if len(messages) > 1 else []
        return [[Message('assistant', json.dumps({'keywords_en': keywords}))]]

    llm = Mock()
    llm.chat.side_effect = chat
    messages = [
        Message('user', 'Which peak is tallest?'),
        Message('assistant', 'Everest'),
        Message('user', 'How high is it?')
    ]
    search = KeywordSearch()
    docs = ['Denali elevation', 'Everest elevation', 'Kilimanjaro elevation']

    def retrieve(params, **kwargs):
        return search.call({'query': params['query']}, docs=docs, max_ref_token=count_tokens(docs[1]))

    mem = Memory(llm=llm, files=['guide.pdf'], rag_cfg={'rag_keygen_history_tokens': 100})
    mem.function_map['retrieval'].call = retrieve
    result = mem.run_nonstream(messages)
    assert [doc['url'] for doc in json.loads(result[0].content)] == ['doc_1']
    assert llm.chat.call_count == 1
