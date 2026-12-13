from qwen_agent.llm.oai import TextChatAtOAI
from qwen_agent.llm.schema import ASSISTANT, USER, Message


class MemoryCache(dict):

    def set(self, key, value):
        self[key] = value


def test_delta_stream_bypasses_cache_without_poisoning_full_responses(monkeypatch):
    model = TextChatAtOAI({'api_key': 'test', 'generate_cfg': {'use_raw_api': False,
                                                            'max_input_tokens': 0}})
    model.cache = MemoryCache()
    calls = []

    def stream(messages, delta_stream, generate_cfg):
        calls.append(delta_stream)
        fragments = ['Hello', ' from', ' Qwen'] if delta_stream else ['Hello', 'Hello from Qwen']
        for fragment in fragments:
            yield [Message(role=ASSISTANT, content=fragment)]

    monkeypatch.setattr(model, '_chat_stream', stream)
    messages = [Message(role=USER, content='hello')]
    assert ''.join(batch[0].content for batch in model.chat(messages, delta_stream=True)) == 'Hello from Qwen'
    assert not model.cache
    assert list(model.chat(messages))[-1][0].content == 'Hello from Qwen'
    assert len(model.cache) == 1
    assert ''.join(batch[0].content for batch in model.chat(messages, delta_stream=True)) == 'Hello from Qwen'
    assert list(model.chat(messages))[-1][0].content == 'Hello from Qwen'
    assert model.chat(messages, stream=False)[0].content == 'Hello from Qwen'
    assert calls == [True, False, True]


def test_interrupted_delta_does_not_write_cache(monkeypatch):
    model = TextChatAtOAI({'api_key': 'test', 'generate_cfg': {'use_raw_api': False,
                                                            'max_input_tokens': 0}})
    model.cache = MemoryCache()

    def stream(messages, delta_stream, generate_cfg):
        yield [Message(role=ASSISTANT, content='partial')]
        raise RuntimeError('interrupted')

    monkeypatch.setattr(model, '_chat_stream', stream)
    output = model.chat([Message(role=USER, content='hello')], delta_stream=True)
    assert next(output)[0].content == 'partial'
    output.close()
    assert not model.cache
