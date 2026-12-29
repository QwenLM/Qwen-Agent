import dashscope
import pytest
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, GenerationResponse

from qwen_agent.llm import get_chat_model
from qwen_agent.llm.base import ModelServiceError
from qwen_agent.llm.schema import Message


def _response(content):
    return GenerationResponse.from_api_response(
        DashScopeAPIResponse(status_code=200,
                             output={
                                 'choices': [{
                                     'message': {
                                         'role': 'assistant',
                                         'content': content,
                                         'reasoning_content': '',
                                     },
                                     'finish_reason': 'stop',
                                 }],
                             },
                             usage={
                                 'input_tokens': 4,
                                 'output_tokens': 1
                             }))


def _error(code):
    return GenerationResponse.from_api_response(
        DashScopeAPIResponse(status_code=code, code=str(code), message='simulated service error'))


@pytest.fixture
def make_model(monkeypatch):
    monkeypatch.setattr(dashscope, 'api_key', 'offline-test')
    monkeypatch.delenv('QWEN_AGENT_USE_RAW_API', raising=False)

    def make(raw, max_retries):
        generate_cfg = {'max_retries': max_retries}
        if not raw:
            generate_cfg['use_raw_api'] = False
        llm = get_chat_model({
            'model': 'qwen-plus',
            'model_server': 'dashscope',
            'api_key': 'offline-test',
            'generate_cfg': generate_cfg,
        })
        assert llm.use_raw_api is raw
        return llm

    return make


@pytest.mark.parametrize('raw', [True, False])
@pytest.mark.parametrize('code,max_retries,succeeds,expected_calls,expected_sleeps', [
    (503, 1, True, 2, 1),
    (503, 0, False, 1, 0),
    (400, 3, False, 1, 0),
])
def test_stream_retry_policy(monkeypatch, make_model, raw, code, max_retries, succeeds, expected_calls,
                             expected_sleeps):
    llm = make_model(raw, max_retries)
    responses = iter([[_error(code)], [_response('ok')]])
    calls = []
    sleeps = []

    def fake_call(*args, **kwargs):
        calls.append(kwargs)
        return iter(next(responses))

    monkeypatch.setattr(dashscope.Generation, 'call', fake_call)
    monkeypatch.setattr('qwen_agent.llm.base.time.sleep', sleeps.append)

    if succeeds:
        output = list(llm.chat([Message('user', 'hello')]))
        assert output[-1][-1].content == 'ok'
    else:
        with pytest.raises(ModelServiceError) as exc:
            list(llm.chat([Message('user', 'hello')]))
        assert exc.value.code == str(code)

    assert len(calls) == expected_calls
    assert len(sleeps) == expected_sleeps


@pytest.mark.parametrize('raw', [True, False])
def test_retry_mid_stream_restarts_full_response(monkeypatch, make_model, raw):
    llm = make_model(raw, max_retries=1)
    responses = iter([[_response('partial'), _error(503)], [_response('new'), _response(' answer')]])
    calls = []

    def fake_call(*args, **kwargs):
        calls.append(kwargs)
        return iter(next(responses))

    monkeypatch.setattr(dashscope.Generation, 'call', fake_call)
    monkeypatch.setattr('qwen_agent.llm.base.time.sleep', lambda _: None)

    output = list(llm.chat([Message('user', 'hello')]))
    assert [messages[-1].content for messages in output] == ['partial', 'new', 'new answer']
    assert len(calls) == 2
    assert calls[0]['messages'] == calls[1]['messages']
    assert calls[0]['seed'] == calls[1]['seed']


@pytest.mark.parametrize('raw', [True, False])
def test_stream_retry_exhaustion(monkeypatch, make_model, raw):
    llm = make_model(raw, max_retries=1)
    calls = []

    def fake_call(*args, **kwargs):
        calls.append(kwargs)
        return iter([_error(503)])

    monkeypatch.setattr(dashscope.Generation, 'call', fake_call)
    monkeypatch.setattr('qwen_agent.llm.base.time.sleep', lambda _: None)

    with pytest.raises(ModelServiceError, match='Maximum number of retries'):
        list(llm.chat([Message('user', 'hello')]))
    assert len(calls) == 2
