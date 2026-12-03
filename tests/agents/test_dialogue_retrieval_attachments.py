from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_agent.agents import DialogueRetrievalAgent, dialogue_retrieval_agent
from qwen_agent.llm.schema import ASSISTANT, USER, ContentItem, Message


@pytest.mark.parametrize('video', ['sample.mp4', ['frame-1.jpg', 'frame-2.jpg']], ids=['video-file', 'frames'])
def test_dialogue_retrieval_forwards_video_with_history(tmp_path, monkeypatch, video):
    monkeypatch.setattr(dialogue_retrieval_agent, 'DEFAULT_WORKSPACE', str(tmp_path))
    received = []

    def chat(messages, **kwargs):
        received.append(messages[-1])
        yield [Message(role=ASSISTANT, content='Video described.')]

    llm = SimpleNamespace(model='test-model', model_type='test', chat=chat)
    agent = DialogueRetrievalAgent(llm=llm)
    image = ContentItem(image='sample.jpg')
    attachment = ContentItem(video=video)
    messages = [
        Message(role=USER, content='Earlier context.'),
        Message(role=ASSISTANT, content='Acknowledged.'),
        Message(role=USER, content=[ContentItem(text='Describe the video.'), image, attachment]),
    ]

    response = agent.run_nonstream(messages, knowledge='[{"url":"reference.txt","text":["Offline reference."]}]')

    assert response[-1].content == 'Video described.'
    [user_message] = received
    forwarded = user_message.content
    assert forwarded[0].text == 'Describe the video.'
    history = Path(forwarded[1].file)
    assert history.read_text(encoding='utf-8') == 'user: Earlier context.\nassistant: Acknowledged.'
    assert forwarded[2:] == [image, attachment]
