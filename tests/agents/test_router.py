# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from qwen_agent.agents import Assistant, Router
from qwen_agent.llm.function_calling import BaseFnCallModel
from qwen_agent.llm.schema import ContentItem, Message


def test_router():
    llm_cfg = {'model': 'qwen-max'}
    llm_cfg_vl = {'model': 'qwen-vl-max'}
    tools = ['amap_weather']

    # Define a vl agent
    bot_vl = Assistant(llm=llm_cfg_vl, name='多模态助手', description='可以理解图像内容。')

    # Define a tool agent
    bot_tool = Assistant(
        llm=llm_cfg,
        name='天气预报助手',
        description='可以查询天气',
        function_list=tools,
    )

    # define a router (Simultaneously serving as a text agent)
    bot = Router(llm=llm_cfg, agents=[bot_vl, bot_tool])
    messages = [
        Message('user', [
            ContentItem(text='描述图片'),
            ContentItem(image='https://dashscope.oss-cn-beijing.aliyuncs.com/images/dog_and_girl.jpeg'),
        ])
    ]

    *_, last = bot.run(messages)
    assert isinstance(last[-1].content, str)

    messages = [Message('user', '海淀区天气')]

    *_, last = bot.run(messages)
    assert last[-3].function_call.name == 'amap_weather'
    assert last[-3].function_call.arguments == '{"location": "海淀区"}'
    assert last[-2].name == 'amap_weather'
    assert len(last[-1].content) > 0


class FixedReplyModel(BaseFnCallModel):

    def __init__(self, reply):
        super().__init__()
        self.reply = reply
        self.calls = 0

    def _chat_no_stream(self, messages, generate_cfg):
        self.calls += 1
        return [Message('assistant', self.reply)]

    def _chat_stream(self, messages, delta_stream, generate_cfg):
        yield self._chat_no_stream(messages, generate_cfg)


@pytest.mark.parametrize(('reply', 'delegates'), [
    ('You can delegate with Call: Reviewer', False),
    ('Call: 555-0100', False),
    ('Call', False),
    ('Call:', False),
    ('Call: Reviewer\nis an example of the delegation syntax.', False),
    ('  Call: Reviewer\n', True),
])
def test_router_only_delegates_explicit_commands(reply, delegates):
    router_model = FixedReplyModel(reply)
    other_model = FixedReplyModel('Wrong agent')
    review_model = FixedReplyModel('Reviewed')
    router = Router(llm=router_model,
                    agents=[Assistant(llm=other_model, name='Other'),
                            Assistant(llm=review_model, name='Reviewer')])

    result = list(router.run([Message('user', 'Can you help?')]))[-1][-1]

    assert other_model.calls == 0
    assert review_model.calls == int(delegates)
    if delegates:
        assert result.name == 'Reviewer'
        assert result.content == 'Reviewed'
    else:
        assert result.content == reply
