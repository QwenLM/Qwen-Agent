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

from qwen_agent.tools.search_tools.keyword_search import split_text_into_keywords

CASES = [
    ('The running dogs were quickly jumping over the lazy foxes, and the foxes kept running.',
     ['run', 'dog', 'quick', 'jump', 'lazi', 'fox', 'fox', 'kept', 'run']),
    ('Generalizations of the generalized algorithm: organization, organizing, organized.',
     ['general', 'general', 'algorithm', 'organiz', 'organiz', 'organiz']),
    ('主要序列转导模型基于复杂的循环或卷积神经网络，包括 encoder 和 decoder，training 3.5 days.',
     ['主要', '序列', '转导', '模型', '基于', '复杂', '循环', '或', '卷积', '神经网络', '包括', 'encod', '和', 'decod', 'train', '3.5', 'day']),
]


def test_split_text_into_keywords_stems_words():
    for _ in range(2):  # the second round is served from the stem cache
        for text, expected in CASES:
            assert split_text_into_keywords(text) == expected
