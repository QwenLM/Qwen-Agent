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

import json

from qwen_agent.tools import KeywordSearch
from qwen_agent.tools.search_tools.keyword_search import parse_keyword, split_text_into_keywords


def test_keyword_search():
    tool = KeywordSearch()
    doc = ('主要序列转导模型基于复杂的循环或卷积神经网络，包括编码器和解码器。性能最好的模型还通过注意力机制连接编码器和解码器。'
           '我们提出了一种新的简单网络架构——Transformer，它完全基于注意力机制，完全不需要递归和卷积。对两个机器翻译任务的实验表明，'
           '这些模型在质量上非常出色，同时具有更高的并行性，并且需要的训练时间显着减少。'
           '我们的模型在 WMT 2014 英语到德语翻译任务中取得了 28.4 BLEU，比现有的最佳结果（包括集成）提高了 2 BLEU 以上。'
           '在 WMT 2014 英法翻译任务中，我们的模型在 8 个 GPU 上训练 3.5 天后，建立了新的单模型最先进 BLEU 分数 41.0，'
           '这只是最佳模型训练成本的一小部分文献中的模型。')
    res = tool.call({'query': '这个模型要训练多久？'}, docs=[doc], max_ref_token=100)
    print(res)

    res = tool.call({'query': '这个模型要训练多久？'}, docs=[doc.split('。')], max_ref_token=100)
    print(res)


def test_parse_keyword_tokenizes_generated_phrases_like_documents():
    query = json.dumps(
        {
            'keywords_zh': ['核心公式'],
            'keywords_en': ['Core Formula', 'Figure 1'],
            'text': 'what is it',
        },
        ensure_ascii=False,
    )
    wordlist = parse_keyword(query)
    doc_tokens = set(split_text_into_keywords('The core formula is shown in Figure 1. 核心公式见下文。'))
    for token in ['核心', '公式', 'core', 'formula', split_text_into_keywords('Figure')[0], '1']:
        assert token in wordlist
        assert token in doc_tokens


def test_keyword_search_matches_generated_phrase_keywords():
    # A Chinese question over an English document: only the generated English keywords can match the text.
    pages = [
        'Introduction. ' + 'This paper studies retrieval systems and their deployment in practice. ' * 40,
        'Related work. ' + 'Prior systems used dense encoders and sparse indexes for documents. ' * 40,
        'Method. The core formula of our approach is the contrastive loss function defined below. ' +
        'We train with large batches and hard negatives. ' * 40,
        'Experiments. ' + 'We evaluate on several benchmarks and report accuracy numbers. ' * 40,
    ]
    query = json.dumps(
        {
            'keywords_zh': ['核心公式', '损失函数'],
            'keywords_en': ['core formula', 'loss function'],
            'text': '这篇论文的核心公式是什么？',
        },
        ensure_ascii=False,
    )
    tool = KeywordSearch()
    res = tool.call({'query': query}, docs=[pages], max_ref_token=400)
    retrieved = '\n'.join(text for doc in res for text in doc['text'])
    assert 'The core formula of our approach' in retrieved
    assert 'Introduction.' not in retrieved


if __name__ == '__main__':
    test_keyword_search()
