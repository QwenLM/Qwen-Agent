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

from qwen_agent.utils.tokenization_qwen import IMEND, IMSTART, tokenizer


@pytest.mark.parametrize('tokens, expected', [
    ([], ''),
    ([IMSTART, IMEND], IMSTART + IMEND),
    ([b'hello', b' world'], 'hello world'),
    ([b'\xe4', b'\xb8\xad', IMEND, IMSTART, b'\xe6\x96', b'\x87'], f'中{IMEND}{IMSTART}文'),
    ([b'\xe4', IMEND, b'\xb8\xad'], f'\ufffd{IMEND}\ufffd\ufffd'),
])
def test_convert_tokens_to_string(tokens, expected):
    assert tokenizer.convert_tokens_to_string(tokens) == expected


def test_decode_errors(monkeypatch):
    tokens = [b'a\xe4', IMEND, b'b\xe6']
    monkeypatch.setattr(tokenizer, 'errors', 'ignore')
    assert tokenizer.convert_tokens_to_string(tokens) == f'a{IMEND}b'
    monkeypatch.setattr(tokenizer, 'errors', 'strict')
    with pytest.raises(UnicodeDecodeError):
        tokenizer.convert_tokens_to_string(tokens)


def test_reject_invalid_token():
    with pytest.raises(TypeError):
        tokenizer.convert_tokens_to_string([b'a', 42])
