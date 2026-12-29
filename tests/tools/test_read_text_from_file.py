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

from qwen_agent.tools.simple_doc_parser import parse_txt
from qwen_agent.utils.utils import read_text_from_file


def test_read_text_from_file_detects_non_utf8_encoding(tmp_path):
    path = tmp_path / 'gbk.txt'
    text = '这是一个用 GBK 编码保存的文本文件，用来检查编码自动检测。' * 3
    path.write_bytes(text.encode('gbk'))
    assert read_text_from_file(str(path)) == text


def test_read_text_from_file_undecodable_content_is_not_none_string(tmp_path):
    path = tmp_path / 'binary.txt'
    # charset_normalizer cannot detect an encoding for this binary content.
    path.write_bytes(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + bytes(range(128, 256)) * 2)
    content = read_text_from_file(str(path))
    assert content != 'None'
    assert 'PNG' in content


def test_parse_txt_undecodable_content_is_not_none_string(tmp_path):
    path = tmp_path / 'binary.txt'
    path.write_bytes(bytes(range(128, 256)) * 4)
    pages = parse_txt(str(path))
    assert [para['text'] for para in pages[0]['content']] != ['None']
