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

from qwen_agent.tools.simple_doc_parser import SimpleDocParser
from qwen_agent.utils.utils import get_file_type


def test_csv_with_hash_in_local_filename(tmp_path):
    path = tmp_path / 'Report #2.csv'
    path.write_text('city,count\nParis,12\n', encoding='utf-8')
    parser = SimpleDocParser({'path': str(tmp_path / 'cache'), 'structured_doc': True})

    pages = parser.call({'url': str(path)})

    assert 'Paris' in pages[0]['content'][0]['table']


def test_hash_in_local_directory(tmp_path):
    folder = tmp_path / 'Project #3'
    folder.mkdir()
    path = folder / 'report.xlsx'
    path.touch()
    assert get_file_type(str(path)) == 'xlsx'


def test_remote_extension_ignores_query_and_fragment():
    assert get_file_type('https://example.org/report.csv?download=1#summary.pdf') == 'csv'


def test_file_uri_with_encoded_extension(tmp_path):
    path = tmp_path / 'report.csv'
    path.touch()
    assert get_file_type(path.as_uri().replace('.csv', '%2Ecsv')) == 'csv'
