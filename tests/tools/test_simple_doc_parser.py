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

from qwen_agent.tools import SimpleDocParser
from qwen_agent.tools.simple_doc_parser import postprocess_page_content


def test_pdf_table_only_removes_contained_text():
    from pdfminer.layout import LTComponent

    table = {'table': 'cell', 'obj': LTComponent((10, 10, 80, 80))}
    inside = {'text': 'cell', 'obj': LTComponent((15, 20, 50, 30))}
    crossing = {'text': 'caption', 'obj': LTComponent((15, 5, 90, 15))}
    assert postprocess_page_content([table, inside, crossing]) == [{'table': 'cell'}, {'text': 'caption'}]


def test_simple_doc_parser():
    tool = SimpleDocParser()
    res = tool.call({'url': 'https://qianwen-res.oss-cn-beijing.aliyuncs.com/QWEN_TECHNICAL_REPORT.pdf'})
    print(res)


if __name__ == '__main__':
    test_simple_doc_parser()
