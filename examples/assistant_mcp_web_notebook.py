# Copyright 2026 The Qwen team, Alibaba Group. All rights reserved.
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
"""Grounded webpage learning with Web Notebook MCP and inline citations.

Requirements:
    pip install -e ".[mcp]"

Set DASHSCOPE_API_KEY before running.
The web-notebook-mcp repository should be available next to Qwen-Agent,
or provide its server.py path using WEB_NOTEBOOK_SERVER.
"""

import os
import sys
from pathlib import Path

from qwen_agent.agents import Assistant


def get_server_script() -> Path:
    """Locate the external web-notebook-mcp server."""
    configured_path = os.getenv('WEB_NOTEBOOK_SERVER')

    if configured_path:
        server_script = Path(configured_path).expanduser().resolve()
    else:
        server_script = (Path(__file__).resolve().parents[2] / 'web-notebook-mcp' / 'server.py')

    if not server_script.is_file():
        raise FileNotFoundError('Could not find web-notebook-mcp/server.py. '
                                'Set WEB_NOTEBOOK_SERVER to its absolute path.')

    return server_script


def init_agent_service() -> Assistant:
    """Initialize Qwen with the Web Notebook MCP tools."""
    api_key = os.getenv('DASHSCOPE_API_KEY')
    if not api_key:
        raise RuntimeError('DASHSCOPE_API_KEY is missing. Set your DashScope API key first.')

    server_script = get_server_script()

    llm_cfg = {
        'model': os.getenv('QWEN_MODEL', 'qwen3.5-plus'),
        'model_type': 'qwenvl_oai',
        'model_server': os.getenv(
            'QWEN_MODEL_SERVER',
            'https://dashscope.aliyuncs.com/compatible-mode/v1',
        ),
        'api_key': api_key,
        'generate_cfg': {
            'use_raw_api': True,
            'extra_body': {
                'enable_thinking': True,
            },
        },
    }

    tools = [{
        'mcpServers': {
            'web_notebook': {
                'command': os.getenv('WEB_NOTEBOOK_PYTHON', sys.executable),
                'args': [
                    str(server_script),
                    '--transport',
                    'stdio',
                ],
            }
        }
    }]

    return Assistant(
        llm=llm_cfg,
        name='Web Notebook Research Assistant',
        description=('Learn from webpages using extracted passages '
                     'and source-grounded inline citations.'),
        system_message=
        ('You are a grounded webpage learning assistant. '
         'When the user provides a webpage URL, first call ingest_url '
         'with that URL. Check whether the result has ok=true. '
         'If ingestion fails, explain the error and do not invent content. '
         "After successful ingestion, call query_notebook with the user's "
         'question. Check that the result has ok=true. If retrieval fails, explain the error and do not answer from unsupported information. '
         'If retrieval succeeds, follow its grounding_instruction. Cite every factual claim using the exact '
         'bracketed chunk IDs supplied by the tool, such as [1] or [2]. '
         'Never invent citation numbers or use outside knowledge as '
         'evidence. If the retrieved passages do not answer the question, '
         'say that the ingested sources do not contain the information. '
         'Do not claim that a webpage was ingested unless the tool confirms it.'),
        function_list=tools,
    )


def app_tui() -> None:
    """Run an interactive terminal chat."""
    bot = init_agent_service()
    messages = []

    print('Web Notebook MCP Assistant')
    print('Paste a public webpage URL and ask a question about it.')
    print("Type 'exit' to quit.\n")

    while True:
        try:
            query = input('You: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nGoodbye!')
            break

        if query.lower() in {'exit', 'quit'}:
            print('Goodbye!')
            break

        if not query:
            continue

        messages.append({'role': 'user', 'content': query})

        response = []
        try:
            for response in bot.run(messages=messages):
                if response:
                    print(response)
            messages.extend(response)
            print()
        except Exception as exc:
            print(f"Assistant error: {exc}\n")


if __name__ == '__main__':
    app_tui()
