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

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import qwen_agent.tools.mcp_manager as mcp_manager


class FakeClient:

    def __init__(self, tools=None, resources=False, templates=None):
        self.tools = tools or []
        self.resources = resources
        self.client_id = None
        self.session = SimpleNamespace(list_resource_templates=self.list_resource_templates)
        self.templates = templates

    async def connection_server(self, mcp_server_name, mcp_server):
        return None

    async def list_resource_templates(self):
        return self.templates


def make_tool(schema_field, schema):
    return SimpleNamespace(name='sample_tool', description='A sample MCP tool', **{schema_field: schema})


def run_init_config(monkeypatch, client):
    monkeypatch.setattr(mcp_manager.MCPManager, '_instance', None)
    manager = mcp_manager.MCPManager.__new__(mcp_manager.MCPManager)
    manager.clients = {}
    manager.create_tool_class = Mock(return_value=object())

    monkeypatch.setattr(mcp_manager, 'MCPClient', lambda: client)

    config = {'mcpServers': {'test_server': {'command': 'python', 'args': ['server.py']}}}

    tools = asyncio.run(manager.init_config_async(config))
    return manager, tools


@pytest.mark.parametrize('schema_field', ['input_schema', 'inputSchema'])
def test_init_config_supports_both_tool_schema_formats(monkeypatch, schema_field):
    schema = {'type': 'object', 'properties': {'query': {'type': 'string'}}}
    client = FakeClient(tools=[make_tool(schema_field, schema)])

    manager, tools = run_init_config(monkeypatch, client)

    assert len(tools) == 1
    assert len(manager.create_tool_class.call_args_list) == 1

    registered = manager.create_tool_class.call_args.kwargs
    assert registered['register_name'] == 'test_server-sample_tool'
    assert registered['tool_parameters'] == {
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string'
            }
        },
        'required': []
    }


def test_init_config_rejects_tool_without_schema(monkeypatch):
    tool = SimpleNamespace(name='sample_tool', description='A sample MCP tool')
    client = FakeClient(tools=[tool])

    monkeypatch.setattr(mcp_manager.MCPManager, '_instance', None)
    manager = mcp_manager.MCPManager.__new__(mcp_manager.MCPManager)
    manager.clients = {}
    manager.create_tool_class = Mock()

    monkeypatch.setattr(mcp_manager, 'MCPClient', lambda: client)

    config = {'mcpServers': {'test_server': {'command': 'python', 'args': ['server.py']}}}

    with pytest.raises(ValueError, match='has no input schema'):
        asyncio.run(manager.init_config_async(config))


@pytest.mark.parametrize('templates_field', ['resource_templates', 'resourceTemplates'])
def test_init_config_supports_both_resource_template_formats(monkeypatch, templates_field):
    templates = [SimpleNamespace(name='page_template', uriTemplate='notebook://pages/{page_id}')]
    template_result = SimpleNamespace(**{templates_field: templates})

    client = FakeClient(tools=[], resources=True, templates=template_result)

    manager, tools = run_init_config(monkeypatch, client)

    assert len(tools) == 2

    registered_names = [call.kwargs['register_name'] for call in manager.create_tool_class.call_args_list]
    assert registered_names == ['test_server-list_resources', 'test_server-read_resource']

    read_resource_call = manager.create_tool_class.call_args_list[1]
    description = read_resource_call.kwargs['tool_desc']

    assert 'Resource Templates:' in description
    assert 'page_template' in description


class FakeAsyncContext:

    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False


def test_sse_connection_initializes_session_and_discovers_tools(monkeypatch):
    from contextlib import AsyncExitStack

    client = mcp_manager.MCPClient.__new__(mcp_manager.MCPClient)
    client.session = None
    client.tools = None
    client.exit_stack = AsyncExitStack()
    client.resources = False
    client._last_mcp_server_name = None
    client._last_mcp_server = None
    client.client_id = None

    expected_tools = [SimpleNamespace(name='sample_tool')]
    calls = {}

    class FakeSession:

        def __init__(self, read_stream, write_stream):
            calls['session_streams'] = (read_stream, write_stream)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        async def initialize(self):
            calls['initialized'] = True

        async def list_tools(self):
            return SimpleNamespace(tools=expected_tools)

        async def list_resources(self):
            return SimpleNamespace(resources=[])

    streams = (object(), object())

    def fake_sse_client(url, headers, sse_read_timeout):
        calls['sse'] = {
            'url': url,
            'headers': headers,
            'timeout': sse_read_timeout,
        }
        return FakeAsyncContext(streams)

    monkeypatch.setattr('mcp.ClientSession', FakeSession)
    monkeypatch.setattr('mcp.client.sse.sse_client', fake_sse_client)

    async def run_test():
        try:
            await client.connection_server(
                'test_server',
                {
                    'url': 'http://localhost:8000/sse',
                    'sse_read_timeout': 45,
                },
            )
        finally:
            await client.exit_stack.aclose()

    asyncio.run(run_test())

    assert calls['sse'] == {
        'url': 'http://localhost:8000/sse',
        'headers': {
            'Accept': 'text/event-stream'
        },
        'timeout': 45,
    }
    assert calls['session_streams'] == streams
    assert calls['initialized'] is True
    assert client.tools == expected_tools
