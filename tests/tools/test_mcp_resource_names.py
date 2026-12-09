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

import asyncio
import json
from contextlib import asynccontextmanager

import anyio
import mcp
import mcp.client.stdio
import pytest
from mcp.types import (CallToolResult, EmptyResult, InitializeResult, ListResourcesResult, ListResourceTemplatesResult,
                       ListToolsResult, ReadResourceResult, Resource, ServerCapabilities, TextContent,
                       TextResourceContents, Tool)

from qwen_agent.tools.mcp_manager import MCPManager

URI = 'fixture://note'
CONFIG = {'mcpServers': {'fixture': {'command': 'fixture-rpc-transport', 'args': []}}}


@pytest.fixture
def connected_tools(monkeypatch):
    """Mock only the external MCP I/O boundary; retain Qwen's public lifecycle."""
    state = {'names': [], 'resources': False, 'fail_next_ping': False, 'servers': {}, 'active_server': 'fixture'}
    sessions = []
    transports = []
    original_process_factory = mcp.client.stdio._create_platform_compatible_process
    real_client_session = mcp.ClientSession

    class RpcSession(real_client_session):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = []
            self.closed = False
            self.server = state['servers'][state['active_server']]
            sessions.append(self)

        async def __aenter__(self):
            # RPC responses below replace the external peer, so no receive task
            # or subprocess is needed for this transport.
            return self

        async def __aexit__(self, *args):
            self.closed = True

        async def initialize(self):
            return InitializeResult(protocolVersion='2025-03-26',
                                    capabilities=ServerCapabilities(),
                                    serverInfo={
                                        'name': 'fixture',
                                        'version': '1'
                                    })

        async def list_tools(self):
            tools = []
            for name in self.server['names']:
                properties = {'uri': {'type': 'string'}} if name == 'read_resource' else {}
                required = ['uri'] if name == 'read_resource' else []
                tools.append(
                    Tool(name=name,
                         description=f'Native action {name}',
                         inputSchema={
                             'type': 'object',
                             'properties': properties,
                             'required': required
                         }))
            return ListToolsResult(tools=tools)

        async def list_resources(self):
            self.calls.append(('list_resources',))
            resources = [Resource(name='note', uri=URI, mimeType='text/plain')] if self.server['resources'] else []
            return ListResourcesResult(resources=resources)

        async def list_resource_templates(self):
            return ListResourceTemplatesResult(resourceTemplates=[])

        async def send_ping(self):
            if state['fail_next_ping']:
                state['fail_next_ping'] = False
                raise RuntimeError('fixture connection expired')
            self.calls.append(('ping',))
            return EmptyResult()

        async def call_tool(self, name, arguments):
            self.calls.append(('call_tool', name, arguments))
            return CallToolResult(content=[TextContent(type='text', text=f'native:{name}')], isError=False)

        async def read_resource(self, uri):
            self.calls.append(('read_resource', uri))
            return ReadResourceResult(
                contents=[TextResourceContents(uri=uri, text='resource:note', mimeType='text/plain')])

    @asynccontextmanager
    async def stdio_transport(params):
        assert params.command == 'fixture-rpc-transport'
        state['active_server'] = params.args[0] if params.args else 'fixture'
        record = {'closed': False}
        transports.append(record)
        read_send, read_receive = anyio.create_memory_object_stream(1)
        write_send, write_receive = anyio.create_memory_object_stream(1)
        try:
            yield read_receive, write_send
        finally:
            for stream in (read_send, read_receive, write_send, write_receive):
                await stream.aclose()
            record['closed'] = True

    monkeypatch.setattr(mcp, 'ClientSession', RpcSession)
    monkeypatch.setattr(mcp.client.stdio, 'stdio_client', stdio_transport)
    assert MCPManager._instance is None
    manager = MCPManager()
    initial_clients = []

    def connect(names, resources, servers=None):
        state.update(names=list(names), resources=resources)
        if servers is None:
            state['servers'] = {'fixture': {'names': list(names), 'resources': resources}}
            config = CONFIG
        else:
            state['servers'] = servers
            config = {'mcpServers': {name: {'command': 'fixture-rpc-transport', 'args': [name]} for name in servers}}
        tools = manager.initConfig(config)
        initial_clients.extend(manager.clients.values())
        return tools, sessions[-1], state

    try:
        yield connect, manager, sessions
    finally:
        # Reconnect can replace a client in manager.clients. Close the original
        # test-owned client too, before shutting down the actual manager loop.
        clients = set(initial_clients) | set(manager.clients.values())

        async def close_clients():
            for client in clients:
                await client.cleanup()

        asyncio.run_coroutine_threadsafe(close_clients(), manager.loop).result(timeout=5)
        manager.shutdown()
        assert not manager.loop_thread.is_alive()
        manager.loop.close()
        MCPManager._instance = None
        mcp.client.stdio._create_platform_compatible_process = original_process_factory
        assert all(session.closed for session in sessions)
        assert all(transport['closed'] for transport in transports)


def find_tool(tools, name):
    return next(tool for tool in tools if tool.name == name)


@pytest.mark.parametrize('name', ['read_resource', 'list_resources'])
@pytest.mark.parametrize('has_resources', [False, True])
def test_advertised_native_resource_names_use_call_tool(connected_tools, name, has_resources):
    connect, _, _ = connected_tools
    tools, session, _ = connect(['read_resource', 'list_resources'], has_resources)
    session.calls.clear()
    arguments = {'uri': URI} if name == 'read_resource' else {}

    result = find_tool(tools, f'fixture-{name}').call(json.dumps(arguments))

    assert result == f'native:{name}'
    assert session.calls == [('ping',), ('call_tool', name, arguments)]


def test_generated_resource_tools_do_not_duplicate_native_names(connected_tools):
    connect, _, _ = connected_tools
    names = ['read_resource', 'list_resources', 'read_resource_2', 'list_resources_2']
    tools, _, _ = connect(names, True)

    advertised_names = [tool.function['name'] for tool in tools]

    assert len(advertised_names) == len(set(advertised_names))
    assert {f'fixture-{name}' for name in names}.issubset(advertised_names)


def test_generated_resources_still_use_resource_rpcs_after_a_name_collision(connected_tools):
    connect, _, _ = connected_tools
    tools, session, _ = connect(['read_resource', 'list_resources'], True)
    native_names = {'fixture-read_resource', 'fixture-list_resources'}
    resource_tools = [tool for tool in tools if tool.name not in native_names]
    read_tool = next(tool for tool in resource_tools if tool.description.startswith('Request to access a resource'))
    list_tool = next(tool for tool in resource_tools if tool.description.startswith('Servers expose a list'))

    session.calls.clear()
    assert read_tool.call(json.dumps({'uri': URI})) == 'resource:note'
    assert session.calls == [('ping',), ('read_resource', URI)]
    session.calls.clear()
    assert URI in list_tool.call('{}')
    assert session.calls == [('ping',), ('list_resources',)]


def test_later_server_native_tool_does_not_duplicate_an_earlier_resource_name(connected_tools):
    connect, _, sessions = connected_tools
    tools, _, _ = connect([],
                          False,
                          servers={
                              'a-b': {
                                  'names': [],
                                  'resources': True
                              },
                              'a': {
                                  'names': ['b-list_resources'],
                                  'resources': False
                              },
                          })
    names = [tool.function['name'] for tool in tools]

    assert len(names) == len(set(names))
    assert find_tool(tools, 'a-b-list_resources').call('{}') == 'native:b-list_resources'
    list_tool = next(tool for tool in tools if tool.description.startswith('Servers expose a list'))
    sessions[0].calls.clear()
    assert URI in list_tool.call('{}')
    assert sessions[0].calls == [('ping',), ('list_resources',)]


@pytest.mark.parametrize('name', ['read_resource', 'list_resources'])
def test_nonconflicting_resource_tools_keep_their_existing_names_and_behavior(connected_tools, name):
    connect, _, _ = connected_tools
    tools, session, _ = connect(['echo'], True)
    session.calls.clear()
    arguments = {'uri': URI} if name == 'read_resource' else {}

    result = find_tool(tools, f'fixture-{name}').call(json.dumps(arguments))

    if name == 'read_resource':
        assert result == 'resource:note'
        assert session.calls == [('ping',), ('read_resource', URI)]
    else:
        assert URI in result
        assert session.calls == [('ping',), ('list_resources',)]


def test_nonconflicting_native_tool_keeps_its_existing_name_and_behavior(connected_tools):
    connect, _, _ = connected_tools
    tools, session, _ = connect(['echo'], True)
    session.calls.clear()

    assert find_tool(tools, 'fixture-echo').call('{}') == 'native:echo'
    assert session.calls == [('ping',), ('call_tool', 'echo', {})]


def test_native_resource_name_keeps_its_namespace_after_reconnect(connected_tools):
    connect, _, sessions = connected_tools
    tools, _, state = connect(['read_resource', 'list_resources'], True)
    state['fail_next_ping'] = True

    assert find_tool(tools, 'fixture-read_resource').call(json.dumps({'uri': URI})) == 'native:read_resource'
    assert len(sessions) == 2
    assert sessions[-1].calls[-1] == ('call_tool', 'read_resource', {'uri': URI})
