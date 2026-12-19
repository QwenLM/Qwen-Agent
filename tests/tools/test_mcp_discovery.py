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
from unittest.mock import AsyncMock, patch

import pytest

from qwen_agent.tools.mcp_manager import MCPClient

mcp = pytest.importorskip('mcp')


@pytest.mark.parametrize('tools, resources', [(False, True), (True, False), (True, True), (False, False)])
def test_discovery_uses_negotiated_capabilities(tools, resources):
    session = AsyncMock(spec=mcp.ClientSession)
    session.initialize.return_value.capabilities = mcp.types.ServerCapabilities(
        tools=mcp.types.ToolsCapability() if tools else None,
        resources=mcp.types.ResourcesCapability() if resources else None,
    )
    tool = mcp.types.Tool(name='lookup', inputSchema={'type': 'object', 'properties': {}})
    session.list_tools.return_value.tools = [tool]
    session.list_resources.return_value.resources = [mcp.types.Resource(name='info', uri='demo://example/info')]

    async def connect():
        client = MCPClient()
        try:
            await client.connection_server('demo', {'command': 'demo', 'args': []})
            assert client.tools == ([tool] if tools else [])
            assert client.resources is resources
        finally:
            await client.cleanup()

    with patch('mcp.client.stdio.stdio_client') as transport, patch('mcp.ClientSession') as client_session:
        transport.return_value.__aenter__.return_value = (None, None)
        client_session.return_value.__aenter__.return_value = session
        asyncio.run(connect())

    assert session.list_tools.await_count == int(tools)
    assert session.list_resources.await_count == int(resources)
