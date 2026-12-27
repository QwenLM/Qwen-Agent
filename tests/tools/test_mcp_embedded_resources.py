import asyncio
from unittest.mock import AsyncMock

import pytest

from qwen_agent.tools.mcp_manager import MCPClient

types = pytest.importorskip('mcp.types')


@pytest.mark.parametrize(
    'content, expected',
    [
        ([{'type': 'resource', 'resource': {'uri': 'file:///note.txt', 'text': 'note'}}], 'note'),
        ([
            {'type': 'text', 'text': 'before'},
            {'type': 'resource', 'resource': {'uri': 'file:///note.txt', 'text': 'note'}},
            {'type': 'resource', 'resource': {'uri': 'file:///data.bin', 'blob': 'AQI='}},
            {'type': 'text', 'text': 'after'},
        ], 'before\n\nnote\n\nafter'),
        ([{'type': 'resource', 'resource': {'uri': 'file:///data.bin', 'blob': 'AQI='}}], 'execute error'),
    ],
)
def test_tool_result_embedded_resources(content, expected):
    client = MCPClient()
    client.session = AsyncMock()
    client.session.call_tool.return_value = types.CallToolResult(content=content)

    assert asyncio.run(client.execute_function('lookup', {})) == expected
    client.session.read_resource.assert_not_called()
