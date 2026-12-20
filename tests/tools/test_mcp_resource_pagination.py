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
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from qwen_agent.tools.mcp_manager import MCPClient

mcp = pytest.importorskip('mcp')


def _page(*names, cursor=None):
    resources = [mcp.types.Resource(name=name, uri=f'memo://notes/{name}') for name in names]
    return mcp.types.ListResourcesResult(resources=resources, nextCursor=cursor)


def _session(*pages):
    session = mcp.ClientSession(MagicMock(), MagicMock())
    session.send_ping = AsyncMock()
    session.send_request = AsyncMock(side_effect=pages)
    return session


def _cursors(session):
    requests = [
        call.args[0].model_dump(by_alias=True, exclude_none=True) for call in session.send_request.await_args_list
    ]
    return [request.get('params', {}).get('cursor') for request in requests]


def test_list_resources_follows_cursors_across_empty_pages():
    client = MCPClient()
    first = _page('alpha', cursor='opaque +/=')
    last = _page('beta', 'gamma')
    client.session = _session(first, _page(cursor='next'), last)

    result = asyncio.run(client.execute_function('list_resources', {}))

    assert result == '\n\n'.join(str(resource) for resource in first.resources + last.resources)
    assert _cursors(client.session) == [None, 'opaque +/=', 'next']


def test_resource_discovery_stops_at_first_nonempty_page():
    if not hasattr(pytest.importorskip('mcp.client.streamable_http'), 'streamablehttp_client'):
        pytest.skip('connection_server requires the MCP 1.x transport API')
    client = MCPClient()
    session = _session(_page(cursor='second'), _page('beta', cursor='third'))
    session.initialize = AsyncMock()
    session.list_tools = AsyncMock(return_value=mcp.types.ListToolsResult(tools=[]))

    async def connect():
        try:
            await client.connection_server('notes', {'url': 'http://localhost/sse'})
        finally:
            await client.cleanup()

    with patch('mcp.client.sse.sse_client') as transport, patch('mcp.ClientSession') as create_session:
        transport.return_value.__aenter__.return_value = (None, None)
        create_session.return_value.__aenter__.return_value = session
        asyncio.run(connect())

    assert client.resources
    assert _cursors(session) == [None, 'second']


@pytest.mark.parametrize('second_page, error', [
    (_page(cursor='same'), 'Repeated cursor'),
    (RuntimeError('page unavailable'), 'page unavailable'),
])
def test_list_resources_does_not_return_partial_results(second_page, error):
    client = MCPClient()
    client.session = _session(_page('alpha', cursor='same'), second_page)

    result = asyncio.run(client.execute_function('list_resources', {}))

    assert result.startswith(f'Error: {error}')
    assert _cursors(client.session) == [None, 'same']
