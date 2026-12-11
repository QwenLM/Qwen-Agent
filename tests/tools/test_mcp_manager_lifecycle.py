import asyncio
import sys
import types
import unittest
from contextlib import asynccontextmanager
from unittest.mock import patch

from qwen_agent.tools.mcp_manager import MCPClient, MCPManager


def _make_fake_mcp_modules(transport_events, session_cls):
    mcp_mod = types.ModuleType('mcp')
    mcp_mod.ClientSession = session_cls

    class _StdioServerParameters:

        def __init__(self, command, args, env=None):
            self.command = command
            self.args = args
            self.env = env

    mcp_mod.StdioServerParameters = _StdioServerParameters

    client_pkg = types.ModuleType('mcp.client')
    stdio_mod = types.ModuleType('mcp.client.stdio')
    sse_mod = types.ModuleType('mcp.client.sse')
    http_mod = types.ModuleType('mcp.client.streamable_http')
    types_mod = types.ModuleType('mcp.types')

    class _TextResourceContents:
        pass

    types_mod.TextResourceContents = _TextResourceContents

    @asynccontextmanager
    async def _fake_stdio_client(params):
        transport_events.append('enter_transport')
        try:
            yield ('read_stream', 'write_stream')
        finally:
            transport_events.append('exit_transport')

    async def _noop(*args, **kwargs):
        raise NotImplementedError

    stdio_mod.stdio_client = _fake_stdio_client
    stdio_mod._create_platform_compatible_process = _noop
    sse_mod.sse_client = _noop
    http_mod.streamablehttp_client = _noop

    return {
        'mcp': mcp_mod,
        'mcp.client': client_pkg,
        'mcp.client.stdio': stdio_mod,
        'mcp.client.sse': sse_mod,
        'mcp.client.streamable_http': http_mod,
        'mcp.types': types_mod,
    }


class TestMCPClientLifecycle(unittest.IsolatedAsyncioTestCase):

    async def test_connection_server_closes_exit_stack_on_handshake_error(self):
        events = []

        class FailingListToolsSession:

            def __init__(self, read_stream, write_stream):
                pass

            async def __aenter__(self):
                events.append('enter_session')
                return self

            async def __aexit__(self, exc_type, exc, tb):
                events.append('exit_session')

            async def initialize(self):
                events.append('initialize')

            async def list_tools(self):
                raise RuntimeError('bad list')

        fake_mods = _make_fake_mcp_modules(events, FailingListToolsSession)
        with patch.dict(sys.modules, fake_mods):
            client = MCPClient()
            with self.assertRaisesRegex(RuntimeError, 'bad list'):
                await client.connection_server('bad', {'command': 'python', 'args': ['s.py']})

        self.assertEqual(events, ['enter_transport', 'enter_session', 'initialize', 'exit_session', 'exit_transport'])

    async def test_connection_server_closes_exit_stack_on_cancellation(self):
        events = []

        class CancelledInitializeSession:

            def __init__(self, read_stream, write_stream):
                pass

            async def __aenter__(self):
                events.append('enter_session')
                return self

            async def __aexit__(self, exc_type, exc, tb):
                events.append('exit_session')

            async def initialize(self):
                raise asyncio.CancelledError()

        fake_mods = _make_fake_mcp_modules(events, CancelledInitializeSession)
        with patch.dict(sys.modules, fake_mods):
            client = MCPClient()
            with self.assertRaises(asyncio.CancelledError):
                await client.connection_server('cancelled', {'command': 'python', 'args': ['s.py']})

        self.assertEqual(events, ['enter_transport', 'enter_session', 'exit_session', 'exit_transport'])

    async def test_execute_function_cleans_up_old_client_and_bounds_reconnect(self):
        events = []
        created_clients = []

        class PingFailingSession:

            async def send_ping(self):
                raise RuntimeError('-32601 Method not found')

        class StubManager:

            def __init__(self):
                self.clients = {}
                self.processes = []

        stub_manager = StubManager()
        fake_mods = _make_fake_mcp_modules(events, PingFailingSession)

        with patch.dict(sys.modules, fake_mods), patch.object(MCPManager, '__new__', return_value=stub_manager):
            client1 = MCPClient()
            client1.client_id = 'np_1'
            client1.session = PingFailingSession()
            stub_manager.clients['np_1'] = client1

            cleaned_up = []

            async def _cleanup_1():
                cleaned_up.append('client1')

            async def _reconnect():
                client2 = MCPClient()
                client2.client_id = 'np_1'
                client2.session = PingFailingSession()

                async def _unexpected_second_reconnect():
                    raise AssertionError('reconnect should only be attempted once per execute_function call')

                client2.reconnect = _unexpected_second_reconnect
                created_clients.append(client2)
                return client2

            client1.cleanup = _cleanup_1
            client1.reconnect = _reconnect

            result = await client1.execute_function('echo', {})

        self.assertEqual(len(created_clients), 1)
        self.assertEqual(cleaned_up, ['client1'])
        self.assertIs(stub_manager.clients['np_1'], created_clients[0])
        self.assertIn('Session reconnect (ping) exception', result)
        self.assertIn('-32601 Method not found', result)

    async def test_cleanup_prunes_exited_processes(self):
        class FakeProcess:

            def __init__(self, returncode):
                self.returncode = returncode

        running = FakeProcess(None)
        exited = FakeProcess(0)

        fake_mgr = types.SimpleNamespace(processes=[exited, running])
        fake_mods = _make_fake_mcp_modules([], object)
        with patch.dict(sys.modules, fake_mods), patch.object(MCPManager, '_instance', fake_mgr):
            client = MCPClient()
            await client.cleanup()

        self.assertEqual(fake_mgr.processes, [running])


if __name__ == '__main__':
    unittest.main()
