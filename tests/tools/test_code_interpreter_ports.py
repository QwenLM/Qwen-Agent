import socket
import warnings

import pytest

from qwen_agent.tools.code_interpreter import CodeInterpreter


def _make_code_interpreter() -> CodeInterpreter:
    ci = CodeInterpreter.__new__(CodeInterpreter)
    ci.instance_id = 'test-free-ports'
    return ci


def test_get_free_ports_allocates_distinct_ports_and_closes_sockets():
    ci = _make_code_interpreter()
    created = []
    orig_socket = socket.socket

    class TrackingSocket(orig_socket):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    socket.socket = TrackingSocket
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ResourceWarning)
            ports = ci._get_free_ports(4)
    finally:
        socket.socket = orig_socket

    assert len(ports) == 4
    assert len(set(ports)) == 4
    assert all(isinstance(port, int) and port > 0 for port in ports)
    assert len(created) == 4
    assert all(sock.fileno() == -1 for sock in created)
    assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []


def test_get_free_ports_closes_bound_and_failing_sockets_when_bind_raises():
    ci = _make_code_interpreter()
    created = []
    orig_socket = socket.socket

    class FailingBindSocket(orig_socket):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

        def bind(self, address):
            if len(created) == 3:
                raise OSError('simulated bind failure on 3rd socket')
            return super().bind(address)

    retained_errors = []
    socket.socket = FailingBindSocket
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ResourceWarning)
            with pytest.raises(OSError, match='simulated bind failure on 3rd socket') as exc_info:
                ci._get_free_ports(5)
            # Retain exception + traceback to ensure frame locals do not keep open FDs alive
            retained_errors.append(exc_info.value)
            assert len(created) == 3
            assert all(sock.fileno() == -1 for sock in created)
        retained_errors.clear()
    finally:
        socket.socket = orig_socket

    assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []
