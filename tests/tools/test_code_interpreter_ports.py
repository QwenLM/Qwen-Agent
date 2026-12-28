import socket

import pytest

from qwen_agent.tools.code_interpreter import CodeInterpreter


def test_get_free_ports_closes_sockets_when_bind_fails(monkeypatch):
    created = []

    class FakeSocket:
        def __init__(self):
            self.closed = False
            self.bound = False
            created.append(self)

        def bind(self, address):
            if len(created) == 2:
                raise OSError("bind failed")
            self.bound = True

        def getsockname(self):
            return ("", 12345)

        def close(self):
            self.closed = True

    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: FakeSocket())
    interpreter = object.__new__(CodeInterpreter)
    interpreter.instance_id = "test"
    with pytest.raises(OSError, match="bind failed"):
        interpreter._get_free_ports(3)
    assert created
    assert all(s.closed for s in created)
