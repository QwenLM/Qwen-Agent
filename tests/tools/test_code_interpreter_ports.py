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

import socket

import pytest

from qwen_agent.tools.code_interpreter import CodeInterpreter


class _FakeSocket:

    def __init__(self, port, fail_on_bind, created):
        self.port = port
        self.fail_on_bind = fail_on_bind
        self.created = created
        self.closed = False
        self.created.append(self)

    def bind(self, address):
        if self.fail_on_bind:
            raise OSError('simulated bind failure')

    def getsockname(self):
        return ('0.0.0.0', self.port)

    def close(self):
        self.closed = True


def test_get_free_ports_closes_bound_sockets(monkeypatch):
    created = []
    ports = iter([41001, 41002])

    def fake_socket(*args, **kwargs):
        return _FakeSocket(next(ports), fail_on_bind=False, created=created)

    monkeypatch.setattr(socket, 'socket', fake_socket)

    interpreter = CodeInterpreter.__new__(CodeInterpreter)
    interpreter.instance_id = 'test'
    assert interpreter._get_free_ports(2) == [41001, 41002]
    assert len(created) == 2
    assert all(s.closed for s in created)


def test_get_free_ports_closes_every_socket_when_bind_fails(monkeypatch):
    created = []
    ports = iter([41001, 41002])

    def fake_socket(*args, **kwargs):
        return _FakeSocket(next(ports), fail_on_bind=len(created) == 1, created=created)

    monkeypatch.setattr(socket, 'socket', fake_socket)

    interpreter = CodeInterpreter.__new__(CodeInterpreter)
    interpreter.instance_id = 'test'
    with pytest.raises(OSError, match='simulated bind failure'):
        interpreter._get_free_ports(2)

    assert len(created) == 2
    assert all(s.closed for s in created)
