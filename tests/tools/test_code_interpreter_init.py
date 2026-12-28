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

from unittest.mock import Mock

import pytest

from qwen_agent.tools import code_interpreter as ci


@pytest.fixture
def interpreter(monkeypatch):
    monkeypatch.setattr(ci, '_check_docker_availability', lambda: None)
    monkeypatch.setattr(ci, '_check_host_deps', lambda: None)
    monkeypatch.setattr(ci, '_KERNEL_CLIENTS', {})
    monkeypatch.setattr(ci, '_DOCKER_CONTAINERS', {})
    monkeypatch.setattr(ci.subprocess, 'run', Mock())
    tool = ci.CodeInterpreter()
    yield tool
    ci._KERNEL_CLIENTS.clear()
    ci._DOCKER_CONTAINERS.clear()


def test_failed_init_releases_kernel_and_allows_retry(interpreter):
    failed, ready = Mock(), Mock()
    failed.wait_for_ready.side_effect = RuntimeError('init failed')
    ready.get_iopub_msg.return_value = {'msg_type': 'status', 'content': {'execution_state': 'idle'}}
    interpreter._start_kernel = Mock(side_effect=[(failed, 'first'), (ready, 'second')])

    with pytest.raises(RuntimeError, match='init failed'):
        interpreter.call('{"code": "pass"}', timeout=None)

    failed.shutdown.assert_called_once_with()
    failed.stop_channels.assert_called_once_with()
    assert ci.subprocess.run.call_args[0][0] == ['docker', 'rm', '-f', 'first']
    assert not ci._KERNEL_CLIENTS
    assert not ci._DOCKER_CONTAINERS

    for _ in range(2):
        assert interpreter.call('{"code": "pass"}', timeout=None) == 'Finished execution.'
    ready.wait_for_ready.side_effect = RuntimeError('user call failed')
    with pytest.raises(RuntimeError, match='user call failed'):
        interpreter.call('{"code": "pass"}', timeout=None)

    assert interpreter._start_kernel.call_count == 2
    assert ready.execute.call_count == 3  # One initialization and two user calls.
    assert list(ci._KERNEL_CLIENTS.values()) == [ready]
    assert list(ci._DOCKER_CONTAINERS.values()) == ['second']
    ready.shutdown.assert_not_called()
    ci.subprocess.run.assert_called_once()


def test_cleanup_errors_do_not_hide_init_error(interpreter, monkeypatch, tmp_path):
    client = Mock()
    client.shutdown.side_effect = RuntimeError('shutdown failed')
    ci.subprocess.run.side_effect = OSError('docker unavailable')
    interpreter._start_kernel = Mock(return_value=(client, 'failed'))
    monkeypatch.setattr(ci, 'INIT_CODE_FILE', str(tmp_path / 'missing.py'))

    with pytest.raises(FileNotFoundError):
        interpreter.call('{"code": "pass"}')

    client.stop_channels.assert_called_once_with()
    ci.subprocess.run.assert_called_once()
    assert not ci._KERNEL_CLIENTS
    assert not ci._DOCKER_CONTAINERS
