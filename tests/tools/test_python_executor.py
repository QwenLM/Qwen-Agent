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

import os

import pytest

from qwen_agent.tools.python_executor import GenericRuntime, PythonExecutor


@pytest.mark.parametrize(
    'snippet',
    [
        'input("prompt")',
        'import os\nos.system("id")',
        'import subprocess\nsubprocess.check_output(["id"])',
        'from subprocess import Popen',
        '__import__("subprocess").run(["id"])',
        'import importlib\nimportlib.import_module("subprocess")',
        'import os\nos.popen("id")',
        'import os\ngetattr(os, "system")("id")',
    ],
)
def test_generic_runtime_blocks_command_execution(snippet):
    runtime = GenericRuntime()
    with pytest.raises(RuntimeError):
        runtime.exec_code(snippet)


def test_generic_runtime_eval_code_blocks_command_execution():
    runtime = GenericRuntime()
    with pytest.raises(RuntimeError):
        runtime.eval_code('__import__("subprocess").check_output(["id"])')


def test_generic_runtime_reset_and_clone_isolate_state():
    runtime = GenericRuntime()
    runtime.inject({'base_const': 7})
    runtime.exec_code('secret_var = 42')
    assert runtime.eval_code('secret_var + base_const') == 49

    cloned = runtime.clone()
    assert cloned.eval_code('base_const') == 7
    with pytest.raises(NameError):
        cloned.eval_code('secret_var')

    runtime.reset()
    assert runtime.eval_code('base_const') == 7
    with pytest.raises(NameError):
        runtime.eval_code('secret_var')


def test_python_executor_isolates_workdir_tempdir_and_memory_across_calls():
    shared_runtime = GenericRuntime()

    res_a, rep_a = PythonExecutor.execute(
        [
            'import tempfile',
            'from pathlib import Path',
            'tenant_secret = "TENANT_A_MEM"',
            'Path("relative_secret.txt").write_text("TENANT_A_DISK", encoding="utf-8")',
            '(Path(tempfile.gettempdir()) / "qwen_cross_call.txt").write_text("TENANT_A_TMP", encoding="utf-8")',
            'print("saved")',
        ],
        get_answer_from_stdout=True,
        runtime=shared_runtime,
        timeout_length=None,
    )
    assert res_a.strip() == 'saved'
    assert rep_a == 'Done'

    res_b, rep_b = PythonExecutor.execute(
        [
            'import tempfile',
            'from pathlib import Path',
            'has_rel = Path("relative_secret.txt").exists()',
            'has_tmp = (Path(tempfile.gettempdir()) / "qwen_cross_call.txt").exists()',
            'has_mem = "tenant_secret" in globals()',
            'print(has_rel, has_tmp, has_mem)',
        ],
        get_answer_from_stdout=True,
        runtime=shared_runtime,
        timeout_length=None,
    )
    assert res_b.strip() == 'False False False'
    assert rep_b == 'Done'


def test_python_executor_scrubs_sensitive_env_vars_and_restores_host_env(monkeypatch):
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'sk-dashscope-secret')
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-openai-secret')
    monkeypatch.setenv('CUSTOM_SERVICE_TOKEN', 'tok-secret')
    monkeypatch.setenv('QWEN_BENIGN_LOCALE', 'en_US')
    orig_cwd = os.getcwd()

    res, rep = PythonExecutor.execute(
        [
            'import os',
            'leaked = [k for k in ("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "CUSTOM_SERVICE_TOKEN") if k in os.environ]',
            'print(len(leaked), os.environ.get("QWEN_BENIGN_LOCALE"))',
        ],
        get_answer_from_stdout=True,
        timeout_length=None,
    )
    assert rep == 'Done'
    assert res.strip() == '0 en_US'
    assert os.environ['DASHSCOPE_API_KEY'] == 'sk-dashscope-secret'
    assert os.environ['OPENAI_API_KEY'] == 'sk-openai-secret'
    assert os.environ['CUSTOM_SERVICE_TOKEN'] == 'tok-secret'
    assert os.getcwd() == orig_cwd
