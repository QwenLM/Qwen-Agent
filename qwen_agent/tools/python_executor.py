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

import ast
import copy
import datetime
import io
import os
import pickle
import re
import shutil
import signal
import tempfile
import traceback
from concurrent.futures import TimeoutError
from contextlib import contextmanager, redirect_stdout
from functools import partial
from typing import Any, Dict, List, Optional, Union

import json5
import regex
from tqdm import tqdm

from qwen_agent.tools.base import BaseTool
from qwen_agent.utils.utils import extract_code

_BLOCKED_MODULES = frozenset({'subprocess', 'pty', 'commands'})
_BLOCKED_OS_CALLS = frozenset({
    'system',
    'popen',
    'spawnl',
    'spawnle',
    'spawnlp',
    'spawnlpe',
    'spawnv',
    'spawnve',
    'spawnvp',
    'spawnvpe',
    'posix_spawn',
    'posix_spawnp',
    'execl',
    'execle',
    'execlp',
    'execlpe',
    'execv',
    'execve',
    'execvp',
    'execvpe',
    'fork',
    'forkpty',
})
_SENSITIVE_ENV_NAMES = frozenset({
    'DASHSCOPE_API_KEY',
    'OPENAI_API_KEY',
    'ANTHROPIC_API_KEY',
    'GOOGLE_API_KEY',
    'GEMINI_API_KEY',
    'HF_TOKEN',
    'HUGGING_FACE_HUB_TOKEN',
    'MODELSCOPE_API_TOKEN',
})
_SENSITIVE_ENV_RE = re.compile(
    r'(?:^|_)(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|ACCESS_KEY)S?$',
    re.IGNORECASE,
)


def _is_sensitive_env_key(key: str) -> bool:
    return key.upper() in _SENSITIVE_ENV_NAMES or bool(_SENSITIVE_ENV_RE.search(key))


def _check_unsafe_code(code_piece: str) -> None:
    """Best-effort AST and regex guard against interactive prompts and OS command execution.

    Note: This is not a security sandbox boundary; untrusted multi-tenant code
    must be executed inside an isolated OS container or VM.
    """
    if regex.search(r'(\s|^)?input\(', code_piece) or regex.search(r'(\s|^)?os\.system\(', code_piece):
        raise RuntimeError('Blocked unsafe call in GenericRuntime.')

    try:
        tree = ast.parse(code_piece)
    except SyntaxError:
        return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] in _BLOCKED_MODULES:
                    raise RuntimeError(f'Blocked import `{alias.name}` in GenericRuntime.')
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split('.')[0] in _BLOCKED_MODULES:
                raise RuntimeError(f'Blocked import `{node.module}` in GenericRuntime.')
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id == 'input':
                    raise RuntimeError('Blocked `input()` in GenericRuntime.')
                if func.id == '__import__' and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        if arg0.value.split('.')[0] in _BLOCKED_MODULES:
                            raise RuntimeError(f'Blocked `__import__({arg0.value!r})` in GenericRuntime.')
                if func.id == 'getattr' and len(node.args) >= 2:
                    arg1 = node.args[1]
                    if isinstance(arg1, ast.Constant) and arg1.value in _BLOCKED_OS_CALLS:
                        raise RuntimeError(f'Blocked `getattr(..., {arg1.value!r})` in GenericRuntime.')
            elif isinstance(func, ast.Attribute):
                if func.attr in _BLOCKED_OS_CALLS:
                    raise RuntimeError(f'Blocked `.{func.attr}()` call in GenericRuntime.')
                if func.attr == 'import_module' and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        if arg0.value.split('.')[0] in _BLOCKED_MODULES:
                            raise RuntimeError(f'Blocked `import_module({arg0.value!r})` in GenericRuntime.')


@contextmanager
def _isolated_execution_context(isolate_workdir: bool = True, scrub_env: bool = True):
    old_cwd = os.getcwd()
    old_tempdir = tempfile.tempdir
    saved_env = dict(os.environ)
    tmpdir = tempfile.mkdtemp(prefix='qwen_pyexec_') if isolate_workdir else None
    try:
        if scrub_env:
            for key in list(os.environ.keys()):
                if _is_sensitive_env_key(key):
                    os.environ.pop(key, None)
        if tmpdir is not None:
            for env_key in ('TMPDIR', 'TEMP', 'TMP'):
                os.environ[env_key] = tmpdir
            tempfile.tempdir = tmpdir
            os.chdir(tmpdir)
        yield
    finally:
        try:
            os.chdir(old_cwd)
        except OSError:
            pass
        tempfile.tempdir = old_tempdir
        os.environ.clear()
        os.environ.update(saved_env)
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)


class GenericRuntime:
    """In-process Python execution runtime (not an OS/container security sandbox)."""

    GLOBAL_DICT = {}
    LOCAL_DICT = None
    HEADERS = []

    def __init__(self):
        self._injected_vars: Dict[str, Any] = {}
        self.reset()

    def reset(self) -> None:
        self._global_vars = copy.copy(self.GLOBAL_DICT)
        self._global_vars.update(copy.copy(self._injected_vars))
        self._local_vars = copy.copy(self.LOCAL_DICT) if self.LOCAL_DICT else None

        for c in self.HEADERS:
            self.exec_code(c)

    def clone(self) -> 'GenericRuntime':
        cloned = type(self)()
        if self._injected_vars:
            cloned.inject(copy.copy(self._injected_vars))
        return cloned

    def exec_code(self, code_piece: str) -> None:
        _check_unsafe_code(code_piece)
        exec(code_piece, self._global_vars)

    def eval_code(self, expr: str) -> Any:
        _check_unsafe_code(expr)
        return eval(expr, self._global_vars)

    def inject(self, var_dict: Dict[str, Any]) -> None:
        for k, v in var_dict.items():
            self._injected_vars[k] = v
            self._global_vars[k] = v

    @property
    def answer(self):
        return self._global_vars['answer']


class DateRuntime(GenericRuntime):
    try:
        import dateutil.relativedelta as _relativedelta
        GLOBAL_DICT = {
            'datetime': datetime.datetime,
            'timedelta': _relativedelta.relativedelta,
            'relativedelta': _relativedelta.relativedelta,
        }
    except ImportError:
        GLOBAL_DICT = {'datetime': datetime.datetime}


class CustomDict(dict):

    def __iter__(self):
        return list(super().__iter__()).__iter__()


class ColorObjectRuntime(GenericRuntime):
    GLOBAL_DICT = {'dict': CustomDict}


def _check_deps_for_python_executor():
    try:
        import dateutil.relativedelta  # noqa
        import multiprocess  # noqa
        from multiprocess import Pool  # noqa
        from pebble import ProcessPool  # noqa
        from timeout_decorator import timeout  # noqa
    except ImportError as e:
        raise ImportError(
            'The dependencies for Python Executor support are not installed. '
            'Please install the required dependencies by running: pip install "qwen-agent[python_executor]"') from e


def _run_with_timeout(timeout_length: Optional[int], fn, *args):
    if timeout_length and hasattr(signal, 'SIGALRM'):
        from timeout_decorator import timeout
        return timeout(timeout_length)(fn)(*args)
    return fn(*args)


# @register_tool('python_executor')  # Do not register this tool by default because it is dangerous.
class PythonExecutor(BaseTool):
    name = 'python_executor'
    description = 'For executing python code. Not sandboxed. Do not use it for production purposes.'
    parameters = {
        'type': 'object',
        'properties': {
            'code': {
                'description': 'The python code.',
                'type': 'string',
            }
        },
        'required': ['code'],
    }

    def __init__(self, cfg: Optional[Dict] = None):
        _check_deps_for_python_executor()
        super().__init__(cfg)

        runtime: Optional[Any] = self.cfg.get('runtime', None)
        get_answer_symbol: Optional[str] = self.cfg.get('get_answer_symbol', None)
        get_answer_expr: Optional[str] = self.cfg.get('get_answer_expr', None)
        get_answer_from_stdout: bool = self.cfg.get('get_answer_from_stdout', True)
        timeout_length: int = self.cfg.get('timeout_length', 20)

        self.runtime = runtime if runtime else GenericRuntime()
        self.answer_symbol = get_answer_symbol
        self.answer_expr = get_answer_expr
        self.get_answer_from_stdout = get_answer_from_stdout
        self.timeout_length = timeout_length
        self.isolate_workdir: bool = self.cfg.get('isolate_workdir', True)
        self.isolate_runtime: bool = self.cfg.get('isolate_runtime', True)
        self.scrub_env: bool = self.cfg.get('scrub_env', True)

    def call(self, params: Union[str, dict], **kwargs) -> list:
        try:
            params = json5.loads(params)
            code = params['code']
        except Exception:
            code = extract_code(params)

        if not code.strip():
            return ['', '']

        predictions = self.apply(code)
        return predictions

    def apply(self, code: str) -> list:
        return self.batch_apply([code])[0]

    def process_generation_to_code(self, gens: str):
        return [g.split('\n') for g in gens]

    @staticmethod
    def execute(
        code,
        get_answer_from_stdout=None,
        runtime=None,
        answer_symbol=None,
        answer_expr=None,
        timeout_length=20,
        isolate_workdir=True,
        isolate_runtime=True,
        scrub_env=True,
    ):
        try:
            if runtime is None:
                active_runtime = GenericRuntime()
            elif isolate_runtime and hasattr(runtime, 'clone'):
                active_runtime = runtime.clone()
            else:
                active_runtime = runtime

            with _isolated_execution_context(isolate_workdir=isolate_workdir, scrub_env=scrub_env):
                if get_answer_from_stdout:
                    program_io = io.StringIO()
                    with redirect_stdout(program_io):
                        _run_with_timeout(timeout_length, active_runtime.exec_code, '\n'.join(code))
                    program_io.seek(0)
                    result = program_io.read()
                elif answer_symbol:
                    _run_with_timeout(timeout_length, active_runtime.exec_code, '\n'.join(code))
                    result = active_runtime._global_vars[answer_symbol]
                elif answer_expr:
                    _run_with_timeout(timeout_length, active_runtime.exec_code, '\n'.join(code))
                    result = _run_with_timeout(timeout_length, active_runtime.eval_code, answer_expr)
                else:
                    _run_with_timeout(timeout_length, active_runtime.exec_code, '\n'.join(code[:-1]))
                    result = _run_with_timeout(timeout_length, active_runtime.eval_code, code[-1])
            report = 'Done'
            str(result)
            pickle.dumps(result)  # serialization check
        except Exception:
            result = ''
            report = traceback.format_exc().split('\n')[-2]
        return result, report

    @staticmethod
    def truncate(s, max_length=256):
        half = max_length // 2
        if len(s) > max_length:
            s = s[:half] + '...' + s[-half:]
        return s

    def batch_apply(self, batch_code: List[str]) -> list:
        from pebble import ProcessPool
        all_code_snippets = self.process_generation_to_code(batch_code)

        timeout_cnt = 0
        all_exec_results = []
        with ProcessPool(max_workers=min(len(all_code_snippets), os.cpu_count())) as pool:
            executor = partial(
                self.execute,
                get_answer_from_stdout=self.get_answer_from_stdout,
                runtime=self.runtime,
                answer_symbol=self.answer_symbol,
                answer_expr=self.answer_expr,
                timeout_length=self.timeout_length,
                isolate_workdir=self.isolate_workdir,
                isolate_runtime=self.isolate_runtime,
                scrub_env=self.scrub_env,
            )
            future = pool.map(executor, all_code_snippets, timeout=self.timeout_length)
            iterator = future.result()

            if len(all_code_snippets) > 100:
                progress_bar = tqdm(total=len(all_code_snippets), desc='Execute')
            else:
                progress_bar = None

            while True:
                try:
                    result = next(iterator)
                    all_exec_results.append(result)
                except StopIteration:
                    break
                except TimeoutError as error:
                    print(error)
                    all_exec_results.append(('', 'Timeout Error'))
                    timeout_cnt += 1
                except Exception as error:
                    print(error)
                    exit()
                if progress_bar is not None:
                    progress_bar.update(1)

            if progress_bar is not None:
                progress_bar.close()

        batch_results = []
        for code, (res, report) in zip(all_code_snippets, all_exec_results):
            # post processing
            res, report = str(res).strip(), str(report).strip()
            res, report = self.truncate(res), self.truncate(report)
            batch_results.append((res, report))
        return batch_results


def _test():
    batch_code = ["""
        print("Hello world!")
        """]

    executor = PythonExecutor({'get_answer_from_stdout': True})
    predictions = executor.apply(batch_code[0])
    print(predictions)


if __name__ == '__main__':
    _test()
