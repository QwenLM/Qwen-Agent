"""Opt-in, single-writer checkpointed execution for FnCallAgent."""
import copy
import json
import sqlite3
from typing import Protocol

from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm.schema import FUNCTION, Message
from qwen_agent.settings import MAX_LLM_CALL_PER_RUN


class CheckpointStore(Protocol):
    def load(self, run_id: str):
        ...

    def save(self, run_id: str, state: dict):
        ...


class MemoryCheckpointStore:
    def __init__(self):
        self.states = {}

    def load(self, run_id):
        return copy.deepcopy(self.states.get(run_id))

    def save(self, run_id, state):
        self.states[run_id] = copy.deepcopy(state)


class SQLiteCheckpointStore:
    """Local persistent snapshots. Use one active writer per run ID."""

    def __init__(self, path):
        self.path = str(path)
        self._db = sqlite3.connect(self.path)
        with self._db:
            self._db.execute('CREATE TABLE IF NOT EXISTS checkpoints (run_id TEXT PRIMARY KEY, state TEXT NOT NULL)')

    def load(self, run_id):
        row = self._db.execute('SELECT state FROM checkpoints WHERE run_id = ?', (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, run_id, state):
        payload = json.dumps(state, ensure_ascii=False)
        with self._db:
            self._db.execute('INSERT INTO checkpoints VALUES (?, ?) '
                             'ON CONFLICT(run_id) DO UPDATE SET state=excluded.state', (run_id, payload))

    def close(self):
        self._db.close()


class UncertainToolOutcome(RuntimeError):
    """A tool was started but its outcome was not durably recorded."""


class CheckpointedFnCallAgent(FnCallAgent):
    """Resume with the same run ID, input, agent configuration and tool registry.

    The caller must serialize access to each run ID. Checkpoints may contain
    sensitive inputs and tool results; use a trusted store with appropriate access.
    Uncertain tool outcomes are never retried automatically.
    """

    def __init__(self, *args, checkpoint_store: CheckpointStore, **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint_store = checkpoint_store

    def reconcile_tool(self, run_id, result):
        """Record a verified outcome supplied by the caller, without rerunning the tool."""
        state = self.checkpoint_store.load(run_id)
        if not state or state.get('version') != 1 or state['phase'] != 'pending':
            raise ValueError('No pending tool to reconcile')
        self._record_result(state, result)
        self.checkpoint_store.save(run_id, state)

    @staticmethod
    def _record_result(state, result):
        call = Message(**state['calls'][state['next_tool']])
        message = Message(role=FUNCTION, name=call.function_call.name, content=result,
                          extra={'function_id': (call.extra or {}).get('function_id', '1')})
        state['response'].append(message.model_dump(mode='json'))
        state['next_tool'] += 1
        state['phase'] = 'tools'

    def _run(self, messages, lang='en', *, run_id=None, **kwargs):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError('A nonempty run_id is required')
        original = [m.model_dump(mode='json') for m in messages]
        state = self.checkpoint_store.load(run_id)
        if state is None:
            state = dict(version=1, input=original, response=[], calls=[], next_tool=0,
                         remaining=MAX_LLM_CALL_PER_RUN, phase='model')
            self.checkpoint_store.save(run_id, state)
        elif state.get('version') != 1 or state['input'] != original:
            raise ValueError('Checkpoint version or input does not match')
        if state['phase'] == 'pending':
            raise UncertainToolOutcome('Reconcile the pending tool outcome before resuming')

        def snapshot():
            return [Message(**m) for m in state['response']]

        while True:
            phase = state['phase']
            if phase in ('complete', 'budget_exhausted'):
                yield snapshot()
                return
            if phase == 'tools':
                if state['next_tool'] == len(state['calls']):
                    state['phase'] = 'model'
                    self.checkpoint_store.save(run_id, state)
                    continue
                call = Message(**state['calls'][state['next_tool']])
                state['phase'] = 'pending'
                self.checkpoint_store.save(run_id, state)
                result = self._call_tool(call.function_call.name, call.function_call.arguments,
                                         messages=[Message(**m) for m in original] + snapshot(), **kwargs)
                self._record_result(state, result)
                self.checkpoint_store.save(run_id, state)
                yield snapshot()
                continue
            if state['remaining'] <= 0:
                state['phase'] = 'budget_exhausted'
                self.checkpoint_store.save(run_id, state)
                continue
            # Count attempted calls, including interruptions before a response is committed.
            state['remaining'] -= 1
            self.checkpoint_store.save(run_id, state)
            config = {'lang': lang}
            if kwargs.get('seed') is not None:
                config['seed'] = kwargs['seed']
            output = []
            for batch in self._call_llm(messages=[Message(**m) for m in original] + snapshot(),
                                        functions=[f.function for f in self.function_map.values()],
                                        extra_generate_cfg=config):
                if batch:
                    output = copy.deepcopy(batch)
                    yield snapshot() + copy.deepcopy(batch)
            state['response'].extend(m.model_dump(mode='json') for m in output)
            state['calls'] = [m.model_dump(mode='json') for m in output if m.function_call]
            state['next_tool'] = 0
            state['phase'] = 'tools' if state['calls'] else 'complete'
            self.checkpoint_store.save(run_id, state)
