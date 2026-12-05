"""Native Retail tool adapter; private task/scorer state never enters agent context."""
import hashlib
import json
import os
from pathlib import Path

from .contracts import validate_splits
from .storage import digest


class Retail:
    def __init__(self, checkout, manifest_path, *, full_retail_evaluation=False):
        self.full_retail_evaluation = full_retail_evaluation
        self.checkout = Path(checkout).resolve()
        self.manifest = json.loads(Path(manifest_path).read_text())
        validate_splits(self.manifest['splits'], protocol=self.manifest.get('data_protocol', 'held_out'))
        recorded_hash = self.manifest['manifest_hash']
        if digest({k: v for k, v in self.manifest.items() if k != 'manifest_hash'}) != recorded_hash:
            raise ValueError('manifest integrity mismatch')
        self.directory = self.checkout / 'data/tau2/domains/retail'
        for filename, expected in self.manifest['files'].items():
            if hashlib.sha256((self.directory / filename).read_bytes()).hexdigest() != expected:
                raise ValueError('benchmark file hash mismatch: ' + filename)
        data_root = str(self.checkout / 'data')
        if os.environ.get('TAU2_DATA_DIR', data_root) != data_root:
            raise ValueError('TAU2_DATA_DIR points at different assets')
        os.environ['TAU2_DATA_DIR'] = data_root
        # Importing the official tool adapter must not initiate a remote price-map lookup.
        os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
        from loguru import logger
        logger.disable('tau2')
        from tau2.utils.utils import DATA_DIR
        if Path(DATA_DIR).resolve() != Path(data_root):
            raise ValueError('tau2 already imported with a different data root')
        from tau2.domains.retail.environment import get_tasks
        self._tasks = {task.id: task for task in get_tasks(None)}
        overlay = self.manifest.get('task_overlay')
        if overlay is not None:
            from tau2.data_model.tasks import Task
            payload = Path(overlay['path']).read_bytes()
            if hashlib.sha256(payload).hexdigest() != overlay['sha256']:
                raise ValueError('test task overlay hash mismatch')
            additions = [Task.model_validate(row) for row in json.loads(payload)]
            ids = [task.id for task in additions]
            if (len(ids) != len(set(ids)) or set(ids) != set(overlay['task_ids'])
                    or set(ids) != set(self.manifest['splits']['test'])
                    or set(ids) & set(self._tasks)):
                raise ValueError('overlay must contain exactly new held-out test tasks')
            self._tasks.update({task.id: task for task in additions})
        self._task = None
        self._tool_results = {}

    def reset(self, task_id, seed, split='train_demo'):
        if split == 'test' and not self.full_retail_evaluation:
            raise ValueError('test execution gated until experiment freeze is implemented')
        if split not in self.manifest['splits'] or task_id not in self.manifest['splits'][split]:
            raise ValueError('task not in requested split')
        from tau2.domains.retail.environment import get_environment
        self._task = self._tasks[task_id]
        self.seed, self.split = seed, split
        self.env = get_environment()
        initial = self._task.initial_state
        self.initial_messages = [] if initial is None else (initial.message_history or [])
        self.env.set_state(initial.initialization_data if initial else None,
                           initial.initialization_actions if initial else None, self.initial_messages)
        self._tool_results = {}

    def visible_context(self):
        if self._task is None:
            raise ValueError('reset required')
        return {'task_id': self._task.id, 'instructions': self.env.get_policy(),
                'tools': [tool.openai_schema for tool in self.env.get_tools()]}

    def simulator_instructions(self):
        """Only the user-simulator role may receive this value."""
        if self._task is None:
            raise ValueError('reset required')
        return str(self._task.user_scenario)

    def step(self, call_id, name, arguments):
        if self._task is None or not call_id:
            raise ValueError('reset and unique call ID required')
        identity = digest({'name': name, 'arguments': arguments})
        if call_id in self._tool_results:
            old_identity, result = self._tool_results[call_id]
            if identity != old_identity:
                raise ValueError('tool ID reused for different action')
            return result
        from tau2.data_model.message import ToolCall
        response = self.env.get_response(ToolCall(id=call_id, name=name, arguments=arguments, requestor='assistant'))
        result = {'role': 'tool', 'tool_call_id': call_id, 'content': response.content,
                  'benchmark_tool_error': response.error}
        self._tool_results[call_id] = (identity, result)
        return result

    def evaluate(self, messages, termination_reason, judge, evaluation_id, *, start_time, end_time, duration):
        if self._task is None:
            raise ValueError('reset required')
        from tau2.data_model.simulation import SimulationRun, TerminationReason
        from .native_bridge import evaluate_native, native_messages
        if termination_reason in ('infrastructure_error', 'unexpected_error', 'user_error'):
            raise ValueError('infrastructure or simulator errors must not be scored as model failures')
        simulation = SimulationRun(id=evaluation_id, task_id=self._task.id, seed=self.seed,
                                   start_time=start_time, end_time=end_time, duration=duration,
                                   termination_reason=TerminationReason(termination_reason),
                                   messages=native_messages(messages) if termination_reason in ('user_stop', 'agent_stop') else [])
        return evaluate_native(self._task, simulation, judge, evaluation_id)
