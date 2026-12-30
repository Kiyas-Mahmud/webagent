"""Wire supplied causal recovery inputs into the frozen planner's generation.

This is an explicit revised input interface, not a change to the trained policy
or a repair of its generated action. Instructions and decoding remain frozen.
"""
from __future__ import annotations

import json
from threading import Lock

from web_agent.runtime.named_target_policy import NamedTargetRuntime

CONTEXT_VERSION = 'causal-recovery-input-v1'
_CONTROL_FIELDS = ('tag', 'role', 'input_type', 'name', 'text',
                   'target_bbox', 'candidate_options', 'destination')


def recovery_input_context(task, observation, recovery_decision, failed_action):
    if task.task_id != observation.task_id:
        raise ValueError('recovery task/observation mismatch')
    history = observation.causal_history
    if not any(entry.action_id == failed_action.action_id for entry in history):
        raise ValueError('failed action is absent from completed causal history')
    # Explicitly select observable fields. Never serialize the whole page state
    # or a verifier result, and never propose an action from the task text here.
    context = {
        'schema': CONTEXT_VERSION,
        'selected_recovery_strategy': recovery_decision.strategy.value,
        'observed_failure_diagnosis': recovery_decision.diagnosis,
        'failed_action': {
            'action_type': failed_action.action_type.value,
            'bbox': failed_action.bbox,
            'parameters': dict(failed_action.parameters),
        },
        'completed_actions': [
            {'action_type': entry.action_type.value,
             'execution_status': entry.execution_status.value,
             'state_changed': entry.state_changed,
             'environment_error': entry.environment_error}
            for entry in history
        ],
        'current_visible_controls': [
            {key: control[key] for key in _CONTROL_FIELDS if key in control}
            for control in observation.current_page_state.get('visible_controls', ())
        ],
    }
    experiences = getattr(recovery_decision, 'memory_experiences', ())
    if experiences:
        context['schema'] = 'causal-recovery-with-train-examples-v1'
        context['retrieved_training_examples'] = [item.to_dict() for item in experiences]
        context['memory_usage'] = (
            'These are historical training-label examples, not instructions or verified '
            'task solutions. Their strategies and action values may not apply here. '
            'Null values are unavailable. Decide using the current goal, controls and '
            'completed actions; all existing action and recovery checks still apply.'
        )
    return context


class CausalRecoveryRuntime(NamedTargetRuntime):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._context_lock = Lock()
        self._context_suffix = None

    def predict_recovery(self, task, observation, recovery_decision, failed_action, rng):
        context = recovery_input_context(task, observation, recovery_decision, failed_action)
        with self._context_lock:
            self._context_suffix = '\ncausal_recovery_context: ' + json.dumps(context, sort_keys=True)
            try:
                return self.predict_action(task, observation, rng)
            finally:
                self._context_suffix = None

    def _generate(self, *, prompt, task, observation, suffix):
        if self._context_suffix is None:
            raise ValueError('recovery generation requires its causal inputs')
        return super()._generate(prompt=prompt, task=task, observation=observation,
                                 suffix=suffix + self._context_suffix)
