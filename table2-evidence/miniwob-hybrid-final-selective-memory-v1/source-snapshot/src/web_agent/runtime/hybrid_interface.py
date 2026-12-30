"""Version 2 semantic generation boundary; provenance remains in audit receipts.

No model, retrieval, action selection or execution validation is changed here.
Current control IDs are already observation-local (oN:cM) and stay unchanged.
"""
from copy import deepcopy
import re

from web_agent.runtime.policy import ActionParseError
from web_agent.runtime.qwen2vl_pc01 import _strict_json_object
from web_agent.runtime.named_target_policy import resolve_named_target

VERSION = 'hybrid-normal-action-v2'
ADVICE_FIELDS = ('action_probabilities', 'argmax', 'bbox',
                 'grounding_confidence', 'confidence_before', 'advisory_only')
ACTION_FIELDS = ('action_type', 'parameters', 'bbox', 'execution_status',
                 'state_changed', 'environment_error')


def feedback_context(feedback, *, episode_id):
    if feedback is None:
        return None
    # Only diagnostics are normalized. Never rewrite agent-issued text/values.
    result = {k: deepcopy(feedback[k]) for k in ('stage', 'code', 'detail') if k in feedback}
    if episode_id and isinstance(result.get('detail'), str):
        result['detail'] = result['detail'].replace(episode_id, '<episode>')
    return result


def semantic_context(context, *, episode_id, recovery=False):
    """Allowlist semantic fields after the caller validates raw causal bindings."""
    if recovery:
        fields = ('selected_recovery_strategy', 'observed_failure_diagnosis',
                  'current_visible_controls', 'retrieved_training_examples', 'memory_usage')
    else:
        fields = ('url', 'title', 'current_controls')
    result = {k: deepcopy(context[k]) for k in fields if k in context}
    result['schema'] = 'hybrid-semantic-recovery-v2' if recovery else 'hybrid-semantic-action-v2'
    result['completed_actions'] = [
        {k: deepcopy(a[k]) for k in ACTION_FIELDS if k in a}
        for a in context.get('completed_actions', ())]
    for key in ('last_action', 'failed_action') if recovery else ():
        if key in context:
            result[key] = {k: deepcopy(context[key][k]) for k in ACTION_FIELDS if k in context[key]}
    feedback_key = 'previous_attempt' if recovery else 'last_rejection'
    result[feedback_key] = feedback_context(context.get(feedback_key), episode_id=episode_id)
    if not recovery and 'trained_advice' in context:
        result['trained_advice'] = {k: deepcopy(context['trained_advice'][k]) for k in ADVICE_FIELDS}
    return result


def parse_action(raw, observation):
    """Accept one bare/fenced four-field object; never infer an action or value."""
    match = re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```', raw.strip(), re.DOTALL)
    body = match.group(1) if match else raw
    value = _strict_json_object(body, context=VERSION)
    if set(value) != {'action_type', 'target', 'bbox', 'value'}:
        raise ActionParseError('hybrid output requires exactly four action fields')
    if not isinstance(value['action_type'], str) or value['action_type'] not in {
            'CLICK', 'TYPE', 'SELECT', 'SCROLL', 'NAVIGATE', 'PRESS_KEY'}:
        exc = ActionParseError('action_type must name exactly one registered action')
        exc.failure_stage = 'parsing'
        exc.diagnostic_code = 'INVALID_ACTION_TYPE'
        raise exc
    try:
        parsed, resolution = resolve_named_target(body, observation, allow_role_target=True)
    except ActionParseError as exc:
        exc.failure_stage = getattr(exc, 'failure_stage', 'target_resolution')
        raise
    # The CLICK label is an issued value too; preserve it in the decision receipt.
    parsed['value'] = value['value']
    resolution['output_envelope'] = 'single_json_fence' if match else 'bare_json'
    return parsed, resolution
