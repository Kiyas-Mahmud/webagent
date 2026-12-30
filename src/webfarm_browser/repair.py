"""Product-only repair of the actor output slips seen in the research runs.

Every invalid actor answer in web-v2/web-v3 (80 of them, 2026-11-22 analysis) was one of three
slips, and Browser Use rejected each one; the model then usually repeated the slip until the episode
stopped on ``native_max_failures`` (EPA recycling, Black hole, the first live run):

1. **Unclosed code fence** (52): the answer starts with ```` ```json ```` and never closes it, so the
   fence is not removed and the JSON parser sees a backtick.
2. **Class-named action** (26): ``{"DoneAction": {...}}`` where the schema wants ``{"done": {...}}``.
   The schema itself names the right key for every parameter class, so the rename is taken from the
   schema, never guessed.
3. **Extra actions** (2): two actions where Browser Use runs only the first
   (``max_actions_per_step=1``); the second one, unused anyway, failed validation (``"send_keys":
   "Enter"``). Only the first action is kept, which is what Browser Use would have run.

Anything else is left untouched and still fails validation as before. Not part of the evaluated
system: research runs used no repair. Every repair is recorded next to the original answer in the
run's ``actor-*-raw.json`` (``raw_response_original``, ``repairs``).
"""
import json
import re

from web_agent.eval.task2.native_model import unwrap_native_fence

_OPEN_FENCE = re.compile(r'\A```[ \t]*(?:json)?[ \t]*\r?\n', re.IGNORECASE)


def action_aliases(schema):
    """{"DoneAction": "done", "DoneActionModel": "done", ...} from Browser Use's AgentOutput schema."""
    aliases = {}
    for name, definition in (schema or {}).get('$defs', {}).items():
        properties = definition.get('properties') or {}
        if len(properties) != 1 or not name.endswith('ActionModel'):
            continue
        (key, value), = properties.items()
        aliases[name] = key
        ref = value.get('$ref') if isinstance(value, dict) else None
        if ref:
            aliases[ref.rsplit('/', 1)[-1]] = key
    return aliases


def _body(raw):
    """(json text, repairs) with a complete or unclosed outer code fence removed."""
    text = unwrap_native_fence(raw)
    if text != raw.strip():
        return text, []
    opened = _OPEN_FENCE.match(text)
    if opened and '```' not in text[opened.end():]:
        return text[opened.end():].strip(), [{'kind': 'unclosed_fence'}]
    return text, []


def repair_actor_output(raw, schema):
    """(text, repairs): ``raw`` with the three known slips fixed; ``(raw, [])`` when none applies."""
    if not schema:
        return raw, []
    text, repairs = _body(raw)
    try:
        value = json.loads(text)
    except ValueError:
        return raw, []
    actions = value.get('action') if isinstance(value, dict) else None
    if not isinstance(actions, list):
        return (text, repairs) if repairs else (raw, [])
    if len(actions) > 1:
        repairs.append({'kind': 'extra_actions', 'dropped': len(actions) - 1})
        del actions[1:]
    aliases = action_aliases(schema)
    for i, action in enumerate(actions):
        if isinstance(action, dict) and len(action) == 1:
            (name, params), = action.items()
            if name in aliases and name != aliases[name]:
                actions[i] = {aliases[name]: params}
                repairs.append({'kind': 'action_alias', 'index': i, 'from': name, 'to': aliases[name]})
    if not repairs:
        return raw, []
    return json.dumps(value), repairs


def repair_action_aliases(raw, schema):
    """Backwards-compatible name (first live runs): all known repairs."""
    return repair_actor_output(raw, schema)
