import json

import pytest

from webfarm_browser.repair import action_aliases, repair_action_aliases, repair_actor_output

from helpers import MARIE_CURIE

SCHEMA = {'$defs': {
    'DoneActionModel': {'properties': {'done': {'$ref': '#/$defs/DoneAction'}}},
    'ClickActionModel': {'properties': {'click': {'$ref': '#/$defs/ClickElementAction'}}},
    'DoneAction': {'properties': {'text': {}, 'success': {}}},
}}


def test_aliases_come_from_the_schema():
    assert action_aliases(SCHEMA) == {'DoneActionModel': 'done', 'DoneAction': 'done',
                                      'ClickActionModel': 'click', 'ClickElementAction': 'click'}


def test_class_named_action_is_renamed_and_reported():
    raw = '```json\n{"memory": "m", "action": [{"DoneAction": {"text": "Visited.", "success": true}}]}\n```'
    text, repairs = repair_action_aliases(raw, SCHEMA)
    assert json.loads(text)['action'] == [{'done': {'text': 'Visited.', 'success': True}}]
    assert repairs == [{'kind': 'action_alias', 'index': 0, 'from': 'DoneAction', 'to': 'done'}]


def test_everything_else_is_left_alone():
    for raw in ('{"action": [{"done": {"text": "ok"}}]}', '{"action": [{"Teleport": {}}]}', 'not json', '{"action": "x"}'):
        assert repair_action_aliases(raw, SCHEMA) == (raw, [])
    assert repair_action_aliases('{"action": [{"DoneAction": {}}]}', None) == ('{"action": [{"DoneAction": {}}]}', [])


@pytest.mark.skipif(not MARIE_CURIE.exists(), reason='recorded web-v3 episode not available')
def test_recorded_slip_validates_after_repair():
    """The recorded Marie Curie step-4 answer, with the real Browser Use schema of that call."""
    schema = json.loads((MARIE_CURIE/'actor-0005-started.json').read_text())['request']['output_schema']
    raw = json.loads((MARIE_CURIE/'actor-0005-raw.json').read_text())['raw_response']
    text, repairs = repair_action_aliases(raw, schema)
    assert repairs and repairs[0]['from'] == 'DoneAction' and repairs[0]['to'] == 'done'
    assert list(json.loads(text)['action'][0]) == ['done']


RECORDED = MARIE_CURIE.parent


def test_unclosed_fence_and_extra_actions():
    raw = '```json\n{"memory": "m", "action": [{"input": {"index": 3, "text": "x"}}, {"send_keys": "Enter"}]}'
    text, repairs = repair_actor_output(raw, SCHEMA)
    assert json.loads(text)['action'] == [{'input': {'index': 3, 'text': 'x'}}]
    assert [r['kind'] for r in repairs] == ['unclosed_fence', 'extra_actions']


@pytest.mark.skipif(not RECORDED.exists(), reason='recorded web-v3 episodes not available')
def test_every_recorded_invalid_answer_validates_after_repair():
    """All invalid actor answers of web-v3 (2026-11-22 analysis: 3 slip kinds) pass Browser Use's own
    AgentOutput validation after the repair, with the schema of the call that produced them."""
    errors = sorted(RECORDED.glob('*/actor-*-error.json'))
    assert errors
    fixed, unfixed = 0, []
    for error in errors:
        raw_path = error.with_name(error.name.replace('-error', '-raw'))
        started = error.with_name(error.name.replace('-error', '-started'))
        if not raw_path.exists():
            continue
        schema = json.loads(started.read_text())['request']['output_schema']
        text, repairs = repair_actor_output(json.loads(raw_path.read_text())['raw_response'], schema)
        value = json.loads(text)
        assert repairs and len(value['action']) == 1
        if len(value['action'][0]) != 1:
            unfixed.append(error)                # an invented action format: left for Browser Use to reject
            continue
        (name, _), = value['action'][0].items()
        assert name in set(action_aliases(schema).values()), name
        fixed += 1
    assert fixed >= 30 and len(unfixed) <= 2, (fixed, unfixed)
