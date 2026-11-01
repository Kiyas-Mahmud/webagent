import asyncio

import pytest

from webfarm_browser.events import EVENT_FIELDS, EventBus, EventError, status, thinking, validate_payload


def test_unknown_type_and_missing_keys_are_rejected():
    with pytest.raises(EventError):
        validate_payload('nope', {})
    with pytest.raises(EventError):
        validate_payload('assessment', {'step': 1, 'phase': 'x', 'outcome': 'FAILURE', 'p_failure': 0.9})
    with pytest.raises(EventError):
        validate_payload('agent.message', {'text': 'hi', 'seq': 3})


def test_status_and_thinking_values_are_checked():
    validate_payload(*status('recovering'))
    validate_payload(*thinking('assessing'))
    with pytest.raises(EventError):
        validate_payload('status', {'state': 'sleeping', 'label': 'x'})
    with pytest.raises(EventError):
        validate_payload('thinking', {'stage': 'dreaming', 'label': 'x'})


def test_bus_numbers_persists_and_replays_backlog():
    async def scenario():
        sunk = []
        bus = EventBus('s1', sink=sunk.append, clock=lambda: 1.0)
        bus.publish('agent.message', {'text': 'one'})
        queue = bus.subscribe()
        bus.publish('agent.message', {'text': 'two'})
        got = [queue.get_nowait(), queue.get_nowait()]
        assert [e['text'] for e in got] == ['one', 'two']
        assert [e['seq'] for e in got] == [0, 1]
        assert sunk == bus.history
        assert got[0] == {'type': 'agent.message', 'session_id': 's1', 'seq': 0, 'ts': 1.0, 'text': 'one'}
        bus.unsubscribe(queue)
        bus.publish('agent.message', {'text': 'three'})
        assert queue.empty()
    asyncio.run(scenario())


def test_every_type_has_required_fields():
    assert all(isinstance(fields, tuple) and fields for fields in EVENT_FIELDS.values())
