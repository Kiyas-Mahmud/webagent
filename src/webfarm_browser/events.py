"""Event schema shared by live sessions and replays (plan §5), and the per-session event bus.

An event is a flat JSON object: ``{"type", "session_id", "seq", "ts", ...payload}``.
Each type declares its required payload keys; anything else is rejected, so the UI can
rely on the fields being there.
"""
import asyncio
import time

STATES = ('idle', 'running', 'paused', 'takeover', 'recovering', 'awaiting_approval', 'handover', 'done', 'failed')
THINKING_STAGES = ('reading', 'choosing', 'assessing', 'recovering', 'choosing_option', 'checking_done')

# type -> required payload keys (optional extras, e.g. step.executed pointer/box/scroll/key and
# frame width/height, may be added; envelope keys may not)
EVENT_FIELDS = {
    'session.started': ('goal', 'start_url', 'mode', 'source'),
    'status': ('state', 'label'),
    'thinking': ('stage', 'label'),
    'agent.message': ('text',),
    'frame': ('sequence', 'url', 'image'),
    'step.executed': ('step', 'action_type', 'label', 'value', 'element', 'status', 'recovery'),
    'step.noop': ('step', 'reason'),
    'assessment': ('step', 'phase', 'outcome', 'p_failure', 'gate'),
    'recovery.note': ('step', 'text', 'facts'),
    'memory.hits': ('step', 'examples'),
    'recovery.options': ('step', 'options'),
    'recovery.choice': ('step', 'n'),
    'guard.blocked': ('step', 'reason', 'attempt'),
    'memory.written': ('memory_id', 'page', 'resolved', 'store_probability'),
    'approval.request': ('approval_id', 'label', 'url', 'reason'),
    'handover.request': ('reason',),
    'done.claim': ('summary',),
    'session.finished': ('completion', 'stop_reason', 'steps', 'counters', 'elapsed_seconds'),
    'error': ('message',),
}
ENVELOPE = ('type', 'session_id', 'seq', 'ts')

STATUS_LABELS = {'idle': 'Agent ready', 'running': 'Monitoring', 'paused': 'Paused', 'takeover': 'You are driving',
                 'recovering': 'Recovering', 'awaiting_approval': 'Needs your approval', 'handover': 'Your turn',
                 'done': 'Task done', 'failed': 'Not finished'}
THINKING_LABELS = {'reading': 'Reading the page', 'choosing': 'Choosing the next action',
                   'assessing': 'Assessing the step', 'recovering': 'Building recovery options',
                   'choosing_option': 'Picking a recovery option', 'checking_done': 'Checking if the task is done'}


class EventError(ValueError):
    pass


def validate_payload(event_type, payload):
    """Check a payload against the schema; returns it unchanged."""
    if event_type not in EVENT_FIELDS:
        raise EventError(f'Unknown event type: {event_type}')
    required = EVENT_FIELDS[event_type]
    missing = [k for k in required if k not in payload]
    if missing:
        raise EventError(f'{event_type}: missing {missing}')
    clash = [k for k in payload if k in ENVELOPE]
    if clash:
        raise EventError(f'{event_type}: payload uses envelope keys {clash}')
    if event_type == 'status' and payload['state'] not in STATES:
        raise EventError(f'Unknown state: {payload["state"]}')
    if event_type == 'thinking' and payload['stage'] not in THINKING_STAGES:
        raise EventError(f'Unknown thinking stage: {payload["stage"]}')
    return payload


def status(state, label=None):
    return 'status', {'state': state, 'label': label or STATUS_LABELS[state]}


def thinking(stage):
    return 'thinking', {'stage': stage, 'label': THINKING_LABELS[stage]}


class EventBus:
    """Numbers events, keeps the full log, persists it, and fans it out to subscribers."""

    def __init__(self, session_id, sink=None, clock=time.time):
        self.session_id = session_id
        self.sink = sink            # callable(event) -> None, e.g. Store.append_event
        self.clock = clock
        self.history = []
        self.subscribers = set()

    def publish(self, event_type, payload):
        validate_payload(event_type, payload)
        event = {'type': event_type, 'session_id': self.session_id, 'seq': len(self.history),
                 'ts': self.clock(), **payload}
        self.history.append(event)
        if self.sink is not None:
            self.sink(event)
        for queue in list(self.subscribers):
            queue.put_nowait(event)
        return event

    def subscribe(self):
        """Queue pre-filled with the backlog, then live events (no gap, no duplicates)."""
        queue = asyncio.Queue()
        for event in self.history:
            queue.put_nowait(event)
        self.subscribers.add(queue)
        return queue

    def unsubscribe(self, queue):
        self.subscribers.discard(queue)
