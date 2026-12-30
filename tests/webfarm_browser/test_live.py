import asyncio
import json
import shutil

import pytest

from webfarm_browser.events import EventBus, validate_payload
from webfarm_browser.live import LiveError, LiveSession, start_url_for

from helpers import make_episode


def test_start_url_from_the_task():
    assert start_url_for('Open the EPA page about climate change on epa.gov.') == 'https://epa.gov'
    assert start_url_for('Go to https://www.ted.com/talks and play one') == 'https://www.ted.com/talks'
    assert start_url_for('Find the opening hours of the city library', default='https://search.example/') == 'https://search.example/'
    assert start_url_for('mail me at someone@example.com', default='D') == 'D'


class FakeRunner:
    """Plays a recorded episode into the session's run/ directory, file by file, like the real loop."""

    def __init__(self, episode, finish='finished'):
        self.state, self.episode, self.finish = 'ready', episode, finish
        self.listeners, self.sent = {}, []

    def send(self, message):
        self.sent.append(message)
        if message['cmd'] == 'run':
            asyncio.get_running_loop().create_task(self._play(message))
        elif message['cmd'] == 'stop':
            self.listeners[message['session_id']].put_nowait({'type': 'stopped', 'session_id': message['session_id']})

    async def _play(self, message):
        run_dir = __import__('pathlib').Path(message['run_dir'])
        run_dir.mkdir(parents=True)
        files = sorted(self.episode.glob('*.json'), key=lambda p: (p.name != 'started.json', p.name == 'result.json', p.name))
        for path in files:
            if path.name == 'result.json' and self.finish != 'finished':
                return
            data = json.loads(path.read_text())
            if path.name == 'result.json':
                data['stop_reason'] = 'agent_done'
            (run_dir/path.name).write_text(json.dumps(data))
            await asyncio.sleep(0)
        self.listeners[message['session_id']].put_nowait({'type': 'finished', 'session_id': message['session_id']})


def run_session(tmp_path, runner, stop_after=None):
    async def scenario():
        bus = EventBus('s1')
        session = LiveSession(runner, bus, tmp_path/'session', 'Open the page that lists all talks.', 'https://talks.example.org/')
        task = session.start()
        if stop_after is not None:
            await asyncio.sleep(stop_after)
            session.stop()
        await asyncio.wait_for(task, timeout=10)
        return bus.history
    return asyncio.run(scenario())


def test_live_session_streams_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr('webfarm_browser.live.POLL_SECONDS', 0.01)
    runner = FakeRunner(make_episode(tmp_path/'recorded'))
    events = run_session(tmp_path, runner)
    for event in events:
        validate_payload(event['type'], {k: v for k, v in event.items() if k not in ('type', 'session_id', 'seq', 'ts')})
    types = [e['type'] for e in events]
    assert types[0] == 'session.started' and events[0]['mode'] == 'live' and events[0]['site'] == 'talks.example.org'
    assert types.count('session.started') == 1
    assert runner.sent[0]['cmd'] == 'run' and runner.sent[0]['start_url'] == 'https://talks.example.org/'
    assert 'recovery.note' in types and 'recovery.choice' in types and 'step.executed' in types
    finished = events[-1]
    assert finished['type'] == 'session.finished' and finished['completion'] is True and finished['stop_reason'] == 'agent_done'


def test_live_session_stop(tmp_path, monkeypatch):
    monkeypatch.setattr('webfarm_browser.live.POLL_SECONDS', 0.01)
    runner = FakeRunner(make_episode(tmp_path/'recorded'), finish='never')
    events = run_session(tmp_path, runner, stop_after=0.05)
    assert any(m['cmd'] == 'stop' for m in runner.sent)
    assert events[-1]['type'] == 'session.finished' and events[-1]['stop_reason'] == 'user_stop'
    assert events[-2]['type'] == 'status' and events[-2]['label'] == 'Stopped'


def test_runner_not_ready(tmp_path):
    runner = FakeRunner(make_episode(tmp_path/'recorded'))
    runner.state = 'loading'
    runner.send = lambda message: (_ for _ in ()).throw(LiveError('The live agent is not ready'))
    events = run_session(tmp_path, runner)
    assert events[-1]['type'] == 'session.finished' and events[-1]['stop_reason'] == 'error'
    assert any(e['type'] == 'error' for e in events)


def test_manager_refuses_while_loading_or_busy(tmp_path):
    from webfarm_browser.server import SessionManager
    from webfarm_browser.store import Store
    runner = FakeRunner(make_episode(tmp_path/'recorded'))
    manager = SessionManager(Store(tmp_path/'home'), [tmp_path], runner, browser=None)
    runner.state = 'loading'
    with pytest.raises(LiveError, match='loading'):
        manager.start_live('Open the page that lists all talks')
    with pytest.raises(LiveError, match='Type a task'):
        manager.start_live('   ')
