"""Live sessions, server side: the live runner process, task start/stop, and the event stream.

The runner (``live_runner.py``, Browser Use environment) runs the research loop and writes the
usual per-step records; ``LiveSession`` polls them through ``EpisodeTranslator`` and publishes the
same events replay uses, so the UI needs nothing live-specific beyond starting a task.
"""
import asyncio
import json
import os
import signal
from pathlib import Path
import re
from urllib.parse import urlparse

from webfarm_browser.events import status, thinking
from webfarm_browser.translate import EpisodeTranslator

REPO = Path(__file__).resolve().parents[2]
RUNNER_PYTHON = REPO/'.task2-assets'/'browser-use-env'/'bin'/'python'
DEFAULT_START_URL = os.environ.get('WEBFARM_START_URL', 'https://www.bing.com/')
POLL_SECONDS = 0.3
_URL = re.compile(r'(?<![@\w])((?:https?://)?(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?:/[^\s]*)?)', re.I)


class LiveError(ValueError):
    pass


def start_url_for(goal, default=DEFAULT_START_URL):
    """A site named in the task ("… on epa.gov", "https://…") is the start page; otherwise a search
    engine's home page, where the agent searches like a person would."""
    match = _URL.search(goal or '')
    if not match:
        return default
    url = match.group(1).rstrip('.,;:!?)\'"')
    return url if url.lower().startswith(('http://', 'https://')) else 'https://'+url


class LiveRunner:
    """The runner process: one per server, models loaded once, one task at a time."""

    def __init__(self, home, python=RUNNER_PYTHON):
        self.home, self.python = Path(home), Path(python)
        self.state, self.error, self.max_steps = 'off', None, None
        self.process = None
        self.listeners = {}          # session_id -> asyncio.Queue of runner messages
        self._reader = None

    async def start(self):
        if self.process is not None:
            return
        if not self.python.exists():
            self.state, self.error = 'unavailable', f'runner environment not found: {self.python}'
            return
        (self.home/'runner').mkdir(parents=True, exist_ok=True)
        log = open(self.home/'runner'/'runner.log', 'ab')
        env = dict(os.environ, PYTHONPATH=str(REPO/'src'))
        self.process = await asyncio.create_subprocess_exec(
            str(self.python), '-u', '-m', 'webfarm_browser.live_runner', str(self.home), cwd=str(REPO), env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log, limit=1 << 20,
            start_new_session=True)       # its own process group: the model and browser workers go with it
        self.state = 'loading'
        self._reader = asyncio.create_task(self._read())

    async def _read(self):
        while line := await self.process.stdout.readline():
            text = line.decode(errors='replace').strip()
            if not text.startswith('WEBFARM:'):
                continue
            message = json.loads(text[len('WEBFARM:'):])
            kind = message['type']
            if kind == 'ready':
                self.state, self.max_steps = 'ready', message.get('max_steps')
            elif kind == 'loading':
                self.state = 'loading'
            elif kind == 'failed' and message.get('session_id') is None:
                self.state, self.error = 'failed', message.get('error')
            queue = self.listeners.get(message.get('session_id'))
            if queue is not None:
                queue.put_nowait(message)
        self.state = 'failed' if self.state != 'off' else 'off'
        self.error = self.error or 'the live runner stopped'
        for queue in self.listeners.values():
            queue.put_nowait({'type': 'failed', 'error': self.error})

    def send(self, message):
        if self.process is None or self.process.stdin is None or self.state != 'ready':
            raise LiveError('The live agent is not ready')
        self.process.stdin.write((json.dumps(message)+'\n').encode())

    async def close(self):
        """Ask the runner to quit; if it cannot (e.g. still loading models), end its whole process
        group so no model or browser worker is left holding GPU memory."""
        if self.process is None:
            return
        try:
            self.process.stdin.write(b'{"cmd": "quit"}\n')
            await asyncio.wait_for(self.process.wait(), timeout=20)
        except (asyncio.TimeoutError, ConnectionError, RuntimeError):
            pass
        for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            try:
                os.killpg(self.process.pid, sig)
            except ProcessLookupError:
                break
            try:
                await asyncio.wait_for(self.process.wait(), timeout=grace)
            except asyncio.TimeoutError:
                continue
            # the runner is gone; its workers share the group and get the same signal
        self.state = 'off'


class LiveSession:
    """One task: tells the runner to start, streams settled records as events, handles stop."""

    def __init__(self, runner, bus, session_dir, goal, start_url, cdp_url=None, current_url=None, browser=None):
        self.runner, self.bus = runner, bus
        self.session_id = bus.session_id
        self.goal, self.start_url = goal, start_url          # start_url None: stay on the user's page
        self.cdp_url, self.current_url = cdp_url, current_url
        self.browser = browser               # cdp.BrowserHost: viewport pinned to 1280x720 while WARD drives
        self.run_dir, self.image_root = Path(session_dir)/'run', Path(session_dir)/'browser'
        # Complete = the supervisor saw the task done on the page (supervisor-complete.json, written when it
        # ended the episode or verified the actor's done). An unverified 'done' is not a completion.
        self.translator = EpisodeTranslator(self.run_dir, image_root=self.image_root, mode='live', source=None,
                                            completion=lambda result: bool(result.get('completion'))
                                            or (self.run_dir/'supervisor-complete.json').exists())
        self.done = False
        self.task = None

    def start(self):
        self.task = asyncio.create_task(self.run())
        return self.task

    def _publish(self, events):
        for event_type, payload in events:
            if event_type == 'session.started':
                continue                       # announced at once in run()
            self.bus.publish(event_type, payload)

    async def run(self):
        queue = asyncio.Queue()
        self.runner.listeners[self.session_id] = queue
        shown = self.start_url or self.current_url or ''
        site = urlparse(shown).hostname
        self.bus.publish('session.started', {'goal': self.goal, 'start_url': shown, 'mode': 'live',
                                             'source': None, 'system': 'C', 'site': site})
        self.bus.publish(*status('running', 'Opening the page'))
        self.bus.publish(*thinking('reading'))
        outcome = None
        if self.browser is not None:
            await self.browser.pin(True)
        try:
            self.runner.send({'cmd': 'run', 'session_id': self.session_id, 'goal': self.goal,
                              'start_url': self.start_url, 'run_dir': str(self.run_dir),
                              'image_root': str(self.image_root), 'cdp_url': self.cdp_url})
            grace = None
            while not self.translator.finished:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=POLL_SECONDS)
                except asyncio.TimeoutError:
                    message = None
                self._publish(self.translator.poll())
                if message is not None and message['type'] in ('finished', 'stopped', 'failed', 'busy'):
                    outcome = message
                if outcome is not None and outcome['type'] != 'finished':
                    break
                if outcome is not None:
                    grace = grace or asyncio.get_running_loop().time() + 5
                    if asyncio.get_running_loop().time() > grace:
                        break
        except LiveError as exc:
            outcome = {'type': 'failed', 'error': str(exc)}
        finally:
            self.runner.listeners.pop(self.session_id, None)
            if self.browser is not None:
                await self.browser.pin(False)          # back to the user's panel size
        if not self.translator.finished:
            self._finish(outcome or {'type': 'failed', 'error': 'the run ended without a result'})
        self.done = True

    def _finish(self, outcome):
        kind = outcome['type']
        if kind == 'stopped':
            self.bus.publish(*status('failed', 'Stopped'))
            reason = 'user_stop'
        else:
            message = ('Another task is still running.' if kind == 'busy'
                       else 'The agent stopped because of a technical problem.')
            self.bus.publish('error', {'message': message, 'detail': outcome.get('error')})
            self.bus.publish(*status('failed', 'Stopped'))
            reason = 'busy' if kind == 'busy' else 'error'
        self.bus.publish('session.finished', {'completion': False, 'stop_reason': reason,
                                              'steps': self.translator.next_step, 'counters': {},
                                              'elapsed_seconds': None})

    # controls used by the server
    def stop(self):
        if not self.done:
            self.runner.send({'cmd': 'stop', 'session_id': self.session_id})

    def pause(self):
        raise LiveError('Pause is not available for live tasks yet')

    resume = pause
