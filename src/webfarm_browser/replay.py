"""Replay a recorded Browser Use episode (web-v2/v3, systems A and C) as WebFARM Browser events.

The timeline is built only from records the research loop wrote (``live.py``): nothing is
invented. Ordering follows the loop: actor call(s) for step t (guard blocks, recovery option
choice) -> executed action -> new screenshot -> P1 assessment -> memory query and recovery
note on a confident failure -> P4 write when the incident closes.

Not covered: SeeAct episodes (system S/T, different record layout).
"""
import asyncio
import json
from pathlib import Path

from webfarm_browser.events import status
from webfarm_browser.translate import (  # noqa: F401  (re-exported for callers and tests)
    DEFAULT_VIEWPORT, EpisodeTranslator, box_at, png_size, pointer_of, scroll_of)

# Seconds before each event at speed 1 (readable pacing; recorded timing is not reproduced).
DELAYS = {'session.started': 0.0, 'status': 0.2, 'frame': 0.6, 'thinking': 0.9, 'agent.message': 0.8,
          'step.executed': 1.0, 'step.noop': 0.8, 'assessment': 0.9, 'memory.hits': 0.8,
          'recovery.note': 1.2, 'recovery.options': 1.0, 'recovery.choice': 1.2, 'guard.blocked': 1.0,
          'memory.written': 0.6, 'session.finished': 0.3}


class ReplayError(ValueError):
    pass


def find_screenshots(episode_dir, episode_id):
    """Screenshots live in ``<run>/browser/<stamp>/<episode_id>/images``."""
    run_root = Path(episode_dir).resolve().parent.parent
    matches = sorted(run_root.glob(f'browser/*/{episode_id}/images'))
    return matches[-1] if matches else None


def build_timeline(episode_dir):
    """Return (meta, frames, events) for a finished episode: events are (type, payload) pairs."""
    episode_dir = Path(episode_dir)
    started_path, result_path = episode_dir/'started.json', episode_dir/'result.json'
    if not started_path.exists() or not result_path.exists():
        raise ReplayError(f'Not a complete episode directory: {episode_dir}')
    if any(episode_dir.glob('seeact-*.json')):
        raise ReplayError('SeeAct episodes are not supported by replay yet')
    if not (episode_dir/'observation-0000.json').exists():
        raise ReplayError('Episode has no initial observation')
    episode_id = json.loads(started_path.read_text())['episode_id']
    screenshots = find_screenshots(episode_dir, episode_id)
    translator = EpisodeTranslator(episode_dir, image_root=screenshots.parent if screenshots else None,
                                   mode='replay', source=episode_id, completion=lambda result: result['completion'])
    events = translator.poll()
    if not translator.finished:
        raise ReplayError('Episode records are incomplete')
    meta = {'title': translator.goal, 'goal': translator.goal, 'site': translator.site, 'mode': 'replay',
            'source': episode_id, 'episode_dir': str(episode_dir.resolve())}
    return meta, translator.frames, events


class ReplaySession:
    """Plays a timeline onto an EventBus; supports pause, resume and stop."""

    def __init__(self, bus, events, *, speed=1.0, sleep=asyncio.sleep):
        if speed <= 0:
            raise ReplayError('speed must be positive')
        self.bus, self.events, self.speed, self.sleep = bus, events, speed, sleep
        self.running = asyncio.Event(); self.running.set()
        self.stopped = False
        self.task = None

    def start(self):
        self.task = asyncio.create_task(self.run())
        return self.task

    async def run(self):
        for event_type, payload in self.events:
            await self.sleep(DELAYS.get(event_type, 0.5) / self.speed)
            await self.running.wait()
            if self.stopped:
                break
            self.bus.publish(event_type, payload)
        if self.stopped:
            self.bus.publish(*status('failed', 'Stopped'))
            self.bus.publish('session.finished', {'completion': False, 'stop_reason': 'user_stop', 'steps': None,
                                                  'counters': {}, 'elapsed_seconds': None})
        self.done = True

    done = False

    def pause(self):
        if self.running.is_set() and not (self.stopped or self.done):
            self.running.clear()
            self.bus.publish(*status('paused'))

    def resume(self):
        if not self.running.is_set() and not (self.stopped or self.done):
            self.bus.publish(*status('running'))
            self.running.set()

    def stop(self):
        if not self.done:
            self.stopped = True
            self.running.set()
