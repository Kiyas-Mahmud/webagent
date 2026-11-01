"""Replay a recorded Browser Use episode (web-v2/v3, systems A and C) as WebFARM Browser events.

The timeline is built only from records the research loop wrote (``live.py``): nothing is
invented. Ordering follows the loop: actor call(s) for step t (guard blocks, recovery option
choice) -> executed action -> new screenshot -> P1 assessment -> memory query and recovery
note on a confident failure -> P4 write when the incident closes.

Not covered: SeeAct episodes (system S/T, different record layout).
"""
import asyncio
import json
import re
from pathlib import Path
from urllib.parse import urlparse

from web_agent.eval.task2.assessment import describe_action
from webfarm_browser.events import status, thinking

# Seconds before each event at speed 1 (readable pacing; recorded timing is not reproduced).
DELAYS = {'session.started': 0.0, 'status': 0.2, 'frame': 0.6, 'thinking': 0.9, 'agent.message': 0.8,
          'step.executed': 1.0, 'step.noop': 0.8, 'assessment': 0.9, 'memory.hits': 0.8,
          'recovery.note': 1.2, 'recovery.options': 1.0, 'recovery.choice': 1.2, 'guard.blocked': 1.0,
          'memory.written': 0.6, 'session.finished': 0.3}

_LINK_URL = re.compile(r'\s*\((https?://[^)]*)\)\s*$')


class ReplayError(ValueError):
    pass


def _load(path):
    return json.loads(Path(path).read_text())


def _numbered(directory, prefix):
    """{n: record} for files like ``prefix-0003.json``."""
    out = {}
    for path in directory.glob(f'{prefix}-[0-9][0-9][0-9][0-9].json'):
        out[int(path.stem.split('-')[-1])] = _load(path)
    return out


def _option(n, label):
    match = _LINK_URL.search(label)
    return {'n': n, 'label': _LINK_URL.sub('', label) if match else label, 'url': match.group(1) if match else None}


def _error_summary(action_record):
    for result in action_record.get('native_results') or []:
        if result.get('error'):
            first = result['error'].strip().splitlines()[0]
            return first[:160]
    return 'The agent produced no action'


DEFAULT_VIEWPORT = (1280, 720)   # web suite viewport (configs/eval/task2/web_tasks_v2.json)


def png_size(path):
    """(width, height) from a PNG header, without decoding the image."""
    with open(path, 'rb') as handle:
        head = handle.read(24)
    if head[:8] != b'\x89PNG\r\n\x1a\n':
        return None
    return int.from_bytes(head[16:20], 'big'), int.from_bytes(head[20:24], 'big')


def pointer_of(record, viewport):
    """Where Browser Use clicked or typed, normalised to the viewport (it records CSS pixels)."""
    width, height = viewport
    for result in record.get('native_results') or []:
        meta = result.get('metadata') or {}
        for kind, (kx, ky) in (('click', ('click_x', 'click_y')), ('input', ('input_x', 'input_y'))):
            if meta.get(kx) is not None and meta.get(ky) is not None:
                return {'x': round(meta[kx] / width, 5), 'y': round(meta[ky] / height, 5), 'kind': kind}
    return None


def box_at(observation, pointer):
    """Bounding box [x, y, w, h] (normalised) of the smallest observed control under the pointer."""
    if not observation or not pointer:
        return None
    best = None
    for control in observation.get('controls') or []:
        box = control.get('target_bbox')
        if not box or box[2] <= 0 or box[3] <= 0:
            continue
        if box[0] <= pointer['x'] <= box[0] + box[2] and box[1] <= pointer['y'] <= box[1] + box[3]:
            if best is None or box[2] * box[3] < best[2] * best[3]:
                best = box
    return best


def scroll_of(record):
    if record.get('action_type') != 'SCROLL':
        return None
    try:
        params = json.loads(record.get('value') or '{}')
    except ValueError:
        params = {}
    return {'direction': 'down' if params.get('down', True) else 'up', 'pages': params.get('pages')}


def find_screenshots(episode_dir, episode_id):
    """Screenshots live in ``<run>/browser/<stamp>/<episode_id>/images``."""
    run_root = Path(episode_dir).resolve().parent.parent
    matches = sorted(run_root.glob(f'browser/*/{episode_id}/images'))
    return matches[-1] if matches else None


def build_timeline(episode_dir):
    """Return (meta, frames, events): events are (type, payload) pairs in emission order."""
    episode_dir = Path(episode_dir)
    started_path, result_path = episode_dir/'started.json', episode_dir/'result.json'
    if not started_path.exists() or not result_path.exists():
        raise ReplayError(f'Not a complete episode directory: {episode_dir}')
    started, result = _load(started_path), _load(result_path)
    if any(episode_dir.glob('seeact-*.json')):
        raise ReplayError('SeeAct episodes are not supported by replay yet')
    episode_id, goal = started['episode_id'], started['block']['goal']

    observations = _numbered(episode_dir, 'observation')
    actions = _numbered(episode_dir, 'action')
    assessments = _numbered(episode_dir, 'assessment')
    notes = _numbered(episode_dir, 'note')
    memories = _numbered(episode_dir, 'memory')
    gates = _numbered(episode_dir, 'gate')
    choices = {int(p.name.split('-')[1]): _load(p) for p in episode_dir.glob('actor-*-choice.json')}
    guards = {}
    for path in sorted(episode_dir.glob('actor-*-guard-[0-9].json')):
        guards.setdefault(int(path.name.split('-')[1]), []).append(_load(path))
    experiences = [_load(p) for p in sorted(episode_dir.glob('experience-*.json'))]
    if 0 not in observations:
        raise ReplayError('Episode has no initial observation')

    screenshots = find_screenshots(episode_dir, episode_id)
    frames = {}
    if screenshots is not None:
        for n, obs in observations.items():
            path = screenshots.parent/obs['image']
            if path.exists():
                frames[obs['sequence']] = str(path)

    viewport = (png_size(frames[min(frames)]) if frames else None) or DEFAULT_VIEWPORT

    # An incident opened at step k closes when its last recovery attempt is assessed.
    last_step = max(actions) if actions else 0
    closing = {}
    for exp in experiences:
        opened = int(exp['incident_id'].split('-')[1])
        closes = min(opened + len(exp['record']['recovery_attempts']), last_step)
        closing.setdefault(closes, []).append(exp)

    events = []
    emit = lambda event_type, payload: events.append((event_type, payload))

    def frame(n):
        if n in observations:
            obs = observations[n]
            emit('frame', {'sequence': obs['sequence'], 'url': obs.get('url'),
                           'image': obs['sequence'] if obs['sequence'] in frames else None,
                           'width': viewport[0], 'height': viewport[1]})

    start_url = observations[0].get('url')
    emit('session.started', {'goal': goal, 'start_url': start_url, 'mode': 'replay', 'source': episode_id,
                             'system': started['system'], 'site': urlparse(start_url or '').hostname})
    emit(*status('running'))
    frame(0)

    calls_done = 0
    state = 'running'
    for step in sorted(actions):
        record = actions[step]
        calls = range(calls_done + 1, calls_done + record.get('actor_calls', 0) + 1)
        calls_done += record.get('actor_calls', 0)
        emit(*thinking('reading'))

        picked_option = False
        for call in calls:
            for attempt, guard in enumerate(guards.get(call, []), 1):
                emit('guard.blocked', {'step': step, 'reason': guard['reason'], 'attempt': attempt})
            if call in choices:
                choice = choices[call]
                emit('recovery.options', {'step': step, 'options': [_option(i, o['label']) for i, o in
                                                                    enumerate(choice['options'], 1)]})
                emit(*thinking('choosing_option'))
                emit('recovery.choice', {'step': step, 'n': choice['chosen']})
                picked_option = picked_option or bool(choice['chosen'])

        output = record.get('native_output') or {}
        if not picked_option:
            emit(*thinking('choosing'))
            if output.get('next_goal'):
                emit('agent.message', {'text': output['next_goal']})

        if record.get('action_type'):
            element = record.get('element')
            pointer = pointer_of(record, viewport)
            emit('step.executed', {'step': step, 'action_type': record['action_type'],
                                   'label': describe_action(record['action_type'], element, record.get('value')),
                                   'value': record.get('value'), 'element': element,
                                   'status': record.get('execution_status', 'executed'),
                                   'recovery': bool(record.get('recovery_proposal')),
                                   'pointer': pointer, 'box': box_at(observations.get(step), pointer),
                                   'scroll': scroll_of(record),
                                   'key': record.get('value') if record['action_type'] == 'PRESS_KEY' else None})
        else:
            done = next((a['done'] for a in output.get('action', []) if 'done' in a), None)
            if done is not None:
                emit('agent.message', {'text': done.get('text') or 'I think the task is done.'})
            emit('step.noop', {'step': step, 'reason': 'done' if done is not None else _error_summary(record)})
        frame(step + 1)

        if step in assessments:
            emit(*thinking('assessing'))
            assessment = assessments[step]['assessment']
            outcome = assessment['signals']['outcome_label']
            gate = 'triggered' if step in notes else 'uncertain' if step in gates else 'none'
            emit('assessment', {'step': step, 'phase': assessment['phase'], 'outcome': outcome,
                                'p_failure': (assessment.get('outcome_probabilities') or {}).get('FAILURE'),
                                'gate': gate})
            if step in notes:
                if state != 'recovering':
                    emit(*status('recovering')); state = 'recovering'
                emit(*thinking('recovering'))
                if step in memories and memories[step].get('examples'):
                    emit('memory.hits', {'step': step, 'examples': memories[step]['examples']})
                note = notes[step]
                emit('recovery.note', {'step': step, 'text': note['text'], 'facts': note.get('facts') or {}})
            elif outcome == 'SUCCESS' and state == 'recovering':
                emit(*status('running')); state = 'running'

        for exp in closing.get(step, []):
            if exp.get('stored'):
                emit('memory.written', {'memory_id': exp['memory_id'], 'page': exp['record']['page_url'],
                                        'resolved': exp['resolved'], 'store_probability': exp['store_probability']})

    emit(*status('done' if result['completion'] else 'failed'))
    emit('session.finished', {'completion': result['completion'], 'stop_reason': result['stop_reason'],
                              'steps': result['agent_steps'], 'counters': result['counters'],
                              'elapsed_seconds': result['elapsed_seconds']})
    meta = {'title': goal, 'goal': goal, 'site': urlparse(start_url or '').hostname, 'mode': 'replay',
            'source': episode_id, 'episode_dir': str(episode_dir.resolve())}
    return meta, frames, events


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
