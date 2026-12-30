"""Research-loop episode records -> WebFARM Browser events, step by step.

Works on a finished directory (replay) and on one that is still being written by a live run
(``live.episode()``): ``poll()`` returns only the events that are settled since the last call.

Settled: step t's block is emitted once the loop has moved on, i.e. action t+1 exists, the next
actor call has started (``live.py`` starts it only after awaiting step t's assessment, so the
assessment, gate, note, memory and experience records of step t are already on disk), or the
episode has ended. Files are written once (``write_new``); a file that is not yet valid JSON is
treated as absent and read again on the next poll.
"""
import json
from pathlib import Path
import re
from urllib.parse import urlparse

from web_agent.eval.task2.assessment import describe_action
from webfarm_browser.events import status, thinking

DEFAULT_VIEWPORT = (1280, 720)   # web suite viewport (configs/eval/task2/web_tasks_v2.json)
_LINK_URL = re.compile(r'\s*\((https?://[^)]*)\)\s*$')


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


def option(n, label):
    match = _LINK_URL.search(label)
    return {'n': n, 'label': _LINK_URL.sub('', label) if match else label, 'url': match.group(1) if match else None}


def error_summary(action_record):
    for result in action_record.get('native_results') or []:
        if result.get('error'):
            return result['error'].strip().splitlines()[0][:160]
    return 'The agent produced no action'


class EpisodeTranslator:
    def __init__(self, directory, *, image_root, mode, completion, source=None):
        self.dir = Path(directory)
        self.image_root = Path(image_root) if image_root else None
        self.mode, self.completion, self.source = mode, completion, source
        self.cache = {}
        self.frames = {}                # screenshot sequence -> absolute path
        self.viewport = None
        self.started = False
        self.finished = False
        self.next_step = 0
        self.calls_done = 0
        self.state = 'running'
        self.experiences_done = set()
        self.live_call_announced = 0
        self.site = None
        self.goal = None
        self.start_url = None

    # -- file access -------------------------------------------------------------------------
    def _read(self, name):
        if name in self.cache:
            return self.cache[name]
        path = self.dir/name
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text())
        except (ValueError, OSError):
            return None
        self.cache[name] = value
        return value

    def _exists(self, name):
        return (self.dir/name).exists()

    def _experiences(self):
        out = []
        for path in sorted(self.dir.glob('experience-*.json')):
            record = self._read(path.name)
            if record is not None:
                out.append(record)
        return out

    # -- emitters ----------------------------------------------------------------------------
    def _frame(self, n, emit):
        obs = self._read(f'observation-{n:04d}.json')
        if obs is None:
            return
        sequence = obs['sequence']
        path = self.image_root/obs['image'] if self.image_root else None
        if path is not None and path.exists():
            self.frames[sequence] = str(path)
            if self.viewport is None:
                self.viewport = png_size(path)
        width, height = self.viewport or DEFAULT_VIEWPORT
        emit('frame', {'sequence': sequence, 'url': obs.get('url'),
                       'image': sequence if sequence in self.frames else None, 'width': width, 'height': height})

    def _settled(self, step, record):
        later_call = self.calls_done + record.get('actor_calls', 0) + 1
        return (self._exists(f'action-{step + 1:04d}.json') or self._exists(f'actor-{later_call:04d}-started.json')
                or self._exists('result.json') or self._exists('infrastructure-error.json'))

    def _emit_step(self, step, record, emit):
        viewport = self.viewport or DEFAULT_VIEWPORT
        calls = range(self.calls_done + 1, self.calls_done + record.get('actor_calls', 0) + 1)
        self.calls_done += record.get('actor_calls', 0)
        emit(*thinking('reading'))

        picked_option = False
        for call in calls:
            guards = [self._read(p.name) for p in sorted(self.dir.glob(f'actor-{call:04d}-guard-[0-9].json'))]
            for attempt, guard in enumerate([g for g in guards if g], 1):
                emit('guard.blocked', {'step': step, 'reason': guard['reason'], 'attempt': attempt})
            choice = self._read(f'actor-{call:04d}-choice.json')
            if choice is not None:
                emit('recovery.options', {'step': step, 'options': [option(i, o['label'])
                                                                    for i, o in enumerate(choice['options'], 1)]})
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
                                   'pointer': pointer,
                                   'box': box_at(self._read(f'observation-{step:04d}.json'), pointer),
                                   'scroll': scroll_of(record),
                                   'key': record.get('value') if record['action_type'] == 'PRESS_KEY' else None})
        else:
            done = next((a['done'] for a in output.get('action', []) if 'done' in a), None)
            if done is not None:
                emit('agent.message', {'text': done.get('text') or 'I think the task is done.'})
            emit('step.noop', {'step': step, 'reason': 'done' if done is not None else error_summary(record)})
        self._frame(step + 1, emit)

        assessment_record = self._read(f'assessment-{step:04d}.json')
        if assessment_record is not None:
            emit(*thinking('assessing'))
            assessment = assessment_record['assessment']
            outcome = assessment['signals']['outcome_label']
            note = self._read(f'note-{step:04d}.json')
            gate = 'triggered' if note is not None else 'uncertain' if self._exists(f'gate-{step:04d}.json') else 'none'
            emit('assessment', {'step': step, 'phase': assessment['phase'], 'outcome': outcome,
                                'p_failure': (assessment.get('outcome_probabilities') or {}).get('FAILURE'),
                                'gate': gate})
            if note is not None:
                if self.state != 'recovering':
                    emit(*status('recovering'))
                    self.state = 'recovering'
                emit(*thinking('recovering'))
                memory = self._read(f'memory-{step:04d}.json')
                if memory is not None and memory.get('examples'):
                    emit('memory.hits', {'step': step, 'examples': memory['examples']})
                emit('recovery.note', {'step': step, 'text': note['text'], 'facts': note.get('facts') or {}})
            elif outcome == 'SUCCESS' and self.state == 'recovering':
                emit(*status('running'))
                self.state = 'running'

        # An incident opened at step k closes when its last recovery attempt is assessed.
        for experience in self._experiences():
            opened = int(experience['incident_id'].split('-')[1])
            if experience['incident_id'] not in self.experiences_done and \
                    opened + len(experience['record']['recovery_attempts']) <= step:
                self._emit_experience(experience, emit)

    def _emit_experience(self, experience, emit):
        self.experiences_done.add(experience['incident_id'])
        if experience.get('stored'):
            emit('memory.written', {'memory_id': experience['memory_id'], 'page': experience['record']['page_url'],
                                    'resolved': experience['resolved'],
                                    'store_probability': experience['store_probability']})

    # -- public ------------------------------------------------------------------------------
    def poll(self):
        events = []
        emit = lambda event_type, payload: events.append((event_type, payload))
        if self.finished:
            return events
        if not self.started:
            started, first = self._read('started.json'), self._read('observation-0000.json')
            if started is None or first is None:
                return events
            self.goal, self.start_url = started['block']['goal'], first.get('url')
            self.site = urlparse(self.start_url or '').hostname
            emit('session.started', {'goal': self.goal, 'start_url': self.start_url, 'mode': self.mode,
                                     'source': self.source, 'system': started['system'], 'site': self.site})
            emit(*status('running'))
            self._frame(0, emit)
            self.started = True

        while True:
            record = self._read(f'action-{self.next_step:04d}.json')
            if record is None or not self._settled(self.next_step, record):
                break
            self._emit_step(self.next_step, record, emit)
            self.next_step += 1

        result, error = self._read('result.json'), self._read('infrastructure-error.json')
        if result is None and error is None:
            # Live only: say the agent is working on the next step while its actor call runs.
            call = self.calls_done + 1
            if self.mode == 'live' and call > self.live_call_announced and self._exists(f'actor-{call:04d}-started.json'):
                self.live_call_announced = call
                emit(*thinking('choosing'))
            return events

        for experience in self._experiences():
            if experience['incident_id'] not in self.experiences_done:
                self._emit_experience(experience, emit)
        if result is not None:
            completion = bool(self.completion(result))
            closing = self._read('supervisor-complete.json')
            if completion and closing and closing.get('text'):
                emit('agent.message', {'text': closing['text']})
            emit(*status('done' if completion else 'failed'))
            emit('session.finished', {'completion': completion, 'stop_reason': result['stop_reason'],
                                      'steps': result['agent_steps'], 'counters': result['counters'],
                                      'elapsed_seconds': result['elapsed_seconds']})
        else:
            emit('error', {'message': 'The agent stopped because of a technical problem.', 'detail': error.get('error')})
            emit(*status('failed', 'Stopped'))
            emit('session.finished', {'completion': False, 'stop_reason': 'infrastructure_error', 'steps': self.next_step,
                                      'counters': {}, 'elapsed_seconds': None})
        self.finished = True
        return events
