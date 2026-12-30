import asyncio
import json
from pathlib import Path

import pytest

from webfarm_browser.events import EventBus, validate_payload
from webfarm_browser.replay import ReplayError, ReplaySession, build_timeline

from helpers import MARIE_CURIE, make_episode

GOLDEN = Path(__file__).parent/'golden'/'marie_curie_r0_C.json'
KEYS = ('step', 'action_type', 'outcome', 'gate', 'n', 'state', 'stage', 'sequence', 'recovery', 'completion')


def signature(events):
    """Compact form of a timeline: type plus the fields that drive the UI."""
    return [[event_type] + [[k, payload[k]] for k in KEYS if k in payload] for event_type, payload in events]


def test_synthetic_rescue_timeline(tmp_path):
    directory = make_episode(tmp_path)
    meta, frames, events = build_timeline(directory)
    for event_type, payload in events:
        validate_payload(event_type, payload)
    types = [t for t, _ in events]
    assert meta['site'] == 'talks.example.org' and meta['mode'] == 'replay'
    assert sorted(frames) == [0, 1, 2] and all(Path(p).exists() for p in frames.values())

    assessment = next(p for t, p in events if t == 'assessment' and p['step'] == 0)
    assert assessment == {'step': 0, 'phase': 'interaction_assessment', 'outcome': 'FAILURE',
                          'p_failure': 0.98, 'gate': 'triggered'}
    # failure -> recovering -> memory -> note, then the chosen option, then the recovery step
    order = [types.index(t) for t in ('assessment', 'memory.hits', 'recovery.note', 'recovery.options',
                                      'recovery.choice')]
    assert order == sorted(order)
    options = next(p for t, p in events if t == 'recovery.options')['options']
    assert options[0] == {'n': 1, 'label': "Open the link 'Talks'", 'url': 'https://talks.example.org/talks'}
    recovery_step = next(p for t, p in events if t == 'step.executed' and p['step'] == 1)
    assert recovery_step['recovery'] is True and recovery_step['action_type'] == 'NAVIGATE'
    # an option was picked, so the actor's own narration is not shown for that step
    assert [p['text'] for t, p in events if t == 'agent.message'] == ['Scroll down to find a talks index.']
    states = [p['state'] for t, p in events if t == 'status']
    assert states == ['running', 'recovering', 'running', 'done']
    written = next(p for t, p in events if t == 'memory.written')
    assert written['memory_id'] == 'abc123' and types.index('memory.written') > types.index('step.executed')
    assert types[-1] == 'session.finished' and events[-1][1]['completion'] is True


def test_rejects_incomplete_and_seeact(tmp_path):
    with pytest.raises(ReplayError):
        build_timeline(tmp_path)
    directory = make_episode(tmp_path/'run')
    (directory/'seeact-0000-prepare.json').write_text('{}')
    with pytest.raises(ReplayError):
        build_timeline(directory)


@pytest.mark.skipif(not MARIE_CURIE.exists(), reason='recorded web-v3 episode not available')
def test_marie_curie_matches_golden():
    meta, frames, events = build_timeline(MARIE_CURIE)
    for event_type, payload in events:
        validate_payload(event_type, payload)
    assert meta['source'] == 'wikipedia-wiki-marie-curie-r0-C'
    assert len(frames) == 6
    assert signature(events) == json.loads(GOLDEN.read_text())


@pytest.mark.skipif(not MARIE_CURIE.exists(), reason='recorded web-v3 episode not available')
def test_growing_directory_translates_to_the_same_events(tmp_path):
    """Live mode: files appear one by one in the order the run wrote them; polling after each file
    must add up to exactly the replay of the finished directory."""
    import shutil
    from webfarm_browser.replay import find_screenshots
    from webfarm_browser.translate import EpisodeTranslator
    _, _, expected = build_timeline(MARIE_CURIE)
    files = sorted((p for p in MARIE_CURIE.glob('*.json')), key=lambda p: p.stat().st_mtime)
    growing = tmp_path/'episode'
    growing.mkdir()
    screenshots = find_screenshots(MARIE_CURIE, 'wikipedia-wiki-marie-curie-r0-C')
    translator = EpisodeTranslator(growing, image_root=screenshots.parent, mode='replay',
                                   source='wikipedia-wiki-marie-curie-r0-C', completion=lambda r: r['completion'])
    events = []
    for path in files:
        shutil.copy(path, growing/path.name)
        events += translator.poll()
    assert translator.finished
    assert events == expected


def test_half_written_file_is_read_again_later(tmp_path):
    from webfarm_browser.translate import EpisodeTranslator
    directory = make_episode(tmp_path)
    started = (directory/'started.json').read_text()
    (directory/'started.json').write_text(started[:10])          # still being written
    translator = EpisodeTranslator(directory, image_root=None, mode='live', completion=lambda r: True)
    assert translator.poll() == []
    (directory/'started.json').write_text(started)
    events = translator.poll()
    assert events[0][0] == 'session.started' and translator.finished


def test_scroll_and_frame_size_in_synthetic_episode(tmp_path):
    _, _, events = build_timeline(make_episode(tmp_path))
    scroll = next(p for t, p in events if t == 'step.executed' and p['step'] == 0)
    assert scroll['scroll'] == {'direction': 'down', 'pages': 1.0}
    assert scroll['pointer'] is None and scroll['box'] is None and scroll['key'] is None
    frame = next(p for t, p in events if t == 'frame')
    assert (frame['width'], frame['height']) == (1, 1)      # read from the PNG header


def test_pointer_and_box_helpers():
    from webfarm_browser.replay import box_at, pointer_of
    record = {'native_results': [{'metadata': {'click_x': 640.0, 'click_y': 360.0}}]}
    assert pointer_of(record, (1280, 720)) == {'x': 0.5, 'y': 0.5, 'kind': 'click'}
    assert pointer_of({'native_results': [{'metadata': None}]}, (1280, 720)) is None
    observation = {'controls': [{'target_bbox': [0.0, 0.0, 1.0, 1.0]}, {'target_bbox': [0.4, 0.4, 0.2, 0.2]},
                                {'target_bbox': [0.9, 0.9, 0.05, 0.05]}]}
    assert box_at(observation, {'x': 0.5, 'y': 0.5}) == [0.4, 0.4, 0.2, 0.2]       # smallest containing box
    assert box_at(observation, None) is None


@pytest.mark.skipif(not MARIE_CURIE.exists(), reason='recorded web-v3 episode not available')
def test_marie_curie_pointer_positions():
    _, _, events = build_timeline(MARIE_CURIE)
    steps = {p['step']: p for t, p in events if t == 'step.executed'}
    # Browser Use metadata: typed at (468.1, 33) and clicked at (272, 33) on a 1280x720 viewport
    assert steps[0]['pointer'] == {'x': round(468.1484375 / 1280, 5), 'y': round(33 / 720, 5), 'kind': 'input'}
    assert steps[1]['pointer'] == {'x': 0.2125, 'y': round(33 / 720, 5), 'kind': 'click'}
    assert steps[0]['box'] == [0.207813, 0.023611, 0.315857, 0.044444]       # the search input
    assert steps[3]['key'] == 'Enter' and steps[3]['pointer'] is None
    assert all(p['width'] == 1280 and p['height'] == 720 for t, p in events if t == 'frame')


def test_session_pause_resume_stop(tmp_path):
    _, _, events = build_timeline(make_episode(tmp_path))

    async def yields(_):
        await asyncio.sleep(0)

    async def scenario():
        bus = EventBus('s')
        session = ReplaySession(bus, events, speed=1.0, sleep=yields)
        session.start()
        for _ in range(6):
            await asyncio.sleep(0)
        assert 0 < len(bus.history) < len(events)
        session.pause()
        published = len(bus.history)
        for _ in range(20):
            await asyncio.sleep(0)
        assert bus.history[-1]['state'] == 'paused' and len(bus.history) == published
        session.resume()
        session.stop()
        await session.task
        assert bus.history[-1]['type'] == 'session.finished' and bus.history[-1]['stop_reason'] == 'user_stop'
        assert len([e for e in bus.history if e['type'] == 'step.executed']) < 2
        session.pause()                      # no-op once finished
        assert bus.history[-1]['type'] == 'session.finished'

    async def runs_to_end():
        bus = EventBus('s')
        session = ReplaySession(bus, events, speed=1.0, sleep=yields)
        await session.start()
        session.stop()
        assert len(bus.history) == len(events) and bus.history[-1]['stop_reason'] == 'environment_terminal'
    asyncio.run(scenario())
    asyncio.run(runs_to_end())
