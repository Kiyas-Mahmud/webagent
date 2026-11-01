"""Builders for a small synthetic episode in the research loop's record layout."""
import json
from pathlib import Path
import struct
import zlib

REPO = Path(__file__).resolve().parents[2]
MARIE_CURIE = REPO/'.task2-assets/comparison/web-v3/episodes/0-wikipedia-wiki-marie-curie-C'


def png_bytes():
    """A valid 1x1 PNG."""
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(b'\x00\xff\xff\xff')) + chunk(b'IEND', b''))


def _write(path, value):
    path.write_text(json.dumps(value))


def make_episode(run_root):
    """Run with one C episode: scroll fails (P 0.98) -> note + memory -> option 1 chosen -> navigate succeeds."""
    episode_id = 'talks-r0-C'
    directory = run_root/'episodes'/'0-talks-C'
    directory.mkdir(parents=True)
    images = run_root/'browser'/'20261101T000000'/episode_id/'images'
    images.mkdir(parents=True)
    goal = 'Open the page that lists all talks.'
    urls = ['https://talks.example.org/', 'https://talks.example.org/', 'https://talks.example.org/talks']
    _write(directory/'started.json', {'episode_id': episode_id, 'system': 'C',
                                      'block': {'goal': goal, 'task': 'talks', 'repeat_id': 0}})
    for n, url in enumerate(urls):
        (images/f'{n:04d}.png').write_bytes(png_bytes())
        _write(directory/f'observation-{n:04d}.json', {'episode_id': episode_id, 'observation_id': f'o{n}',
                                                       'sequence': n, 'image': f'images/{n:04d}.png', 'url': url})
    _write(directory/'action-0000.json', {
        'step': 0, 'actor_calls': 1, 'action_type': 'SCROLL', 'value': '{"down": true, "pages": 1.0}', 'target': None,
        'execution_status': 'executed', 'recovery_proposal': False, 'incident_id': None,
        'native_output': {'next_goal': 'Scroll down to find a talks index.', 'action': [{'scroll': {'down': True}}]},
        'native_results': [{'error': None}]})
    _write(directory/'action-0001.json', {
        'step': 1, 'actor_calls': 1, 'action_type': 'NAVIGATE', 'value': 'https://talks.example.org/talks',
        'target': None, 'execution_status': 'executed', 'recovery_proposal': True, 'incident_id': 'incident-0',
        'native_output': {'next_goal': "Open the link 'Talks'", 'action': [{'navigate': {'url': urls[2]}}]},
        'native_results': [{'error': None}]})
    _write(directory/'assessment-0000.json', {'assessment': {
        'phase': 'interaction_assessment', 'signals': {'outcome_label': 'FAILURE'},
        'outcome_probabilities': {'FAILURE': 0.98, 'SUCCESS': 0.02}}})
    _write(directory/'assessment-0001.json', {'assessment': {
        'phase': 'recovery_assessment', 'signals': {'outcome_label': 'SUCCESS'}}})
    _write(directory/'note-0000.json', {'schema': 'task2.recovery_note.v3', 'p_failure': 0.98,
                                        'text': 'FAILURE MONITOR: your last action (scroll down) did not make progress.',
                                        'facts': {'scroll': {'at_bottom': True}}})
    _write(directory/'memory-0000.json', {'examples': [{'past_task': 'Find talks', 'similarity': 0.9}]})
    _write(directory/'actor-0002-choice.json', {'chosen': 1, 'options': [
        {'label': "Open the link 'Talks' (https://talks.example.org/talks)", 'action': {}},
        {'label': 'Go back to the previous page', 'action': {}}]})
    _write(directory/'experience-incident-0.json', {
        'incident_id': 'incident-0', 'memory_id': 'abc123', 'resolved': True, 'stored': True,
        'store_probability': 0.81,
        'record': {'page_url': urls[0], 'recovery_attempts': [{'action_type': 'NAVIGATE', 'assessed_outcome': 'SUCCESS'}]}})
    _write(directory/'result.json', {'episode_id': episode_id, 'system': 'C', 'block': {'goal': goal},
                                     'completion': True, 'stop_reason': 'environment_terminal', 'agent_steps': 2,
                                     'counters': {'executed': 2}, 'elapsed_seconds': 42.0, 'recovery_attempts': 1})
    return directory
