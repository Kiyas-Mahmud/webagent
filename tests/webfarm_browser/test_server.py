from fastapi.testclient import TestClient
import pytest

from webfarm_browser.server import create_app

from helpers import make_episode

TOKEN = 'test-token'


@pytest.fixture()
def setup(tmp_path):
    episode = make_episode(tmp_path/'runs'/'web-test')
    ui = tmp_path/'ui'
    (ui/'_nuxt').mkdir(parents=True)
    (ui/'index.html').write_text('<html>index</html>')
    (ui/'200.html').write_text('<html>spa</html>')
    (ui/'_nuxt'/'app.js').write_text('console.log(1)')
    (tmp_path/'secret.txt').write_text('no')
    app = create_app(home=tmp_path/'home', token=TOKEN, replay_roots=[tmp_path/'runs'], ui_dir=ui)
    with TestClient(app) as client:
        yield client, episode, tmp_path


def headers():
    return {'x-webfarm-token': TOKEN}


def test_token_required(setup):
    client, _, _ = setup
    assert client.get('/api/health').status_code == 401
    assert client.get('/api/health', headers={'x-webfarm-token': 'wrong'}).status_code == 401
    assert client.get('/api/health', headers=headers()).json()['replay'] is True
    with pytest.raises(Exception):
        with client.websocket_connect('/ws?token=wrong') as socket:
            socket.receive_json()


def test_episode_listing_and_root_check(setup, tmp_path):
    client, episode, base = setup
    listed = client.get('/api/replay/episodes', headers=headers()).json()
    assert [e['episode_id'] for e in listed] == ['talks-r0-C']
    outside = make_episode(base/'elsewhere')
    response = client.post('/api/replay', json={'episode_dir': str(outside)}, headers=headers())
    assert response.status_code == 400


def test_replay_over_websocket_then_history_and_frames(setup):
    client, episode, _ = setup
    with client.websocket_connect(f'/ws?token={TOKEN}') as socket:
        assert socket.receive_json()['type'] == 'hello'
        socket.send_json({'cmd': 'replay', 'episode_dir': str(episode), 'speed': 1000})
        received = []
        while True:
            event = socket.receive_json()
            received.append(event)
            if event['type'] == 'session.finished':
                break
    session_id = received[0]['session_id']
    assert [e['seq'] for e in received] == list(range(len(received)))
    assert received[0]['type'] == 'session.started'

    stored = client.get(f'/api/sessions/{session_id}/events', headers=headers()).json()
    assert stored == received
    history = client.get('/api/sessions', headers=headers(), params={'query': 'talks'}).json()
    assert history[0]['id'] == session_id and history[0]['completion'] is True and history[0]['steps'] == 2

    frame = client.get(f'/api/sessions/{session_id}/frames/0', params={'token': TOKEN})
    assert frame.status_code == 200 and frame.content.startswith(b'\x89PNG')
    assert client.get(f'/api/sessions/{session_id}/frames/99', headers=headers()).status_code == 404
    # an encoded traversal reaches the handler as the session id and is refused
    assert client.get('/api/sessions/..%2F..%2Fetc/events', headers=headers()).status_code == 404
    assert client.get('/api/sessions/..%2F..%2Fetc/frames/0', headers=headers()).status_code == 404


def test_serves_ui_with_spa_fallback(setup):
    client, _, _ = setup
    assert client.get('/_nuxt/app.js').text == 'console.log(1)'
    assert client.get('/').text == '<html>spa</html>'
    assert client.get('/session/abc123').text == '<html>spa</html>'
    assert 'no' != client.get('/../secret.txt').text
    assert client.get('/api/nothing').status_code == 404
    # episode listing carries the site for favicons
    listed = client.get('/api/replay/episodes', headers=headers()).json()
    assert listed[0]['site'] == 'talks.example.org'


def test_unknown_command_reports_error(setup):
    client, _, _ = setup
    with client.websocket_connect(f'/ws?token={TOKEN}') as socket:
        socket.receive_json()
        socket.send_json({'cmd': 'takeover', 'session_id': 'x'})
        assert socket.receive_json()['type'] == 'error'
        socket.send_json({'cmd': 'pause', 'session_id': 'missing'})
        assert socket.receive_json()['type'] == 'error'
