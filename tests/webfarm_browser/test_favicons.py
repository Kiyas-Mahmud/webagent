import asyncio

from fastapi.testclient import TestClient
import pytest

from webfarm_browser.favicons import FaviconCache, icon_candidates, is_public, normalise_host
from webfarm_browser.server import create_app


def test_hostnames_only():
    assert normalise_host('EN.Wikipedia.org.') == 'en.wikipedia.org'
    for bad in ('localhost', '127.0.0.1', '10.0.0.1', 'evil.com/../x', 'a b.com', '', 'http://x.com', '[::1]'):
        with pytest.raises(ValueError):
            normalise_host(bad)


def test_private_addresses_are_not_public(monkeypatch):
    import socket
    answers = {'inside.example': ['10.1.2.3'], 'mixed.example': ['93.184.216.34', '127.0.0.1'],
               'outside.example': ['93.184.216.34']}
    monkeypatch.setattr(socket, 'getaddrinfo', lambda host, *a, **k: [(0, 0, 0, '', (ip, 443)) for ip in answers[host]])
    assert not is_public('inside.example')
    assert not is_public('mixed.example')
    assert is_public('outside.example')


def test_icon_links_ranked_and_resolved():
    html = ('<head><link rel="apple-touch-icon" href="/touch.png">'
            '<link rel="icon" sizes="16x16" href="/f16.png"><link rel="icon" sizes="32x32" href="/f32.png">'
            '<link rel="icon" type="image/svg+xml" href="icon.svg"><link rel="icon" href="data:image/png;base64,AA"></head>')
    assert icon_candidates(html, 'https://site.example/a/') == [
        'https://site.example/a/icon.svg', 'https://site.example/f32.png', 'https://site.example/f16.png',
        'https://site.example/touch.png']


def test_cache_stores_hits_and_misses(tmp_path):
    calls = []

    async def fetch(host):
        calls.append(host)
        return (b'PNGDATA', 'image/png') if host == 'has.example' else None

    async def scenario():
        cache = FaviconCache(tmp_path, fetch=fetch)
        assert await cache.get('Has.Example') == (b'PNGDATA', 'image/png')
        assert await cache.get('has.example') == (b'PNGDATA', 'image/png')
        assert await cache.get('none.example') is None
        assert await cache.get('none.example') is None
        assert calls == ['has.example', 'none.example']          # each host fetched once
    asyncio.run(scenario())


def test_endpoint(tmp_path):
    async def fetch(host):
        return (b'<svg/>', 'image/svg+xml') if host == 'has.example' else None
    app = create_app(home=tmp_path, token='t', replay_roots=[tmp_path], ui_dir=None, favicon_fetch=fetch)
    with TestClient(app) as client:
        assert client.get('/api/favicon', params={'host': 'has.example'}).status_code == 401
        ok = client.get('/api/favicon', params={'host': 'has.example', 'token': 't'})
        assert ok.status_code == 200 and ok.headers['content-type'].startswith('image/svg+xml') and ok.content == b'<svg/>'
        assert client.get('/api/favicon', params={'host': 'none.example', 'token': 't'}).status_code == 404
        assert client.get('/api/favicon', params={'host': '127.0.0.1', 'token': 't'}).status_code == 400
