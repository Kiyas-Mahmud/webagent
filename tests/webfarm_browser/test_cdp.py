import asyncio
import functools
import http.server
from pathlib import Path
import threading

import pytest

from webfarm_browser.cdp import CHROME, BrowserHost, address_to_url, key_events


def test_address_bar_rules():
    assert address_to_url('https://epa.gov/climate') == 'https://epa.gov/climate'
    assert address_to_url('en.wikipedia.org/wiki/Alan_Turing') == 'https://en.wikipedia.org/wiki/Alan_Turing'
    assert address_to_url('alan turing').startswith('https://www.bing.com/search?q=alan+turing')
    for unsafe in ('javascript:alert(1)', 'file:///etc/passwd', 'chrome://settings', 'data:text/html,hi'):
        assert address_to_url(unsafe).startswith('https://www.bing.com/search?q=')
    with pytest.raises(ValueError):
        address_to_url('   ')


def test_key_events():
    down, up = key_events({'key': 'a', 'code': 'KeyA'})
    assert down['type'] == 'keyDown' and down['text'] == 'a' and down['windowsVirtualKeyCode'] == 65 and up['type'] == 'keyUp'
    enter, _ = key_events({'key': 'Enter', 'code': 'Enter'})
    assert enter['text'] == '\r' and enter['windowsVirtualKeyCode'] == 13
    back, _ = key_events({'key': 'Backspace'})
    assert back['type'] == 'rawKeyDown' and 'text' not in back
    ctrl_a, _ = key_events({'key': 'a', 'modifiers': 2})
    assert ctrl_a['type'] == 'rawKeyDown' and 'text' not in ctrl_a
    assert key_events({'key': 'Shift'}) == []


PAGE = b"""<!doctype html><html><head><title>start</title></head><body style="margin:0">
<input id="field" style="position:absolute;left:10px;top:10px;width:300px;height:30px">
<button id="go" style="position:absolute;left:10px;top:60px;width:120px;height:40px"
  onclick="document.title='clicked:'+document.getElementById('field').value">Go</button>
<a id="next" href="/two.html" style="position:absolute;left:10px;top:120px">next</a></body></html>"""


@pytest.fixture()
def site(tmp_path):
    (tmp_path/'index.html').write_bytes(PAGE)
    (tmp_path/'two.html').write_bytes(b'<!doctype html><title>two</title><p>second page</p>')
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}'
    server.shutdown()


@pytest.mark.skipif(not Path(CHROME).exists(), reason='Chromium not available')
def test_live_browser_streams_and_takes_input(tmp_path, site):
    async def wait_for(predicate, timeout=15):
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while loop.time() < end:
            if predicate():
                return True
            await asyncio.sleep(0.1)
        return False

    async def scenario():
        host = BrowserHost(tmp_path/'profile', log=tmp_path/'chromium.log')
        await host.start()
        try:
            assert host.state == 'ready', host.error
            frames = host.subscribe_frames()
            await host.navigate(site + '/index.html')
            assert await wait_for(lambda: host.title == 'start')
            frame = await asyncio.wait_for(frames.get(), timeout=15)
            assert frame[:2] == b'\xff\xd8'                       # a JPEG of the live page
            size = await host.cdp.send('Runtime.evaluate', {'expression': '[innerWidth, innerHeight]',
                                                             'returnByValue': True}, session=host.session)
            assert size['result']['value'] == [1280, 720]
            # the user's hands: click the field, type, click the button
            for kind in ('mousePressed', 'mouseReleased'):
                await host.input({'kind': 'mouse', 'type': kind, 'x': 50, 'y': 25, 'button': 'left', 'clickCount': 1})
            for key in 'hi':
                await host.input({'kind': 'key', 'key': key, 'code': f'Key{key.upper()}'})
            await host.input({'kind': 'text', 'text': ' there'})
            for kind in ('mousePressed', 'mouseReleased'):
                await host.input({'kind': 'mouse', 'type': kind, 'x': 60, 'y': 80, 'button': 'left', 'clickCount': 1})
            assert await wait_for(lambda: host.title == 'clicked:hi there'), host.title
            # the user's panel size while browsing; 1280x720 while the agent drives
            await host.set_user_size(1000, 600)
            size = await host.cdp.send('Runtime.evaluate', {'expression': '[innerWidth, innerHeight]',
                                                             'returnByValue': True}, session=host.session)
            assert size['result']['value'] == [1000, 600]
            await host.pin(True)
            size = await host.cdp.send('Runtime.evaluate', {'expression': '[innerWidth, innerHeight]',
                                                             'returnByValue': True}, session=host.session)
            assert size['result']['value'] == [1280, 720]
            await host.set_user_size(900, 500)                    # ignored while pinned
            await host.pin(False)
            size = await host.cdp.send('Runtime.evaluate', {'expression': '[innerWidth, innerHeight]',
                                                             'returnByValue': True}, session=host.session)
            assert size['result']['value'] == [900, 500]
            # a viewer leaving and another arriving at once (UI page switch) keeps the stream on
            host.unsubscribe_frames(frames)
            frames = host.subscribe_frames()
            await asyncio.sleep(0.5)
            assert host.casting
            while not frames.empty():
                frames.get_nowait()
            await host.cdp.send('Runtime.evaluate', {'expression': "document.body.style.background='#ccc'"},
                                session=host.session)
            assert (await asyncio.wait_for(frames.get(), timeout=5))[:2] == b'\xff\xd8'
            # a link, then Back
            for kind in ('mousePressed', 'mouseReleased'):
                await host.input({'kind': 'mouse', 'type': kind, 'x': 18, 'y': 128, 'button': 'left', 'clickCount': 1})
            assert await wait_for(lambda: host.url.endswith('/two.html'))
            await host.go(-1)
            assert await wait_for(lambda: host.url.endswith('/index.html'))
            host.unsubscribe_frames(frames)
        finally:
            await host.close()
        assert host.process is None
    asyncio.run(scenario())
