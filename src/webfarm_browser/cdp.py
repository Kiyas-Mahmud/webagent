"""The live browser: one Chromium for the server's lifetime, streamed to the UI and usable from it.

The server launches Chromium once (persistent profile, so logins survive), watches its tabs over
the Chrome DevTools Protocol, streams the active tab with ``Page.startScreencast`` (JPEG frames,
sent to the UI as binary WebSocket messages) and forwards the user's mouse, wheel, keyboard and
navigation as ``Input.*`` / ``Page.*`` commands. The agent drives the same browser: the live runner
connects to ``cdp_url`` instead of launching its own.

Only one tab is shown: the newest open page, the same rule the research browser worker uses for
the page the agent works on.
"""
import asyncio
import base64
import itertools
import json
from pathlib import Path
import re
import socket
from urllib.parse import quote_plus

CHROME = '/home/aiub/kiyas/table2-inputs/miniwob-browsers/chromium-1117/chrome-linux/chrome'
# Headless Chromium announces itself as "HeadlessChrome"; several sites refuse that (research note).
USER_AGENT = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
VIEWPORT = (1280, 720)          # the screenshot size P1 was trained and evaluated on
SEARCH_URL = 'https://www.bing.com/search?q='
_DOMAIN = re.compile(r'^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?::\d+)?(?:[/?#]\S*)?$', re.I)

# key -> (Windows virtual key code, text it types)
SPECIAL_KEYS = {
    'Enter': (13, '\r'), 'Backspace': (8, None), 'Tab': (9, None), 'Escape': (27, None), ' ': (32, ' '),
    'ArrowLeft': (37, None), 'ArrowUp': (38, None), 'ArrowRight': (39, None), 'ArrowDown': (40, None),
    'Delete': (46, None), 'Home': (36, None), 'End': (35, None), 'PageUp': (33, None), 'PageDown': (34, None),
}
MOUSE_TYPES = {'mousePressed', 'mouseReleased', 'mouseMoved'}
MOUSE_BUTTONS = {'none', 'left', 'middle', 'right'}


class CdpError(RuntimeError):
    pass


def address_to_url(text, search=SEARCH_URL):
    """What the address bar opens: a web address as typed, anything else as a search.
    Only http(s): no file:, javascript:, chrome: or data: from the address bar."""
    text = (text or '').strip()
    if not text:
        raise ValueError('Empty address')
    lower = text.lower()
    if lower.startswith(('http://', 'https://')):
        return text
    if ':' in lower.split('/')[0] and not re.match(r'^[^/:]+:\d+', lower):
        return search + quote_plus(text)            # "javascript:…", "file:…" become searches
    if ' ' not in text and _DOMAIN.match(text):
        return 'https://' + text
    return search + quote_plus(text)


def key_events(event):
    """CDP ``Input.dispatchKeyEvent`` parameters (down, up) for one key press from the UI."""
    key = str(event.get('key') or '')
    code = str(event.get('code') or '')
    modifiers = int(event.get('modifiers') or 0) & 15         # Alt 1, Ctrl 2, Meta 4, Shift 8
    if key in SPECIAL_KEYS:
        vk, text = SPECIAL_KEYS[key]
    elif len(key) == 1:
        vk, text = (ord(key.upper()) if key.isascii() and key.isalnum() else 0), key
    else:
        return []                                             # lone Shift, Control, F-keys, …
    if modifiers & (2 | 4):
        text = None                                           # shortcuts type nothing
    common = {'key': key, 'code': code, 'windowsVirtualKeyCode': vk, 'nativeVirtualKeyCode': vk, 'modifiers': modifiers}
    down = dict(common, type='keyDown' if text else 'rawKeyDown')
    if text:
        down.update(text=text, unmodifiedText=text)
    return [down, dict(common, type='keyUp')]


class Cdp:
    """Minimal CDP client over one browser-level WebSocket (flattened sessions)."""

    def __init__(self, ws):
        self.ws, self.ids, self.pending, self.handlers = ws, itertools.count(1), {}, {}
        self.reader = asyncio.create_task(self._read())

    @classmethod
    async def open(cls, url):
        from websockets.asyncio.client import connect
        return cls(await connect(url, max_size=None, ping_interval=None))

    def on(self, method, handler):
        self.handlers.setdefault(method, []).append(handler)

    async def send(self, method, params=None, session=None, timeout=30):
        message_id = next(self.ids)
        message = {'id': message_id, 'method': method, 'params': params or {}}
        if session:
            message['sessionId'] = session
        future = asyncio.get_running_loop().create_future()
        self.pending[message_id] = future
        try:
            await self.ws.send(json.dumps(message))
            return await asyncio.wait_for(future, timeout)
        finally:
            self.pending.pop(message_id, None)

    async def _read(self):
        try:
            async for raw in self.ws:
                message = json.loads(raw)
                if 'id' in message:
                    future = self.pending.get(message['id'])
                    if future is not None and not future.done():
                        if 'error' in message:
                            future.set_exception(CdpError(message['error'].get('message', 'CDP error')))
                        else:
                            future.set_result(message.get('result', {}))
                    continue
                for handler in self.handlers.get(message.get('method'), []):
                    try:
                        handler(message.get('params', {}), message.get('sessionId'))
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(CdpError('DevTools connection closed'))

    async def close(self):
        self.reader.cancel()
        await self.ws.close()


class BrowserHost:
    def __init__(self, profile, chrome=CHROME, viewport=VIEWPORT, log=None):
        self.profile, self.chrome, self.viewport = Path(profile), chrome, viewport
        self.log = Path(log) if log else None
        self.process = self.cdp = None
        self.port = None
        self.state, self.error = 'off', None
        self.pages = {}                      # targetId -> targetInfo, in creation order
        self.target = self.session = None
        self.url, self.title = '', ''
        self.size = viewport
        self.user_size = None                # the UI panel's size while the user browses
        self.pinned = False                  # True while the agent drives: viewport = self.viewport
        self.frame = None                    # latest JPEG
        self.frame_listeners, self.meta_listeners = set(), set()
        self.casting = False
        self._lock = asyncio.Lock()
        self._cast_lock = asyncio.Lock()
        self._last_frame = 0.0
        self._refresh_at = 0.0
        self._trailing = None
        self._ticker = None

    # -- lifecycle ---------------------------------------------------------------------------
    @property
    def cdp_url(self):
        return f'http://127.0.0.1:{self.port}' if self.port else None

    @property
    def on_web_page(self):
        return self.url.startswith(('http://', 'https://'))

    async def start(self):
        if self.process is not None:
            return
        if not Path(self.chrome).exists():
            self.state, self.error = 'unavailable', f'Chromium not found: {self.chrome}'
            return
        self.profile.mkdir(parents=True, exist_ok=True)
        self.profile.chmod(0o700)
        for lock in ('SingletonLock', 'SingletonSocket', 'SingletonCookie'):   # left by a killed run
            (self.profile/lock).unlink(missing_ok=True)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        width, height = self.viewport
        args = [self.chrome, '--headless=new', '--no-sandbox', f'--remote-debugging-port={self.port}',
                '--remote-debugging-address=127.0.0.1', f'--user-data-dir={self.profile}',
                f'--window-size={width},{height}', f'--user-agent={USER_AGENT}', '--no-first-run',
                '--no-default-browser-check', '--lang=en-US', '--disable-features=Translate', 'about:blank']
        log = open(self.log, 'ab') if self.log else asyncio.subprocess.DEVNULL
        self.process = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.DEVNULL, stderr=log)
        self.state = 'starting'
        try:
            import httpx
            info = None
            async with httpx.AsyncClient() as client:
                for _ in range(150):
                    try:
                        info = (await client.get(f'{self.cdp_url}/json/version', timeout=1)).json()
                        break
                    except Exception:
                        await asyncio.sleep(0.1)
            if info is None:
                raise CdpError('Chromium did not open its DevTools port')
            self.cdp = await Cdp.open(info['webSocketDebuggerUrl'])
            self.cdp.on('Target.targetCreated', self._created)
            self.cdp.on('Target.targetInfoChanged', self._changed)
            self.cdp.on('Target.targetDestroyed', self._destroyed)
            self.cdp.on('Page.screencastFrame', self._frame)
            for event in ('Page.loadEventFired', 'Page.domContentEventFired', 'Page.frameNavigated',
                          'Page.navigatedWithinDocument'):
                self.cdp.on(event, self._page_event)
            await self.cdp.send('Target.setDiscoverTargets', {'discover': True})
            for info in (await self.cdp.send('Target.getTargets'))['targetInfos']:
                if self._is_page(info):
                    self.pages.setdefault(info['targetId'], info)
            await self._follow_newest()
            self.state = 'ready'
            self._notify()
            self._ticker = asyncio.create_task(self._tick())
        except Exception as exc:
            self.state, self.error = 'failed', str(exc)
            await self.close()

    async def _tick(self):
        """Once a second while watched: re-read the title (scripts change it without events) and, if
        no screencast frame came for 2 s, capture the tab directly so the view is never stale."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(1)
            if self.frame_listeners or self.meta_listeners:
                await self._refresh(force=True)
            if self.frame_listeners and self.session and loop.time() - self._last_frame > 2:
                await self._sync_cast()
                try:
                    shot = await self.cdp.send('Page.captureScreenshot', {'format': 'jpeg', 'quality': 70},
                                               session=self.session, timeout=5)
                    self.frame = base64.b64decode(shot['data'])
                    self._last_frame = loop.time()
                    self._push(self.frame)
                except (CdpError, asyncio.TimeoutError, KeyError):
                    pass

    async def close(self):
        if self._ticker is not None:
            self._ticker.cancel()
            self._ticker = None
        if self.cdp is not None:
            try:
                await self.cdp.close()
            except Exception:
                pass
            self.cdp = None
        if self.process is not None and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=5)
            except asyncio.TimeoutError:
                self.process.kill()
        self.process = None
        if self.state == 'ready':
            self.state = 'off'

    # -- tabs --------------------------------------------------------------------------------
    @staticmethod
    def _is_page(info):
        return info.get('type') == 'page' and not info.get('url', '').startswith(('devtools://', 'chrome-extension://'))

    def _created(self, params, _session):
        info = params['targetInfo']
        if self._is_page(info):
            self.pages[info['targetId']] = info
            asyncio.get_running_loop().create_task(self._follow_newest())

    def _changed(self, params, _session):
        info = params['targetInfo']
        if info['targetId'] in self.pages:
            self.pages[info['targetId']] = info
            if info['targetId'] == self.target:
                self.url, self.title = info.get('url', ''), info.get('title', '')
                self._notify()

    def _destroyed(self, params, _session):
        if self.pages.pop(params['targetId'], None) is not None and params['targetId'] == self.target:
            self.target = self.session = None
            asyncio.get_running_loop().create_task(self._follow_newest())

    async def _follow_newest(self):
        async with self._lock:
            if self.cdp is None:
                return
            if not self.pages:
                await self.cdp.send('Target.createTarget', {'url': 'about:blank'})
                return                                   # targetCreated brings us back here
            newest = list(self.pages)[-1]
            if newest == self.target:
                return
            if self.session and self.casting:
                try:
                    await self.cdp.send('Page.stopScreencast', session=self.session, timeout=5)
                except CdpError:
                    pass
            result = await self.cdp.send('Target.attachToTarget', {'targetId': newest, 'flatten': True})
            self.target, self.session = newest, result['sessionId']
            info = self.pages.get(newest, {})
            self.url, self.title = info.get('url', ''), info.get('title', '')
            await self.cdp.send('Page.enable', session=self.session)
            await self._apply_size()
            self.casting = False
            await self._sync_cast()
            self._notify()

    def _page_event(self, _params, session):
        if session == self.session:
            asyncio.get_running_loop().create_task(self._refresh(force=True))

    async def _refresh(self, force=False):
        """Re-read the tab's URL and title (Chrome's tab events can miss later title changes)."""
        loop = asyncio.get_running_loop()
        if not force and loop.time() < self._refresh_at:
            if self._trailing is None:          # don't lose the last change inside the window
                self._trailing = loop.call_at(self._refresh_at, lambda: loop.create_task(self._refresh(force=True)))
            return
        self._trailing = None
        self._refresh_at = loop.time() + 0.5
        if self.cdp is None or self.target is None:
            return
        try:
            info = (await self.cdp.send('Target.getTargetInfo', {'targetId': self.target}, timeout=5))['targetInfo']
        except (CdpError, asyncio.TimeoutError):
            return
        if info['targetId'] == self.target and (info.get('url', ''), info.get('title', '')) != (self.url, self.title):
            self.url, self.title = info.get('url', ''), info.get('title', '')
            self._notify()

    # -- viewport ----------------------------------------------------------------------------
    def _wanted_size(self):
        return self.viewport if self.pinned or self.user_size is None else self.user_size

    async def _apply_size(self):
        """Set the tab's viewport explicitly (headless Chromium's own is smaller than its window)."""
        if self.cdp is None or self.session is None:
            return
        width, height = self._wanted_size()
        try:
            await self.cdp.send('Emulation.setDeviceMetricsOverride', {'width': width, 'height': height,
                                'deviceScaleFactor': 1, 'mobile': False}, session=self.session)
        except CdpError:
            pass

    async def set_user_size(self, width, height):
        """The UI panel's size: the page fills it like a normal browser (ignored while the agent drives)."""
        self.user_size = (max(480, min(int(width), 2560)), max(320, min(int(height), 1600)))
        if not self.pinned:
            await self._apply_size()

    async def pin(self, on):
        """While WARD drives, the viewport is the size P1 was trained and evaluated on (1280x720)."""
        self.pinned = on
        await self._apply_size()

    # -- screen ------------------------------------------------------------------------------
    async def _sync_cast(self):
        """Stream exactly while someone watches. Serialised: a viewer leaving and another arriving at
        once (page switch in the UI) must not leave the stream off."""
        async with self._cast_lock:
            await self._cast(bool(self.frame_listeners))

    async def _cast(self, on):
        if self.cdp is None or self.session is None or on == self.casting:
            return
        try:
            if on:
                await self.cdp.send('Page.startScreencast', {'format': 'jpeg', 'quality': 70, 'maxWidth': 2560,
                                                             'maxHeight': 1600, 'everyNthFrame': 1},
                                    session=self.session)
            else:
                await self.cdp.send('Page.stopScreencast', session=self.session)
            self.casting = on
        except CdpError:
            pass

    def _frame(self, params, session):
        loop = asyncio.get_running_loop()
        loop.create_task(self._ack(params['sessionId'], session))
        if session != self.session:
            return
        meta = params.get('metadata') or {}
        size = (round(meta.get('deviceWidth') or self.size[0]), round(meta.get('deviceHeight') or self.size[1]))
        if size != self.size:
            self.size = size
            self._notify()
        self.frame = base64.b64decode(params['data'])
        self._last_frame = loop.time()
        loop.create_task(self._refresh())              # a repaint may come with a new title
        self._push(self.frame)

    def _push(self, frame):
        for queue in list(self.frame_listeners):
            while not queue.empty():
                queue.get_nowait()                   # keep only the newest frame per viewer
            queue.put_nowait(frame)

    async def _ack(self, frame_session, session):
        try:
            await self.cdp.send('Page.screencastFrameAck', {'sessionId': frame_session}, session=session, timeout=5)
        except (CdpError, asyncio.TimeoutError, AttributeError):
            pass

    def subscribe_frames(self):
        queue = asyncio.Queue(maxsize=1)
        if self.frame is not None:
            queue.put_nowait(self.frame)
        self.frame_listeners.add(queue)
        asyncio.get_running_loop().create_task(self._sync_cast())
        return queue

    def unsubscribe_frames(self, queue):
        self.frame_listeners.discard(queue)
        asyncio.get_running_loop().create_task(self._sync_cast())

    def state_event(self):
        return {'type': 'browser', 'state': self.state, 'url': self.url, 'title': self.title,
                'width': self.size[0], 'height': self.size[1]}

    def subscribe_meta(self):
        queue = asyncio.Queue()
        queue.put_nowait(self.state_event())
        self.meta_listeners.add(queue)
        return queue

    def unsubscribe_meta(self, queue):
        self.meta_listeners.discard(queue)

    def _notify(self):
        event = self.state_event()
        for queue in list(self.meta_listeners):
            queue.put_nowait(event)

    # -- the user's hands --------------------------------------------------------------------
    async def input(self, event):
        if self.cdp is None or self.session is None:
            raise CdpError('The browser is not ready')
        kind = event.get('kind')
        width, height = self.size
        clamp = lambda value, top: max(0.0, min(float(value), float(top)))
        if kind == 'mouse':
            kind_type = event.get('type')
            if kind_type not in MOUSE_TYPES:
                raise ValueError('Unknown mouse event')
            button = event.get('button', 'left')
            await self.cdp.send('Input.dispatchMouseEvent', {
                'type': kind_type, 'x': clamp(event.get('x', 0), width), 'y': clamp(event.get('y', 0), height),
                'button': button if button in MOUSE_BUTTONS else 'left',
                'clickCount': max(0, min(int(event.get('clickCount') or 1), 3)),
                'modifiers': int(event.get('modifiers') or 0) & 15}, session=self.session)
        elif kind == 'wheel':
            await self.cdp.send('Input.dispatchMouseEvent', {
                'type': 'mouseWheel', 'x': clamp(event.get('x', 0), width), 'y': clamp(event.get('y', 0), height),
                'deltaX': float(event.get('deltaX') or 0), 'deltaY': float(event.get('deltaY') or 0)},
                session=self.session)
        elif kind == 'key':
            for params in key_events(event):
                await self.cdp.send('Input.dispatchKeyEvent', params, session=self.session)
        elif kind == 'text':
            await self.cdp.send('Input.insertText', {'text': str(event.get('text') or '')[:10000]}, session=self.session)
        else:
            raise ValueError('Unknown input event')

    async def navigate(self, address):
        if self.session is None:
            raise CdpError('The browser is not ready')
        await self.cdp.send('Page.navigate', {'url': address_to_url(address)}, session=self.session)

    async def go(self, delta):
        history = await self.cdp.send('Page.getNavigationHistory', session=self.session)
        index = history['currentIndex'] + delta
        if 0 <= index < len(history['entries']):
            await self.cdp.send('Page.navigateToHistoryEntry', {'entryId': history['entries'][index]['id']},
                                session=self.session)

    async def reload(self):
        await self.cdp.send('Page.reload', session=self.session)
