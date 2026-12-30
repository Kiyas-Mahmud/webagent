"""FastAPI server: REST under /api, events over /ws (plan §6): replay and live sessions."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import secrets
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from webfarm_browser.events import EventBus
from webfarm_browser.favicons import FaviconCache, fetch_favicon
from webfarm_browser.cdp import BrowserHost, CdpError
from webfarm_browser.live import DEFAULT_START_URL, LiveError, LiveRunner, LiveSession, start_url_for
from webfarm_browser.replay import ReplayError, ReplaySession, build_timeline
from webfarm_browser.store import Store

REPO = Path(__file__).resolve().parents[2]
DEFAULT_REPLAY_ROOTS = (REPO/'.task2-assets'/'comparison',)


class ReplayRequest(BaseModel):
    episode_dir: str
    speed: float = Field(default=1.0, gt=0, le=1000)


class SessionManager:
    def __init__(self, store, replay_roots, live_runner=None, browser=None):
        self.store = store
        self.replay_roots = [Path(r).resolve() for r in replay_roots]
        self.buses, self.runners = {}, {}
        self.live = live_runner
        self.browser = browser

    def agent_driving(self):
        return any(isinstance(r, LiveSession) and not r.done for r in self.runners.values())

    def start_live(self, goal, start_url=None):
        goal = (goal or '').strip()
        if not goal:
            raise LiveError('Type a task first')
        if self.live is None or self.live.state != 'ready':
            raise LiveError('WARD is still loading' if self.live and self.live.state == 'loading'
                            else 'The live agent is not available')
        if self.agent_driving():
            raise LiveError('WARD is already working on a task. Stop it first.')
        if self.browser is None or self.browser.state != 'ready':
            raise LiveError('The browser is not ready')
        # A site named in the task; else the page the user is on; else a search engine's home page.
        start_url = start_url or start_url_for(goal, default=None) or \
            (None if self.browser.on_web_page else DEFAULT_START_URL)
        shown = start_url or self.browser.url
        session_id = self.store.create_session({'title': goal, 'goal': goal, 'site': urlparse(shown).hostname,
                                                'mode': 'live', 'source': None, 'start_url': shown})
        session_dir = self.store.session_dir(session_id)
        self.store.set_frames_dir(session_id, session_dir/'browser'/'images')
        bus = EventBus(session_id, sink=self.store.append_event)
        runner = LiveSession(self.live, bus, session_dir, goal, start_url, cdp_url=self.browser.cdp_url,
                             current_url=self.browser.url, browser=self.browser)
        self.buses[session_id], self.runners[session_id] = bus, runner
        runner.start()
        return session_id

    def _allowed(self, path):
        return any(path == root or root in path.parents for root in self.replay_roots)

    def start_replay(self, episode_dir, speed):
        path = Path(episode_dir).resolve()
        if not self._allowed(path):
            raise ReplayError('Episode directory is outside the replay roots')
        meta, frames, events = build_timeline(path)
        session_id = self.store.create_session(meta, frames)
        bus = EventBus(session_id, sink=self.store.append_event)
        runner = ReplaySession(bus, events, speed=speed)
        self.buses[session_id], self.runners[session_id] = bus, runner
        runner.start()
        return session_id

    def episodes(self):
        """Replayable Browser Use episodes under the replay roots."""
        out = []
        for root in self.replay_roots:
            for result in sorted(root.glob('*/episodes/*/result.json')):
                directory = result.parent
                if any(directory.glob('seeact-*.json')) or not (directory/'started.json').exists():
                    continue
                data = json.loads(result.read_text())
                first = directory/'observation-0000.json'
                start_url = json.loads(first.read_text()).get('url') if first.exists() else None
                out.append({'episode_dir': str(directory), 'run': directory.parent.parent.name,
                            'episode_id': data['episode_id'], 'system': data['system'],
                            'goal': data['block']['goal'], 'completion': data['completion'],
                            'steps': data['agent_steps'], 'recovery_attempts': data.get('recovery_attempts', 0),
                            'start_url': start_url, 'site': urlparse(start_url).hostname if start_url else None})
        return out

    def control(self, session_id, command):
        runner = self.runners.get(session_id)
        if runner is None:
            raise KeyError(session_id)
        getattr(runner, command)()


DEFAULT_UI_DIR = REPO/'ui'/'.output'/'public'
DEFAULT_DEV_ORIGINS = ('http://localhost:3000', 'http://127.0.0.1:3000')


def create_app(*, home='~/.webfarm', token=None, replay_roots=DEFAULT_REPLAY_ROOTS, ui_dir=DEFAULT_UI_DIR,
               dev_origins=DEFAULT_DEV_ORIGINS, favicon_fetch=fetch_favicon, live=False):
    token = token or secrets.token_urlsafe(24)
    store = Store(home)
    runner = LiveRunner(store.home) if live else None
    browser = BrowserHost(store.home/'profile', log=store.home/'chromium.log') if live else None
    manager = SessionManager(store, replay_roots, runner, browser)
    favicons = FaviconCache(store.home/'favicons', fetch=favicon_fetch)

    @asynccontextmanager
    async def lifespan(_app):
        if browser is not None:
            await browser.start()     # the live browser is usable at once
        if runner is not None:
            await runner.start()      # models load in the background (~7 min); replay works meanwhile
        yield
        if runner is not None:
            await runner.close()
        if browser is not None:
            await browser.close()

    app = FastAPI(title='WebFARM Browser', version='0.1.0', lifespan=lifespan)
    app.state.token, app.state.store, app.state.manager = token, store, manager
    if dev_origins:
        # `nuxt dev` runs on its own port; production serves the UI from this origin.
        app.add_middleware(CORSMiddleware, allow_origins=list(dev_origins), allow_methods=['*'], allow_headers=['*'])

    def check(supplied):
        if not supplied or not secrets.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail='Missing or wrong token')

    def auth(request: Request):
        check(request.headers.get('x-webfarm-token') or request.query_params.get('token'))

    @app.get('/api/health')
    def health(request: Request):
        auth(request)
        state = runner.state if runner is not None else 'off'
        return {'status': 'ok', 'live': state == 'ready', 'live_state': state,
                'browser': browser.state if browser is not None else 'off',
                'live_error': runner.error if runner is not None else None,
                'max_steps': runner.max_steps if runner is not None else None,
                'replay': True, 'version': app.version}

    @app.get('/api/sessions')
    def sessions(request: Request, query: str | None = Query(default=None, max_length=200)):
        auth(request)
        return store.sessions(query)

    @app.get('/api/sessions/{session_id}/events')
    def session_events(session_id: str, request: Request):
        auth(request)
        try:
            return store.events(session_id)
        except KeyError:
            raise HTTPException(404, 'Unknown session')

    @app.get('/api/sessions/{session_id}/frames/{sequence}')
    def session_frame(session_id: str, sequence: int, request: Request):
        auth(request)
        try:
            path = store.frame_path(session_id, sequence)
        except KeyError:
            raise HTTPException(404, 'Unknown frame')
        return FileResponse(path, media_type='image/png')

    @app.get('/api/favicon')
    async def favicon(request: Request, host: str = Query(max_length=253)):
        auth(request)
        try:
            found = await favicons.get(host)
        except ValueError:
            raise HTTPException(400, 'Not a hostname')
        if found is None:
            raise HTTPException(404, 'No favicon')
        body, content_type = found
        return Response(body, media_type=content_type, headers={'Cache-Control': 'private, max-age=86400'})

    @app.get('/api/replay/episodes')
    def replay_episodes(request: Request):
        auth(request)
        return manager.episodes()

    @app.post('/api/replay')
    async def replay(body: ReplayRequest, request: Request):
        auth(request)
        try:
            return {'session_id': manager.start_replay(body.episode_dir, body.speed)}
        except ReplayError as exc:
            raise HTTPException(400, str(exc))

    @app.websocket('/ws')
    async def ws(socket: WebSocket):
        if not secrets.compare_digest(socket.query_params.get('token') or '', token):
            await socket.close(code=4401)
            return
        await socket.accept()
        forwarders = {}   # session_id -> (bus, queue, task)
        screen = {}       # 'frames' / 'meta' -> (queue, task)
        sending = asyncio.Lock()

        async def send_json(value):
            async with sending:
                await socket.send_json(value)

        async def forward(queue):
            while True:
                await send_json(await queue.get())

        async def forward_frames(queue):
            while True:
                frame = await queue.get()
                async with sending:
                    await socket.send_bytes(frame)

        if browser is not None:
            meta = browser.subscribe_meta()
            screen['meta'] = (meta, asyncio.create_task(forward(meta)))

        try:
            await send_json({'type': 'hello', 'version': app.version,
                             'live': runner is not None and runner.state == 'ready'})
            while True:
                message = await socket.receive_json()
                cmd, session_id = message.get('cmd'), message.get('session_id')
                try:
                    if cmd == 'replay':
                        session_id = manager.start_replay(message['episode_dir'], float(message.get('speed', 1.0)))
                        cmd = 'subscribe'
                    elif cmd == 'start':
                        session_id = manager.start_live(message.get('goal'), message.get('start_url'))
                        cmd = 'subscribe'
                    if cmd == 'subscribe':
                        bus = manager.buses.get(session_id)
                        if bus is None:
                            raise KeyError(session_id)
                        if session_id not in forwarders:
                            queue = bus.subscribe()
                            forwarders[session_id] = (bus, queue, asyncio.create_task(forward(queue)))
                    elif cmd in ('pause', 'resume', 'stop'):
                        manager.control(session_id, cmd)
                    elif cmd == 'screen':
                        if browser is None:
                            raise ValueError('No live browser on this server')
                        if message.get('on') and 'frames' not in screen:
                            frames = browser.subscribe_frames()
                            screen['frames'] = (frames, asyncio.create_task(forward_frames(frames)))
                        elif not message.get('on') and 'frames' in screen:
                            frames, task = screen.pop('frames')
                            browser.unsubscribe_frames(frames)
                            task.cancel()
                    elif cmd == 'resize':
                        if browser is not None:
                            await browser.set_user_size(message.get('width', 1280), message.get('height', 720))
                    elif cmd in ('input', 'navigate', 'back', 'forward', 'reload'):
                        if browser is None:
                            raise ValueError('No live browser on this server')
                        if manager.agent_driving():
                            if cmd != 'input':        # silent for mouse moves; say it for clicks on the bar
                                raise ValueError('WARD is driving the browser. Stop it to take control.')
                            continue
                        if cmd == 'input':
                            await browser.input(message)
                        elif cmd == 'navigate':
                            await browser.navigate(message.get('address'))
                        elif cmd == 'reload':
                            await browser.reload()
                        else:
                            await browser.go(-1 if cmd == 'back' else 1)
                    else:
                        raise ValueError(f'Unknown or unavailable command: {cmd}')
                except (KeyError, ValueError, ReplayError, LiveError, CdpError) as exc:
                    await send_json({'type': 'error', 'session_id': session_id, 'message': str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            for bus, queue, task in forwarders.values():
                bus.unsubscribe(queue)
                task.cancel()
            if 'frames' in screen:
                browser.unsubscribe_frames(screen['frames'][0])
                screen['frames'][1].cancel()
            if 'meta' in screen:
                browser.unsubscribe_meta(screen['meta'][0])
                screen['meta'][1].cancel()

    ui_root = Path(ui_dir).resolve() if ui_dir else None
    if ui_root is not None and (ui_root/'index.html').exists():
        @app.get('/{path:path}', include_in_schema=False)
        def ui(path: str):
            # Static files of the generated Nuxt app; any other path is a client route (SPA fallback).
            if path.startswith('api/'):
                raise HTTPException(404)
            candidate = (ui_root/path).resolve()
            if path and ui_root in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
            fallback = ui_root/'200.html'
            return FileResponse(fallback if fallback.exists() else ui_root/'index.html')

    return app
