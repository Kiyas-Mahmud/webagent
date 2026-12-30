"""Live browser worker for the WebFARM Browser: the research ``web_worker`` contract on any website.

Same IPC operations and return shapes as ``web_agent.eval.task2.web_worker`` (reset, observe,
score, facts, close), so the unchanged research loop ``live.episode()`` drives it. Differences:
- it attaches over CDP to the server's live Chromium (``cdp.BrowserHost``: one browser, persistent
  profile, shown live in the UI) instead of launching one, and never closes it;
- ``reset`` opens the start URL it is given, or stays on the page the user is on; no domain restriction;
- ``score`` never ends an episode: there is no hidden completion rule on the open web. The runner's
  supervisor (``supervisor.py``) decides completion from the page itself (``info``/``snapshot`` ops);
- observations wait for DOM ready + at most 3 s for 'load' (research: 'load' up to 15 s).

Runs in the Playwright environment of the research browser worker (``campaign.BROWSER_PYTHON``).
"""
import hashlib
import json
from pathlib import Path
import sys
import traceback
from urllib.parse import urlparse

from web_agent.eval.task2.web_worker import clamp_rounding, page_facts, screenshot

VIEWPORT = {'width': 1280, 'height': 720}      # the screenshot size P1 was trained and evaluated on


def settle(page, quiet_ms=3000):
    """DOM ready, then up to ``quiet_ms`` for 'load' (research: 'load' up to 15 s per observation).

    Slow third-party resources (ads, analytics) held every observation up to the cap on some sites;
    the page the agent needs is rendered by then. True if 'load' fired in time."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    try:
        page.wait_for_load_state('domcontentloaded', timeout=10000)
        page.wait_for_load_state('load', timeout=quiet_ms)
        return True
    except PlaywrightTimeout:
        return False


def safe_title(page):
    try:
        return page.title()
    except Exception:
        return ''


def png_base64(page):
    import base64
    try:
        return base64.b64encode(page.screenshot(type='png', timeout=5000)).decode()
    except Exception:
        session = page.context.new_cdp_session(page)
        try:
            return session.send('Page.captureScreenshot', {'format': 'png'})['data']
        finally:
            session.detach()


def main():
    from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout
    from web_agent.benchmarks.miniwob_controls import CONTROL_JAVASCRIPT, bind_controls
    playwright = sync_playwright().start()
    browser = context = None
    goal = image_root = None
    sequence = 0

    def page():
        # Browser Use may open a new tab; the newest open page is the one it works on.
        pages = [p for p in context.pages if not p.is_closed()]
        return pages[-1] if pages else context.new_page()

    for line in sys.stdin:
        try:
            request = json.loads(line)
            op = request['op']
            if op == 'reset':
                # The server's live Chromium (cdp.BrowserHost): attach, never launch or close it.
                cdp_url = request['cdp_url']
                if browser is None or not browser.is_connected():
                    browser = playwright.chromium.connect_over_cdp(cdp_url)
                context = browser.contexts[0]
                goal, start_url = request['goal'], request.get('start_url')
                image_root = Path(request['image_root'])
                (image_root/'images').mkdir(parents=True, exist_ok=False)
                start = page()
                if start_url:
                    try:
                        start.goto(start_url, wait_until='domcontentloaded', timeout=30000)
                    except PlaywrightTimeout:
                        pass            # some sites never finish; work with what rendered
                    settle(start)
                # else: continue on the page the user is on
                sequence = 0
                host = (urlparse(start.url).hostname or '').removeprefix('www.')
                value = {'goal': goal, 'url': start.url, 'cdp_url': cdp_url,
                         'image_root': str(image_root), 'viewport': VIEWPORT, 'allowed_domains': None,
                         'website_domain': host, 'task_id': 'live.'+request['episode_id']}
            elif op == 'observe':
                current = page()
                notes = {}
                if not settle(current):
                    notes['load_timeout'] = True
                path = image_root/'images'/f'{sequence:04d}.png'
                screenshot(current, path)
                observation_id = f'o{sequence}'
                try:
                    controls = bind_controls(clamp_rounding(current.evaluate(CONTROL_JAVASCRIPT)), observation_id)
                except ValueError as exc:
                    controls, notes['controls_error'] = [], str(exc)
                value = {'episode_id': request['episode_id'], 'observation_id': observation_id, 'sequence': sequence,
                         'image': str(path.relative_to(image_root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                         'controls': controls, 'url': current.url, **notes}
                sequence += 1
            elif op == 'score':
                value = {'terminated': False, 'raw_reward': 0.0, 'binary_reward': 0.0, 'invalid_url': False,
                         'url': page().url}
            elif op == 'info':
                current = page()
                value = {'url': current.url, 'title': safe_title(current)}
            elif op == 'snapshot':
                # the supervisor's completion check: the page as the actor sees it, without a sequence number
                current = page()
                settle(current)
                value = {'url': current.url, 'title': safe_title(current), 'png': png_base64(current)}
            elif op == 'facts':
                value = page_facts(page(), request['goal'])
            elif op == 'close':
                value = {}              # the live browser stays open for the user
            else:
                raise ValueError('Unknown live browser operation')
            print('TASK2:'+json.dumps({'ok': True, 'value': value}), flush=True)
        except Exception as exc:
            print('TASK2:'+json.dumps({'ok': False, 'error': str(exc), 'traceback': traceback.format_exc()}), flush=True)
    playwright.stop()


if __name__ == '__main__':
    main()
