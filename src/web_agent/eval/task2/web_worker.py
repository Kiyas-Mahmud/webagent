"""Live real-website environment for the agent (same IPC contract as browser_worker).

Tasks come from configs/eval/task2/web_tasks_v3.json: sites taken from the
user's own dataset, rendered at the training screenshot size (1280x720).
Native Browser Use acts through CDP on this Chromium; this worker only resets,
observes and scores. The completion rule is never exposed to the agent.
"""
import hashlib
import json
from pathlib import Path
import socket
import sys
import traceback

CHROME = '/home/aiub/kiyas/table2-inputs/miniwob-browsers/chromium-1117/chrome-linux/chrome'
TASKS = Path(__file__).resolve().parents[4]/'configs/eval/task2/web_tasks_v3.json'
# Headless Chromium announces itself as "HeadlessChrome"; several dataset sites refuse that.
USER_AGENT = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'


def page_identity(url):
    """Lower-cased host without 'www.' plus path without trailing slash; query and fragment ignored."""
    from urllib.parse import urlsplit
    parts = urlsplit((url or '').lower())
    host = (parts.hostname or '')
    host = host[4:] if host.startswith('www.') else host
    return host + parts.path.rstrip('/')


def form_value(text):
    """One submitted form value: case and spaces ignored (Bible Gateway sends 'John 3' as 'John3'); numbers compared as numbers ('20,000' = '20000.0')."""
    text = ''.join(str(text).lower().split())
    try:
        return float(text.replace(',', '').strip('$% '))
    except ValueError:
        return text


def query_matches(expected, url):
    """Every expected form field is in the query string with its value; other fields are ignored."""
    from urllib.parse import urlsplit, parse_qs
    sent = parse_qs(urlsplit(url or '').query, keep_blank_values=True)
    return all([form_value(v) for v in sent.get(name, [])] == [form_value(value)] for name, value in expected.items())


def task_complete(success, url):
    """web-tasks-v2 rules. 'page': exact page; 'page_prefix': that page or a sub-path (list pages);
    'site': any page on that host. The v1 'url_contains' rule is kept for reproducing v1 runs.
    web-tasks-v3 adds 'query' next to 'page': the submitted form values the address must also carry."""
    page = page_identity(url)
    if 'query' in success:
        return page == success['page'] and query_matches(success['query'], url)
    if 'page' in success:
        return page == success['page']
    if 'page_prefix' in success:
        return page == success['page_prefix'] or page.startswith(success['page_prefix'] + '/')
    if 'site' in success:
        return page.split('/')[0] == success['site']
    if 'url_contains' in success:
        return success['url_contains'] in (url or '').lower()
    raise ValueError('Unknown success rule')


def clamp_rounding(snapshot, tolerance=1e-5):
    """The extractor rounds left/top and width/height separately to 6 decimals, so a
    control touching the page edge can end at 1.000001. Trim only that rounding
    overshoot; anything larger is left for bind_controls to reject."""
    for row in snapshot['controls']:
        x, y, w, h = row['target_bbox']
        if 1 < x+w <= 1+tolerance:w = round(1-x, 6)
        if 1 < y+h <= 1+tolerance:h = round(1-y, 6)
        row['target_bbox'] = [x, y, w, h]
    return snapshot


def screenshot(page, path, timeout=30000):
    """Viewport screenshot. Playwright waits for web fonts first; some sites (TED)
    never finish, so fall back to Chrome's own capture of the same viewport."""
    import base64
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    try:
        page.screenshot(path=str(path), timeout=timeout)
    except PlaywrightTimeout:
        session = page.context.new_cdp_session(page)
        try:
            data = session.send('Page.captureScreenshot', {'format': 'png'})['data']
        finally:
            session.detach()
        Path(path).write_bytes(base64.b64decode(data))


PAGE_FACTS_JAVASCRIPT = r"""
() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const shown = e => { const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const root = document.scrollingElement || document.documentElement;
  const links = [...document.querySelectorAll('a[href]')].map(a => ({
    text: clean(a.innerText || a.textContent || a.getAttribute('aria-label') || a.getAttribute('title')).slice(0, 80),
    href: a.href, visible: shown(a)})).filter(l => l.href.startsWith('http'));
  const searches = [...document.querySelectorAll('input, textarea')].filter(e =>
      /search|query|^q$/i.test([e.type, e.name, e.id, e.placeholder, e.getAttribute('aria-label'), e.getAttribute('role')].join(' ')))
    .map(e => ({label: clean(e.placeholder || e.getAttribute('aria-label') || e.title || e.name).slice(0, 60), visible: shown(e)}));
  let active = document.activeElement;
  while (active && active.shadowRoot && active.shadowRoot.activeElement) active = active.shadowRoot.activeElement;
  let field = null;
  if (active && /^(INPUT|TEXTAREA)$/.test(active.tagName)) {
    const form = active.form || active.closest('form');
    const submit = form ? form.querySelector('button[type=submit], input[type=submit], button:not([type])') : null;
    field = {label: clean(active.placeholder || active.getAttribute('aria-label') || active.title || active.name).slice(0, 60),
             value: (active.value || '').slice(0, 120), in_form: !!form,
             submit: submit ? clean(submit.innerText || submit.value || submit.getAttribute('aria-label')).slice(0, 40) || 'submit' : null};
  }
  return {scroll_y: Math.round(window.scrollY), viewport_h: window.innerHeight, page_h: root.scrollHeight,
          at_top: window.scrollY <= 2, at_bottom: window.scrollY + window.innerHeight >= root.scrollHeight - 2,
          links, searches, field};
}
"""
STOPWORDS = {'the', 'a', 'an', 'of', 'and', 'or', 'to', 'on', 'in', 'for', 'that', 'which', 'with', 'from', 'by',
             'you', 'your', 'is', 'are', 'all', 'need', 'it', 'its', 'at', 'as', 'be',
             'open', 'page', 'pages', 'about', 'lists', 'list', 'its', 'his', 'her', 'their', 'this', 'site', 'website',
             'ways', 'way', 'find', 'look', 'up', 'go', 'use', 'using', 'checking', 'check', 'navigate', 'view'}


def stem(word):
    if len(word) > 5 and word.endswith('ing'):
        word = word[:-3]
        return word[:-1] if len(word) > 2 and word[-1] == word[-2] else word
    if len(word) > 4 and word.endswith('ed'):
        return word[:-2]
    if len(word) > 3 and word.endswith('s') and not word.endswith('ss'):
        return word[:-1]
    return word


def tokens(text):
    import re
    return {stem(w) for w in re.findall(r'[a-z0-9]+', str(text).lower())}


def goal_links(goal, links, current_url, limit=3):
    """Links whose text or URL path share goal words, weighted by rarity on this page.

    Uses only the goal text the agent already sees and the page's own links;
    never the task's completion rule.
    """
    import math
    from urllib.parse import urlsplit
    # The site's own name (epa, gov, debian...) is in almost every link: no signal.
    site = tokens(urlsplit(current_url).hostname or '')
    wanted = {w for w in tokens(goal) if len(w) > 2 and w not in STOPWORDS and w not in site}
    here = current_url.split('#')[0].rstrip('/')
    seen, rows = set(), []
    for link in links:
        href = link['href'].split('#')[0]
        if href.rstrip('/') == here or href in seen:
            continue
        seen.add(href)
        parts = urlsplit(href)
        rows.append(dict(link, href=href, words=tokens(link['text']) | tokens(parts.path)))
    if not rows or not wanted:
        return []
    frequency = {w: sum(w in r['words'] for r in rows) for w in wanted}
    weight = {w: math.log((1 + len(rows)) / (1 + n)) for w, n in frequency.items()}
    scored = []
    for r in rows:
        score = sum(weight[w] for w in wanted & r['words'])
        if score > 0:
            scored.append((score, r))
    scored.sort(key=lambda x: -x[0])
    return [{'text': r['text'], 'href': r['href'], 'visible': r['visible'], 'score': round(s, 3)} for s, r in scored[:limit]]


def page_title(page):
    """Title of the page, or '' while it is navigating."""
    try:
        return ' '.join(page.title().split())[:160]
    except Exception:
        return ''


def page_facts(page, goal, ranking=None, known=(), exclude=(), allowed_domains=None):
    """`ranking='v4'` uses page_match and may add `known` pages from memory; default is the v3 ranking.

    It leaves out `exclude` (pages already found to be wrong in this episode) and links the
    agent's browser would refuse to open (`allowed_domains`: LinkedIn, GitHub, ...)."""
    raw = page.evaluate(PAGE_FACTS_JAVASCRIPT)
    if ranking == 'v4':
        from web_agent.eval.task2.page_match import rank_with_page
        from web_agent.eval.task2.seeact_common import host_allowed
        on_page, wrong = {l['href'].split('#')[0] for l in raw['links']}, {page_identity(u) for u in exclude}
        usable = [l for l in raw['links']+[k for k in known if k['href'] not in on_page] if page_identity(l['href']) not in wrong
                  and (allowed_domains is None or host_allowed(l['href'], allowed_domains))]
        title = page_title(page)
        links, score = rank_with_page(goal, usable, page.url, title)
        return {'url': page.url, 'title': title, 'page_score': score, 'scroll': {k: raw[k] for k in ('scroll_y', 'viewport_h', 'page_h', 'at_top', 'at_bottom')},
                'goal_links': links, 'search_boxes': [s for s in raw['searches'] if s['visible']][:2], 'field': raw['field']}
    return {'url': page.url, 'scroll': {k: raw[k] for k in ('scroll_y', 'viewport_h', 'page_h', 'at_top', 'at_bottom')},
            'goal_links': goal_links(goal, raw['links'], page.url),
            'search_boxes': [s for s in raw['searches'] if s['visible']][:2], 'field': raw['field']}


def wait_for_results(page, quiet=1.5, limit=7.0, step=0.5):
    """Wait until the number of links stops changing: EPA, IKEA and NOAA fill in search results after 'load'."""
    count, same, waited = -1, 0.0, 0.0
    while waited < limit and same < quiet:
        page.wait_for_timeout(int(step*1000)); waited += step
        try:
            now = page.evaluate("document.querySelectorAll('a[href]').length")
        except Exception:
            now = -1  # navigating
        same = same+step if now == count and now > 0 else 0.0
        count = now


class PendingNavigations:
    """Main-frame navigations that were requested but have not replaced the page yet.

    After Enter in a search box the old page stays open until the server answers. A score read in
    that time saw the old address (2026-12-31, v4 development run: 7 episodes had already reached
    the target; 2 of them were then led away from it and counted as failed).
    """

    def __init__(self, context):
        self.open = {}
        context.on('request', self._requested)
        context.on('requestfailed', self._failed)
        context.on('page', self._watch)

    def _watch(self, page):
        page.on('framenavigated', lambda frame: self.open.pop(page, None) if frame == page.main_frame else None)
        page.on('close', lambda _: self.open.pop(page, None))

    def _requested(self, request):
        try:
            if request.is_navigation_request() and request.frame.parent_frame is None:
                self.open[request.frame.page] = request
        except Exception:
            pass  # requests of service workers have no frame

    def _failed(self, request):
        self.open = {page: r for page, r in self.open.items() if r != request}

    def wait(self, newest_page, limit=10.0, step=0.05):
        """Until the newest page has no navigation under way, at most `limit` seconds."""
        waited = 0.0
        while newest_page() in self.open and waited < limit:
            newest_page().wait_for_timeout(int(step*1000)); waited += step
        self.open.pop(newest_page(), None)  # a download never replaces the page: wait for it once only


def settled_url(newest_page, pending=None):
    """Address of the page the agent is on now.

    Playwright learns about navigations made over the agent's own connection only while one of
    its calls is running. Reading page.url alone gave the address of the step before: every
    completed episode of the runs up to v3.4 ended one step late, and a target reached on the
    last step would have been missed (it never was). So let events in, then ask the page itself.
    The address is known long before 'load', which some pages never reach.
    """
    from playwright.sync_api import Error as PlaywrightError
    newest_page().wait_for_timeout(100)
    if pending is not None:
        pending.wait(newest_page)
    page = newest_page()  # a new tab may just have become known
    try:
        page.wait_for_load_state('domcontentloaded', timeout=5000)
        return page.evaluate('location.href')
    except PlaywrightError:
        return page.url


def open_start(page, url, waits=(10, 30)):
    """Open the start page. A site that answers with an error (Statcounter: 503 under load) gets two
    more tries; after that the reset fails, so the episode is rerun instead of counted as a failure."""
    for wait in (*waits, None):
        response = page.goto(url, wait_until='load', timeout=60000)
        status = response.status if response is not None else 200
        if status < 400:
            return
        if wait is not None:
            page.wait_for_timeout(wait*1000)
    raise RuntimeError(f'Start page unavailable (HTTP {status}): {url}')


def main():
    from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout
    from web_agent.benchmarks.miniwob_controls import CONTROL_JAVASCRIPT, bind_controls
    root = Path(sys.argv[1]).resolve(); root.mkdir(parents=True, exist_ok=True)
    suite = json.loads(TASKS.read_text())
    tasks = {t['id']: t for t in suite['tasks']}
    viewport = suite['viewport']
    playwright = sync_playwright().start()
    browser = context = task = episode_root = pending = None
    sequence = 0

    def page():
        # Browser Use may open a new tab; the newest open page is the one it works on.
        return [p for p in context.pages if not p.is_closed()][-1]

    def close():
        nonlocal browser, context
        if browser is not None:
            browser.close(); browser = context = None

    for line in sys.stdin:
        try:
            request = json.loads(line); op = request['op']
            if op == 'reset':
                close()
                task = tasks[request['task']]
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
                browser = playwright.chromium.launch(executable_path=CHROME, headless=True,
                    args=[f'--remote-debugging-port={port}', '--remote-debugging-address=127.0.0.1'])
                context = browser.new_context(viewport=viewport, user_agent=USER_AGENT, locale='en-US')
                pending = PendingNavigations(context)
                start = context.new_page()
                open_start(start, task['start_url'])
                start.wait_for_timeout(1500)
                episode_root = root/request['episode_id']
                (episode_root/'images').mkdir(parents=True, exist_ok=False)
                sequence = 0
                value = {'goal': task['goal'], 'url': start.url, 'cdp_url': f'http://127.0.0.1:{port}',
                         'image_root': str(episode_root), 'viewport': viewport,
                         'allowed_domains': task['allowed_domains'], 'website_domain': task['dataset_domain'],
                         'task_id': 'web.'+task['id']}
            elif op == 'observe':
                current = page()
                notes = {}
                try:
                    current.wait_for_load_state('load', timeout=30000)
                except PlaywrightTimeout:
                    # Some pages never fire 'load' (Stanford, web-v2: 4/4 episodes lost); observe what rendered.
                    notes['load_timeout'] = True
                p = episode_root/'images'/f'{sequence:04d}.png'
                screenshot(current, p); p.chmod(0o444)
                observation_id = f'o{sequence}'
                try:
                    controls = bind_controls(clamp_rounding(current.evaluate(CONTROL_JAVASCRIPT)), observation_id)
                except ValueError as exc:
                    # The MiniWoB control contract is stricter than some real pages (EPA search, v3.3);
                    # controls only feed memory applicability, so record the problem and continue.
                    controls, notes['controls_error'] = [], str(exc)
                value = {'episode_id': request['episode_id'], 'observation_id': observation_id, 'sequence': sequence,
                         'image': str(p.relative_to(episode_root)), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                         'controls': controls, 'url': current.url, 'title': page_title(current), **notes}
                sequence += 1
            elif op == 'score':
                # Independent scorer only: never exposed to actor or model inputs.
                url = settled_url(page, pending)
                done = task_complete(task['success'], url)
                value = {'terminated': done, 'raw_reward': 1.0 if done else 0.0, 'binary_reward': 1.0 if done else 0.0,
                         'invalid_url': False, 'url': url}
            elif op == 'facts':
                # Recovery evidence from the live page; the goal text is the only task input.
                if request.get('settle'):
                    wait_for_results(page())
                value = page_facts(page(), request['goal'], request.get('ranking'), request.get('known') or (),
                                   request.get('exclude') or (), task['allowed_domains'])
            elif op == 'close':
                close(); value = {}
            else:
                raise ValueError('Unknown web worker operation')
            print('TASK2:'+json.dumps({'ok': True, 'value': value}), flush=True)
        except Exception as exc:
            print('TASK2:'+json.dumps({'ok': False, 'error': str(exc), 'traceback': traceback.format_exc()}), flush=True)
    close(); playwright.stop()


if __name__ == '__main__':
    main()
