"""WARD supervisor: product-only rules around the unchanged research loop, for the open web.

Why it exists (2026-11-22 analysis of the 168 web-v3 episodes and the first live runs):

* **The agent never had to stop by itself.** In the research runs a hidden URL rule ended 72 of the 84
  system-C episodes the moment the target page opened; the actor was never asked "are you done?".
  On the open web there is no such rule, and the first live runs kept scrolling after the target page
  was open. -> ``check_after_step``: after a step that changed the page (or when the actor's own
  words say it is done) the actor model is asked one YES/NO question about the current screenshot;
  YES ends the episode through the loop's own termination path (``score``).
* **It stopped when it should not have.** debian-news (the page it opened was an error page), IETF
  RFCs (on ``about:blank``), jQuery API (done before any action), Black hole (gave up after a bad
  search). -> ``check_done``: a ``done`` proposal is verified on the same screenshot; if the page does
  not satisfy the task the proposal is blocked (the loop's guard -> the actor answers again, at most
  twice, as for any blocked proposal).
* **It looped where P1 saw progress.** GOV.UK driving licence clicked between two pages 14 times,
  TED scrolled 14 times, NOAA typed into ``about:blank`` 10 times; P1 judged each step a SUCCESS (the
  page changed), so WebFARM's recovery never opened. -> ``review_assessment``: a revisited page, a
  third scroll in a row on one page, or a dead page turns that step's verdict into a FAILURE with the
  reason attached, so the existing recovery (note, blocked repeat, numbered options) takes over.
* **Its recovery searches were bad.** The site-search query came from the task's content words:
  'box article black holes', 'how recycle recycling basics', 'Marie Curie article'. -> ``search_query``
  extracts the thing the task is about.

Nothing here edits the research code: the runner installs these as wrappers and every decision is
written to the run directory (``supervisor-*.json``), so a run can be audited step by step.
"""
import asyncio
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

# -- search query --------------------------------------------------------------------------

FILLER = {
    'the', 'a', 'an', 'of', 'and', 'or', 'to', 'on', 'in', 'for', 'that', 'which', 'with', 'from', 'by', 'at', 'as',
    'is', 'are', 'be', 'it', 'its', 'his', 'her', 'their', 'my', 'your', 'our', 'this', 'these', 'those',
    'open', 'opens', 'go', 'goto', 'visit', 'navigate', 'find', 'show', 'see', 'view', 'use', 'using', 'look', 'up',
    'search', 'searching', 'box', 'bar', 'page', 'pages', 'article', 'articles', 'site', 'website', 'web', 'link',
    'links', 'section', 'official', 'please', 'how', 'what', 'where', 'when', 'who', 'information', 'info',
    'details', 'main', 'then', 'click', 'get', 'tell', 'me', 'can', 'you', 'all', 'about',
}
_PHRASE = re.compile(r"\b(?:about|for|on|of|regarding)\s+(.+?)(?=\s+(?:and|then|to|on|in|at|from|using|via|with|"
                     r"by)\b|[.,;:!?()]|$)", re.IGNORECASE)


def _site_words(url):
    return set(re.findall(r'[a-z0-9]+', (urlsplit(url or '').hostname or '').lower()))


def _clean(phrase, site, limit=5):
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", phrase)
    kept = [w for w in words if w.lower() not in FILLER and w.lower() not in site]
    return ' '.join(kept[:limit])


def search_query(goal, url):
    """The thing a task is about, as a person would type it into a site's search box.

    A quoted phrase, else a parenthesised one, else the phrase after about/for/on/of, else the task's
    content words; filler words and the site's own name are dropped.
    """
    quoted = re.search(r'"([^"]+)"', goal) or re.search(r"[“‘']([^”’']{2,60})[”’']", goal)
    if quoted:
        return quoted.group(1).strip()
    site = _site_words(url)
    paren = re.search(r'\(([^()]{3,60})\)', goal)
    if paren and _clean(paren.group(1), site):
        return _clean(paren.group(1), site)
    for match in _PHRASE.finditer(goal):
        phrase = _clean(match.group(1), site)
        if phrase:
            return phrase
    return _clean(goal, site, limit=4)


# -- page identity ------------------------------------------------------------------------

def page_key(url):
    """A page, ignoring the fragment and a trailing slash (``#section`` is the same page)."""
    parts = urlsplit(url or '')
    path = parts.path.rstrip('/') or '/'
    return f'{(parts.hostname or "").removeprefix("www.")}{path}' + (f'?{parts.query}' if parts.query else '')


def dead_page(url):
    return not url or url.startswith(('about:blank', 'chrome-error://', 'chrome://')) or url == 'about:'


# -- the completion question --------------------------------------------------------------

QUESTION_WORDS = re.compile(r'^\s*(what|which|who|whom|when|where|how|why|is|are|does|do|did|can|list|tell|give|'
                            r'name|find out|summari[sz]e|compare|check)\b|\?\s*$', re.IGNORECASE)
SAYS_DONE = re.compile(r'task (?:is|has been) (?:now )?(?:complete|completed|done|accomplished)|no further action'
                       r'|successfully (?:opened|reached|navigated|found|located)|already (?:on|open)'
                       r'|have (?:reached|opened|found)', re.IGNORECASE)


def wants_answer(goal):
    return bool(QUESTION_WORDS.search(goal))


def judge_text(goal, url, title):
    return (
        "You are checking a web agent's work.\n"
        f"Task: {goal}\n"
        f"Current page: {title or '(no title)'} - {url}\n\n"
        'Look at the screenshot of the current page. Is the task fully completed, so the agent can stop now?\n'
        'Answer YES only if this page is exactly what the task asks for: the right page is open, or the '
        'information the task asks for is visible on it.\n'
        'Answer NO if the agent still has to search, open a search result, click a link or open another page, '
        'or if this is an error page, a search results list, a disambiguation page or a page about a different '
        'or only similar topic. A site\'s home page is NOT the page the task asks for, even if it links to it.\n'
        'Reply with one word: YES or NO.')


SEARCH_PAGE = re.compile(r'(^|/)(search|results?|find)(/|$|\.)|Special:Search|[?&](q|query|search|keywords|querytext|'
                         r'searchtext|s|k|term)=', re.IGNORECASE)


def search_results_page(url):
    parts = urlsplit(url or '')
    return bool(SEARCH_PAGE.search(parts.path + ('?' + parts.query if parts.query else '')))


def pre_verdict(goal, url, start_url):
    """A verdict that needs no model: a dead page, still the start page of a task that asks to open
    something, or a search results page (2026-11-22 judge benchmark: 26 of 30 false YES were the site's
    start page; most of the rest were search results lists)."""
    if dead_page(url):
        return 'dead page'
    if start_url and not wants_answer(goal) and page_key(url) == page_key(start_url):
        return 'still on the start page'
    if not wants_answer(goal) and search_results_page(url) and not re.search(r'\bsearch results?\b', goal, re.I):
        return 'a search results page'
    return None


def answer_text(goal, url, title):
    return (f"Task: {goal}\nCurrent page: {title or '(no title)'} - {url}\n\n"
            'Answer the task in one or two short sentences, using only what is visible in the screenshot. '
            'Do not mention the screenshot.')


def parse_verdict(raw):
    """True for YES, False for NO, None if the answer is neither."""
    word = re.match(r'\W*(yes|no)\b', raw or '', re.IGNORECASE)
    return None if word is None else word.group(1).lower() == 'yes'


def image_part(messages):
    """The newest screenshot in Browser Use's messages (the page the actor is looking at)."""
    for message in reversed(messages or []):
        content = message.model_dump(mode='json', exclude_none=True).get('content') if hasattr(message, 'model_dump') \
            else message.get('content')
        if isinstance(content, list):
            parts = [p for p in content if isinstance(p, dict) and p.get('type') == 'image_url']
            if parts:
                return parts[-1]
    return None


# -- the supervisor -----------------------------------------------------------------------

class Supervisor:
    """One task at a time. ``ask(request) -> raw text`` runs a plain (no-schema) actor-model request;
    ``page(kind) -> dict`` reads the live page (``'info'``: url, title; ``'snapshot'``: + PNG base64)."""

    SCROLL_STREAK = 3

    def __init__(self, ask, page):
        self.ask, self.page = ask, page
        self.reset(None, None, None)

    def reset(self, goal, run_dir, start_url):
        self.goal, self.dir, self.start_url = goal, Path(run_dir) if run_dir else None, start_url
        self.visits = Counter()
        if start_url:
            self.visits[page_key(start_url)] += 1
        self.urls = {}                   # observation sequence -> url (P1 transitions carry no url)
        self.recent = []                 # (action_type, page) of assessed steps, newest last
        self.last_checked = None         # (page, title) of the last after-step check
        self.verdicts = {}               # (page, title, image hash) -> verdict record
        self.actor_words = ''            # the actor's latest evaluation/memory/next goal
        self.reason = None               # supervisor reason behind the last overridden verdict
        self.complete = None
        self.records = 0
        self.step = 0

    # records
    def _write(self, kind, **record):
        if self.dir is None:
            return
        self.records += 1
        record = dict(kind=kind, step=self.step, at=time.time(), **record)
        (self.dir/f'supervisor-{self.records:04d}.json').write_text(json.dumps(record, indent=1))

    def _finish(self, text, how):
        self.complete = {'text': text, 'how': how}
        if self.dir is not None:
            (self.dir/'supervisor-complete.json').write_text(json.dumps(self.complete, indent=1))

    # the question
    def judge(self, image, url, title, *, why):
        digest = hashlib.sha256(json.dumps(image, sort_keys=True).encode()).hexdigest()[:16] if image else None
        key = (page_key(url), title, digest)
        if key in self.verdicts:
            return self.verdicts[key]
        started = time.monotonic()
        early = pre_verdict(self.goal, url, self.start_url) or (None if image else 'no screenshot')
        if early:
            verdict = {'done': False, 'raw': None, 'reason': early}
        else:
            raw = self.ask({'messages': [{'role': 'user', 'content': [image, {'type': 'text',
                                                                             'text': judge_text(self.goal, url, title)}]}],
                            'output_schema': None, 'advice': None, 'plain': True})
            verdict = {'done': parse_verdict(raw) is True, 'raw': raw}
            if verdict['done'] and wants_answer(self.goal):
                verdict['answer'] = self.ask({'messages': [{'role': 'user', 'content': [image, {
                    'type': 'text', 'text': answer_text(self.goal, url, title)}]}],
                    'output_schema': None, 'advice': None, 'plain': True}).strip()
        verdict.update(url=url, title=title, seconds=round(time.monotonic()-started, 3))
        self.verdicts[key] = verdict
        self._write('judge', why=why, **verdict)
        return verdict

    def observed(self, observation):
        """Every ``observe`` result of the browser worker (the screenshots P1 compares)."""
        if isinstance(observation, dict) and 'sequence' in observation:
            self.urls[observation['sequence']] = observation.get('url')

    def _url(self, side):
        side = side or {}
        return side.get('url') or self.urls.get(side.get('sequence'))

    def note_actor(self, completion):
        """Remember what the actor just said about its progress (its own 'done' words)."""
        try:
            value = completion.model_dump(mode='json', exclude_none=True)
        except AttributeError:
            return
        self.actor_words = ' '.join(str(value.get(k) or '') for k in ('evaluation_previous_goal', 'memory', 'next_goal'))

    def check_after_step(self):
        """After a step (inside the loop's ``score``): True when the task is complete on this page."""
        if self.goal is None or self.complete is not None:
            return self.complete is not None
        info = self.page('info')
        here = (page_key(info.get('url')), info.get('title'))
        said_done = bool(SAYS_DONE.search(self.actor_words))
        if here == self.last_checked and not said_done:
            return False
        self.last_checked = here
        snapshot = self.page('snapshot')
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + snapshot['png']}} \
            if snapshot.get('png') else None
        verdict = self.judge(image, snapshot.get('url'), snapshot.get('title'),
                             why='actor says done' if said_done else 'page changed')
        if verdict['done']:
            self._finish(verdict.get('answer') or f"Done — opened “{snapshot.get('title') or snapshot.get('url')}”.",
                         'after_step')
            return True
        return False

    async def check_done(self, completion, image, info):
        """A ``done`` proposal: None to let it through, or the reason it is blocked."""
        try:
            actions = completion.model_dump(mode='json', exclude_none=True).get('action') or []
        except AttributeError:
            return None
        done = next((a['done'] for a in actions if isinstance(a, dict) and 'done' in a), None)
        if done is None or self.goal is None:
            return None
        verdict = await asyncio.to_thread(self.judge, image, info.get('url'), info.get('title'), why='done proposed')
        if verdict['done']:
            self._finish(verdict.get('answer') or done.get('text') or 'Done.', 'done_verified')
            return None
        self._write('done_blocked', success=done.get('success'), text=done.get('text'))
        if dead_page(info.get('url')):
            return ('The page is blank or did not load, so the task is not finished. Do not use done: '
                    'go back or navigate to the site again and continue the task.')
        return ('The task is not finished yet: the current page is not what the task asks for. Do not use done. '
                'Take the next action that moves toward the task (for example use the site search box, open a '
                'matching link, or go back).')

    def review_assessment(self, transition, assessment):
        """P1's verdict on a step, turned into a FAILURE when the trajectory shows a loop P1 cannot see."""
        self.step = int(str(transition.get('action_id', 'a0')).lstrip('a') or 0)
        kind = transition.get('action_type')
        before = page_key(self._url(transition.get('before')))
        after_url = self._url(transition.get('after'))
        after = page_key(after_url)
        moved = before != after
        reason = None
        if dead_page(after_url):
            reason = ('dead_page', 'The page is blank or failed to load after that action.')
        elif moved and kind in ('CLICK', 'NAVIGATE', 'PRESS_KEY') and self.visits[after] >= 1 \
                and not (kind == 'NAVIGATE' and transition.get('value') is None):        # go_back is deliberate
            reason = ('revisit', 'You have already been on this page earlier in this task: going back and forth '
                                 'between pages does not make progress. Use the site search box or a different link.')
        elif kind == 'SCROLL':
            streak = 1
            for past_kind, past_page in reversed(self.recent):
                if past_kind != 'SCROLL' or past_page != before:
                    break
                streak += 1
            if streak >= self.SCROLL_STREAK:
                reason = ('scroll_streak', f'You have scrolled {streak} times in a row on this page without finding '
                                           'it. Stop scrolling: use the site search box or open a matching link.')
        self.recent.append((kind, after if kind == 'SCROLL' else before))
        if moved:
            self.visits[after] += 1
        self.reason = None
        signals = assessment.get('signals') or {}
        if reason is None or (signals.get('outcome_label') == 'FAILURE'
                              and (assessment.get('outcome_probabilities') or {}).get('FAILURE', 0) >= 0.9):
            return assessment
        changed = copy.deepcopy(assessment)
        changed['signals']['outcome_label'] = 'FAILURE'
        probabilities = changed.get('outcome_probabilities') or {}
        changed['outcome_probabilities'] = {k: (1.0 if k == 'FAILURE' else 0.0) for k in probabilities} or {'FAILURE': 1.0}
        changed['supervisor'] = {'rule': reason[0], 'reason': reason[1], 'p1_outcome': signals.get('outcome_label'),
                                 'p1_probabilities': assessment.get('outcome_probabilities')}
        self.reason = reason[1]
        self._write('override', rule=reason[0], reason=reason[1], url=after_url,
                    p1_outcome=signals.get('outcome_label'), p1_probabilities=assessment.get('outcome_probabilities'))
        return changed

    def advise(self, advice):
        """Add the supervisor's reason to the recovery note the actor is about to read."""
        if self.reason and isinstance(advice, dict) and advice.get('schema') == 'task2.recovery_note.v3' \
                and self.reason not in advice.get('text', ''):
            advice['text'] = advice['text'].replace('Choose your next action yourself',
                                                    f'- {self.reason}\nChoose your next action yourself')
        return advice
