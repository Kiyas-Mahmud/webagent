"""Site knowledge of the experience memory (WebFARM v4, 2026-12-31).

Pages the agent opened during earlier tasks on the same website: address, title
and the task it was working on. After a failure they are ranked together with the
links of the current page, so a page found during one task can be offered in
another. In the runs before v4 the failure records alone were never shown
(0 of 57 queries): nearly every episode had a different start page.

A page is kept only if the step that opened it was assessed as successful. Pages
from the same task are never returned, also not from its earlier repeat, so the
memory cannot hand a task its own answer. No evaluator reward is read.
"""
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

ERROR_TITLE = re.compile(r'not found|\b(403|404|410|429|500|502|503)\b|access denied|forbidden|just a moment|\berror\b', re.I)


def site_of(url):
    host = (urlsplit(url or '').hostname or '').lower()
    return host[4:] if host.startswith('www.') else host


class SitePages:
    def __init__(self, directory):
        self.path = Path(directory)/'pages.jsonl'

    def records(self):
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def known(self, url, *, goal, episode_id):
        """Earlier pages of the website whose tasks start at `url`, one per address, from other tasks only.

        The website is where the task started: jquery.com tasks also open api.jquery.com."""
        site, found = site_of(url), {}
        for r in self.records():
            if r['site'] == site and r['task_goal'] != goal and r['episode_id'] != episode_id:
                found[r['url']] = {'text': r['title'], 'href': r['url'], 'visible': True, 'known': True}
        return list(found.values())

    def add(self, url, title, *, start_url, goal, episode_id):
        """True when the page was kept."""
        url, title = (url or '').split('#')[0], ' '.join((title or '').split())[:120]
        parts = urlsplit(url)
        if parts.scheme not in ('http', 'https') or not title or ERROR_TITLE.search(title):
            return False
        if not parts.path.strip('/'):  # the home page is where every task of the site starts
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a') as stream:
            stream.write(json.dumps({'site': site_of(start_url), 'url': url, 'title': title, 'task_goal': goal, 'episode_id': episode_id}, sort_keys=True)+'\n')
        return True
