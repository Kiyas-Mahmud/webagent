"""How well a page or link fits the task text (WebFARM v4, 2026-12-31).

Used to rank the links offered after a failure and to compare the page the agent
wants to stop on with the other pages it could open. Inputs are the goal text the
agent already has and what the page itself shows; never the completion rule.

Against goal_links() of v3 (web_worker.py), which is kept for the frozen runs:
the site's own name is recognised inside the host ("creativecommons" contains
"creative" and "commons"), short capital words such as CC count, words of the
link text weigh more than words of its address, and a link about something more
specific than the task ("CC BY 4.0 International", "Photosynthesis
(disambiguation)") loses to a plain one.
"""
import math
import re
from urllib.parse import unquote, urlsplit

STOPWORDS = {'the', 'a', 'an', 'of', 'and', 'or', 'to', 'on', 'in', 'for', 'that', 'which', 'with', 'from', 'by', 'you', 'your',
             'is', 'are', 'all', 'need', 'it', 'its', 'at', 'as', 'be', 'how', 'what', 'when', 'where', 'who', 'do', 'does', 'can',
             'open', 'page', 'pages', 'about', 'lists', 'list', 'his', 'her', 'their', 'this', 'site', 'website', 'web', 'main',
             'ways', 'way', 'find', 'look', 'up', 'go', 'use', 'using', 'checking', 'check', 'navigate', 'view', 'show', 'shows',
             'word', 'explain', 'explains', 'explaining', 'describe', 'describes', 'article', 'section', 'first', 'search', 'get', 'see'}
# Address parts that say nothing about the subject of a page.
PATH_NOISE = {'html', 'htm', 'php', 'aspx', 'index', 'www', 'en', 'us', 'wiki', 'default', 'home'}
TEXT_WEIGHT, PATH_WEIGHT = 1.0, 0.6


def stem(word):
    if len(word) > 5 and word.endswith('ing'):
        word = word[:-3]
        return word[:-1] if len(word) > 2 and word[-1] == word[-2] else word
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if len(word) > 4 and word.endswith('ed'):
        return word[:-2]
    if len(word) > 3 and word.endswith('s') and not word.endswith('ss'):
        word = word[:-1]
    return word[:-1] if len(word) > 4 and word.endswith('e') else word


def words(text):
    return [stem(w) for w in re.findall(r'[a-z0-9]+', str(text).lower())]


def host(url):
    name = (urlsplit(url or '').hostname or '').lower()
    return name[4:] if name.startswith('www.') else name


def phrase(goal):
    """The quoted name of the asked page, if the task gives one: the 'About Yale' page, the article titled "What is Linux?".

    A quoted search text (search for "renew passport" and open the page about renewing an
    adult passport) is not a page name: there every word of the task counts.
    """
    found = re.search(r'\b(?:titled|called|named)\s+["\'](.+?)["\'](?!\w)', goal) or re.search(r'["\']([^"\']+)["\']\s+(?:page|article|section)\b', goal)
    return found.group(1) if found else None


def plain(text):
    return ' '.join(re.findall(r'[a-z0-9]+', str(text).lower()))


def goal_words(goal, url):
    """Content words of the task (of its quoted name, when it has one) as (stem, word as written), without the site's own name."""
    if phrase(goal):
        named = _content_words(phrase(goal), url)
        if named:
            return named
    return _content_words(goal, url)


def plain_goal(goal):
    """The task without the parts that say how to do it or what is not wanted."""
    goal = re.sub(r'\((?:not|except|excluding|without)\b[^)]*\)', ' ', goal, flags=re.I)
    goal = re.sub(r'\bsearch (?:box|bar|field)\b', ' ', goal, flags=re.I)
    return re.sub(r'\bpage (?:(?:that|which) \w+s|listing|showing)\b', 'page', goal, flags=re.I)


def _content_words(goal, url):
    goal, site = plain_goal(goal), host(url)
    site_words, squashed = set(words(site)), re.sub(r'[^a-z0-9]', '', site)
    out, seen = [], set()
    for word in re.findall(r"[A-Za-z0-9]+(?:['\u2019]s\b)?", goal):
        bare = re.sub(r"['\u2019]s$", '', word)
        if bare != word and re.sub(r'[^a-z0-9]', '', word.lower()) in squashed:
            continue  # Let's Encrypt
        word = bare
        low, short = word.lower(), stem(word.lower())
        # "About the IETF" names a page; "a page about ..." does not.
        heading = low == 'about' and word[0].isupper()
        if (low in STOPWORDS and not heading) or (len(word) < 3 and not (len(word) == 2 and word.isupper())):
            continue
        if short in site_words or (len(low) > 3 and low in squashed) or short in seen:
            continue
        seen.add(short); out.append((short, word))
    return out


# Words that say what kind of page is asked for, not what it is about: a site search matches them badly.
QUERY_NOISE = {'reference', 'documentation', 'tool', 'category', 'manual', 'function', 'only', 'both', 'currently', 'available', 'form', 'task'}


def search_queries(goal, url, limit=5):
    """Search texts to try in turn: the quoted phrase, code name or content words of the task, then a shorter or other one."""
    quoted = re.search(r'"([^"]+)"', goal)
    code = re.search(r'\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b|\b[a-z]+(?:-[a-z]+)+\b(?=\.|$)', plain_goal(goal))
    kept = []
    for short, word in _content_words(goal, url):
        if short != 'about' and not any(short[:5] == k[:5] if min(len(short), len(k)) > 4 else short.startswith(k) or k.startswith(short)
                                        for k, _ in kept):
            kept.append((short, word))
    named = [w for _, w in kept if w.lower() not in QUERY_NOISE] or [w for _, w in kept]
    numbered = [re.search(re.escape(w)+r' \d+\b', goal) if w[0].isupper() else None for w in named]  # John 3
    named = [n.group() if n else w for n, w in zip(numbered, named)][:limit]
    out = [m.group(1 if m is quoted else 0) for m in (quoted, code) if m]+[' '.join(named)]
    if len(named) > 2:
        out.append(' '.join(named[-2:]))
    return [q for i, q in enumerate(out) if q and plain(q) not in [plain(x) for x in out[:i]]]


def search_query(goal, url, used=0):
    """The search text to offer after `used` searches in this episode, '' when all were tried."""
    queries = search_queries(goal, url)
    return queries[used] if used < len(queries) else ''


def _parts(text, url):
    path = [w for w in words(unquote(urlsplit(url or '').path)) if w not in PATH_NOISE and not w.isdigit()]
    return [w for w in words(text) if w not in STOPWORDS or w == 'about'], path


def rank(goal, links, current_url, limit=None):
    """Links that share task words, best first, each with its `score`."""
    wanted = [w for w, _ in goal_words(goal, current_url)]
    named = plain(phrase(goal) or '')
    here = (current_url or '').split('#')[0].rstrip('/')
    site = set(words(host(current_url)))
    rows, position = [], {}
    for link in links:
        href = link['href'].split('#')[0]
        several = link.get('current') or link.get('known')  # one row per part of the title
        if href.rstrip('/') == here and not link.get('current'):
            continue
        text, path = _parts(link.get('text'), href)
        row = dict(link, href=href, _text=[w for w in text if w not in site], _path=path)
        if href in position and not several:
            # The same page linked twice (logo and menu): keep the text that says more about the task.
            old = rows[position[href]]
            if len(set(wanted) & set(row['_text'])) > len(set(wanted) & set(old['_text'])):
                rows[position[href]] = row
            continue
        if not several:
            position[href] = len(rows)
        rows.append(row)
    if not rows or not wanted:
        return []
    weight = {w: math.log(1 + len(rows)/(1 + sum(w in r['_text'] or w in r['_path'] for r in rows))) for w in wanted}
    total = sum(weight.values()) or 1.0
    out = []
    for r in rows:
        text, path = set(r['_text']), set(r['_path'])
        found = {w: TEXT_WEIGHT if w in text else PATH_WEIGHT for w in wanted if w in text or w in path}
        if not found:
            continue
        coverage = sum(weight[w]*f for w, f in found.items())/total
        # Share of the link's own words that the task asks for.
        own = text | set(r['_path'][-3:]) if text else set(r['_path'])
        precision = len(own & set(wanted))/len(own) if own else 0.0
        out.append({'text': r.get('text') or '', 'href': r['href'], 'visible': r.get('visible', True),
                    'score': 1.0 if named and plain(r.get('text')) == named else round(coverage*(0.5 + 0.5*precision), 3), **({'current': True} if r.get('current') else {}),
                    **({'known': True} if r.get('known') else {})})
    out.sort(key=lambda x: -x['score'])
    return out[:limit]


# A link that says exactly what the task asks for (score 1 = all task words and no others) against an
# open page that covers less than half of it. On the 92 development tasks this held for 4 of 12 pages
# where an agent stopped wrongly and for none of the 84 correct pages.
EXACT_LINK, POOR_PAGE = 0.95, 0.5


def title_parts(title):
    """'CC Licenses - Creative Commons' -> the whole title and each part."""
    return list(dict.fromkeys(p.strip() for p in [title or '', *re.split(r'\s[-|\u2013\u2014\u00b7:]\s', title or '')] if p.strip()))


def subject(title, url):
    """(first part of a page title that is not the site's own name, its content words)."""
    for part in title_parts(title)[1:] or title_parts(title):
        found = {w for w, _ in _content_words(part, url)}
        if found:
            return part, found
    return '', set()


def fitting_memory(goal, known, url):
    """Remembered pages that are about what the task asks and nothing else, one per subject.

    A score cannot separate them: in the v4 development runs 'Malaria' scored 0.20 for a task about
    diabetes and the useful 'Documentation' 0.17 for one about rate limits. So every word of the page's
    subject has to be a word of the task: 'Fact sheets' fits "the WHO fact sheet about diabetes",
    'Malaria' does not. Of the same page under several addresses the shortest is kept.
    """
    wanted, fitting = {w for w, _ in goal_words(goal, url)}, {}
    for page in sorted(known, key=lambda k: len(k['href'])):
        name, about = subject(page['text'], url)
        if about and about <= wanted:
            fitting.setdefault(frozenset(about), dict(page, text=name))
    return list(fitting.values())


def rank_with_page(goal, links, url, title, limit=3):
    """(best links, score of the open page itself, by the best part of its title).

    The best fitting page from memory comes on top of `limit`: it never takes the place of a link of the page."""
    current = [{'text': part, 'href': url, 'visible': True, 'current': True} for part in title_parts(title) or ['']]
    known = fitting_memory(goal, [l for l in links if l.get('known')], url)
    ranked, best = rank(goal, [l for l in links if not l.get('known')]+known+current, url), {}
    for r in ranked:
        if not r.get('current'):
            best.setdefault(r['href'], r)
    rows = list(best.values())
    kept = [r for r in rows if not r.get('known')][:limit]+[r for r in rows if r.get('known')][:1]
    return (sorted(kept, key=lambda r: -r['score']),
            max((r['score'] for r in ranked if r.get('current')), default=0.0))


def exact_link(facts):
    """The link that names the asked page while the open page does not, else None."""
    links = (facts or {}).get('goal_links') or []
    if links and links[0]['score'] >= EXACT_LINK and facts.get('page_score', 1.0) < POOR_PAGE:
        return links[0]
    return None
