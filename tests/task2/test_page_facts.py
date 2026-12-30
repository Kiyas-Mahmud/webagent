from web_agent.eval.task2.web_worker import goal_links, stem


def test_stem():
    assert [stem(w) for w in ('getting', 'talks', 'rfcs', 'opened', 'class')] == ['get', 'talk', 'rfc', 'open', 'class']


def test_goal_links_ignore_site_name_and_rank_rare_words():
    links = [{'text': 'About EPA', 'href': 'https://www.epa.gov/aboutepa', 'visible': True},
             {'text': 'Climate Change', 'href': 'https://www.epa.gov/climate-change', 'visible': False},
             {'text': 'EPA Home', 'href': 'https://www.epa.gov/', 'visible': True}]
    found = goal_links('Open the EPA page about climate change.', links, 'https://www.epa.gov/')
    assert [l['href'] for l in found] == ['https://www.epa.gov/climate-change']
    assert goal_links('Open the EPA page.', links, 'https://www.epa.gov/') == []


import json
from pathlib import Path
import pytest
from web_agent.eval.task2.web_worker import task_complete, page_identity

SUITE = json.loads((Path(__file__).resolve().parents[2]/'configs/eval/task2/web_tasks_v2.json').read_text())


@pytest.mark.parametrize('rule,url,done', [
    ({'page': 'en.wiktionary.org/wiki/ephemeral'}, 'https://en.wiktionary.org/wiki/ephemeral', True),
    ({'page': 'en.wiktionary.org/wiki/ephemeral'}, 'https://en.wiktionary.org/wiki/ephemeral_lake', False),   # web-v2 false completion
    ({'page': 'ted.com/talks'}, 'https://www.ted.com/talks?sort=newest#top', True),
    ({'page': 'ted.com/talks'}, 'https://www.ted.com/talks/amy_bowers_some_talk', False),                      # single talk
    ({'page': 'yale.edu/admissions'}, 'https://www.yale.edu/admissions/financial-aid', False),
    ({'page_prefix': 'arxiv.org/list/cs.ai'}, 'https://arxiv.org/list/cs.AI/recent', True),
    ({'page_prefix': 'arxiv.org/list/cs.ai'}, 'https://arxiv.org/list/cs.AI', True),
    ({'page_prefix': 'arxiv.org/list/cs.ai'}, 'https://arxiv.org/list/cs.AR/recent', False),
    ({'site': 'api.jquery.com'}, 'https://api.jquery.com/click/', True),
    ({'site': 'api.jquery.com'}, 'https://jquery.com/download/', False),
    ({'url_contains': 'ted.com/talks'}, 'https://www.ted.com/talks/x', True),                                # v1 rule kept for reproduction
])
def test_v2_success_rules(rule, url, done):
    assert task_complete(rule, url) is done


def test_every_v2_target_satisfies_its_own_rule_and_start_does_not():
    assert len(SUITE['tasks']) == 42 and len({t['id'] for t in SUITE['tasks']}) == 42
    for t in SUITE['tasks']:
        assert task_complete(t['success'], t['verified_target']), t['id']
        assert not task_complete(t['success'], t['start_url']), t['id']
        assert t['split'] in ('development', 'held_out')
    assert sum(t['split'] == 'held_out' for t in SUITE['tasks']) == 22


def test_v3_keeps_the_v2_tasks_and_adds_50_held_out_ones():
    root = Path(__file__).resolve().parents[2]
    v3 = json.loads((root/'configs/eval/task2/web_tasks_v3.json').read_text())['tasks']
    old, new = v3[:42], v3[42:]
    assert old == SUITE['tasks'] and len(new) == 50
    assert all(t['split'] == 'held_out' for t in new)
    for key in (lambda t: t['id'], lambda t: t['goal'].lower(), lambda t: json.dumps(t['success']).lower()):
        assert len({key(t) for t in v3}) == 92
    assert not {t['dataset_domain'] for t in old} & {t['dataset_domain'] for t in new}
    for t in new:
        assert task_complete(t['success'], t['verified_target']) and not task_complete(t['success'], t['start_url']), t['id']
        for url in (t['start_url'], t['verified_target']):
            host = page_identity(url).split('/')[0]
            assert any(host == d[2:] or host.endswith(d[1:]) for d in t['allowed_domains']), t['id']


@pytest.mark.parametrize('task,url', [
    ('itch-free-horror', 'https://itch.io/games/tag-horror'),                       # only one of the two filters
    ('itch-linux-puzzle', 'https://itch.io/games/platform-linux'),
    ('statcounter-browser-japan', 'https://gs.statcounter.com/browser-market-share'),  # no region chosen
    ('usps-priority-mail', 'https://www.usps.com/ship/priority-mail-express.htm'),
    ('who-malaria-fact-sheet', 'https://www.who.int/health-topics/malaria'),
    ('php-array-map', 'https://www.php.net/search.php#gsc.q=array_map'),            # search done, page not opened
    ('postgresql-licence', 'https://www.postgresql.org/about/'),
])
def test_v3_rules_reject_the_near_misses(task, url):
    root = Path(__file__).resolve().parents[2]
    t = next(t for t in json.loads((root/'configs/eval/task2/web_tasks_v3.json').read_text())['tasks'] if t['id'] == task)
    assert not task_complete(t['success'], url)


BMI = 'https://www.calculator.net/bmi-calculator.html'
@pytest.mark.parametrize('task,url,done', [
    ('calculator-bmi-form', BMI+'?cage=30&csex=m&cheightfeet=5&cheightinch=10&cpound=160&cheightmeter=175&ckg=80&ctype=metric&x=Calculate', True),
    ('calculator-bmi-form', BMI, False),                                                                    # page only opened
    ('calculator-bmi-form', BMI+'?cage=30&csex=m&cheightmeter=175&ckg=80&ctype=standard&x=Calculate', False),  # US units were calculated
    ('calculator-bmi-form', BMI+'?cage=30&csex=m&cheightmeter=175&ckg=85&ctype=metric&x=Calculate', False),    # one wrong value
    ('calculator-loan-form', 'https://www.calculator.net/loan-calculator.html?cloanamount=20%2C000&cloanterm=5&cloantermmonth=0&cinterestrate=7.0&type=1#x', True),
    ('calculator-loan-form', 'https://www.calculator.net/loan-calculator.html?cloanamount=200000&cloanterm=5&cloantermmonth=0&cinterestrate=7&type=1', False),
    ('biblegateway-john-3-kjv', 'https://www.biblegateway.com/passage/?search=John3&version=KJV', True),
    ('biblegateway-john-3-kjv', 'https://www.biblegateway.com/passage/?search=John+3&version=NIV', False),
    ('nist-publications-blockchain', 'https://www.nist.gov/publications/search?k=&t=blockchain&a=&ps=All', False),  # author missing
    ('huggingface-models-filter', 'https://huggingface.co/models?pipeline_tag=summarization&sort=trending', False),
    ('openstreetmap-search-eiffel-tower', 'https://www.openstreetmap.org/search?query=Eiffel+Tower&zoom=7#map=19/1/2', True),
])
def test_v3_form_rules_need_the_submitted_values(task, url, done):
    root = Path(__file__).resolve().parents[2]
    t = next(t for t in json.loads((root/'configs/eval/task2/web_tasks_v3.json').read_text())['tasks'] if t['id'] == task)
    assert task_complete(t['success'], url) is done


class FakeStart:
    def __init__(self, statuses):
        self.statuses, self.waited = list(statuses), []
    def goto(self, url, **_):
        status = self.statuses.pop(0)
        return None if status is None else type('R', (), {'status': status})()
    def wait_for_timeout(self, ms):
        self.waited.append(ms)


def test_start_page_error_is_retried_and_then_not_counted_as_an_agent_failure():
    from web_agent.eval.task2.web_worker import open_start
    for statuses, waited in (([200], []), ([None], []), ([503, 200], [10000]), ([503, 429, 200], [10000, 30000])):
        page = FakeStart(statuses); open_start(page, 'https://x.org/')
        assert page.waited == waited and not page.statuses
    with pytest.raises(RuntimeError, match='HTTP 503'):
        open_start(FakeStart([503, 503, 503]), 'https://x.org/')


def test_page_identity_normalisation():
    assert page_identity('HTTPS://WWW.Debian.org/News/?x=1#frag') == 'debian.org/news'
