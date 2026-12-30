import asyncio
import json

import pytest

from webfarm_browser.supervisor import Supervisor, page_key, parse_verdict, search_query, wants_answer

from helpers import MARIE_CURIE

EPISODES = MARIE_CURIE.parent


@pytest.mark.parametrize('goal,url,query', [
    # the recorded bad queries (web-v3) and the live-run loop
    ('Use the search box to open the Wikipedia article about black holes.', 'https://en.wikipedia.org/', 'black holes'),
    ('Open the EPA page about how to recycle (recycling basics).', 'https://www.epa.gov/', 'recycling basics'),
    ('Open the Wikipedia article about Marie Curie.', 'https://en.wikipedia.org/', 'Marie Curie'),
    ('Search en.wikipedia.org for Alan Turing and open his article.', 'https://en.wikipedia.org/', 'Alan Turing'),
    ('Search Wikipedia for "Marie Curie" and open her article.', 'https://en.wikipedia.org/', 'Marie Curie'),
    ('Open the NOAA page about weather.', 'https://www.noaa.gov/', 'weather'),
    ('What is the price of the GitHub Team plan?', 'https://github.com/', 'Team plan'),
    ('Find the population of Tokyo on Wikipedia', 'https://www.bing.com/', 'Tokyo'),
])
def test_search_query(goal, url, query):
    assert search_query(goal, url) == query


def test_verdicts_and_questions():
    assert parse_verdict('YES') is True and parse_verdict(' no.') is False and parse_verdict('Maybe') is None
    assert wants_answer('What is the price of GitHub Team?') and not wants_answer('Open the Debian news page.')
    assert page_key('https://www.gov.uk/browse/driving/#x') == page_key('https://gov.uk/browse/driving')


def transition(step, kind, before, after, value=None):
    return {'action_id': f'a{step}', 'action_type': kind, 'value': value, 'before': {'url': before}, 'after': {'url': after}}


def success():
    return {'signals': {'outcome_label': 'SUCCESS'}, 'outcome_probabilities': {'SUCCESS': 0.9, 'FAILURE': 0.1}}


def test_back_and_forth_becomes_a_failure(tmp_path):
    """GOV.UK driving licence (web-v3 0-...-C): 14 clicks between two pages, every one judged SUCCESS."""
    s = Supervisor(ask=None, page=None)
    s.reset('Use GOV.UK to open the page for applying for your first provisional driving licence.', tmp_path,
            'https://www.gov.uk/')
    home, driving, tax = 'https://www.gov.uk/', 'https://www.gov.uk/browse/driving', \
        'https://www.gov.uk/browse/driving/vehicle-tax-mot-insurance'
    assert s.review_assessment(transition(0, 'CLICK', home, driving), success())['signals']['outcome_label'] == 'SUCCESS'
    assert s.review_assessment(transition(1, 'CLICK', driving, tax), success())['signals']['outcome_label'] == 'SUCCESS'
    verdict = s.review_assessment(transition(2, 'CLICK', tax, driving), success())
    assert verdict['signals']['outcome_label'] == 'FAILURE' and verdict['outcome_probabilities']['FAILURE'] == 1.0
    assert verdict['supervisor']['rule'] == 'revisit' and verdict['supervisor']['p1_outcome'] == 'SUCCESS'
    assert json.loads(sorted(tmp_path.glob('supervisor-*.json'))[-1].read_text())['rule'] == 'revisit'
    # the reason reaches the recovery note the actor reads next
    note = {'schema': 'task2.recovery_note.v3', 'text': 'FAILURE MONITOR: ...\nChoose your next action yourself from the current page.'}
    assert 'already been on this page' in s.advise(note)['text']
    # going back on purpose is not a loop
    s.reset('x', tmp_path, home)
    s.review_assessment(transition(0, 'CLICK', home, driving), success())
    assert s.review_assessment(transition(1, 'NAVIGATE', driving, home), success())['signals']['outcome_label'] == 'SUCCESS'


def test_scroll_streak_and_dead_page(tmp_path):
    """TED talks: 14 scrolls on the home page; NOAA: typing into about:blank."""
    s = Supervisor(ask=None, page=None)
    s.reset('Open the TED page that lists talks.', tmp_path, 'https://www.ted.com/')
    ted = 'https://www.ted.com/'
    labels = [s.review_assessment(transition(i, 'SCROLL', ted, ted, '{"down": true}'), success())['signals']['outcome_label']
              for i in range(4)]
    assert labels == ['SUCCESS', 'SUCCESS', 'FAILURE', 'FAILURE']
    s.reset('Open the NOAA page about weather.', tmp_path, 'https://www.noaa.gov/')
    verdict = s.review_assessment(transition(0, 'PRESS_KEY', 'https://search.usa.gov/x', 'about:blank', 'Enter'), success())
    assert verdict['supervisor']['rule'] == 'dead_page'


def test_confident_p1_failure_is_left_alone(tmp_path):
    s = Supervisor(ask=None, page=None)
    s.reset('x', tmp_path, 'https://a.org/')
    failed = {'signals': {'outcome_label': 'FAILURE'}, 'outcome_probabilities': {'SUCCESS': 0.01, 'FAILURE': 0.99}}
    assert s.review_assessment(transition(0, 'CLICK', 'https://a.org/', 'about:blank'), failed) is failed


class FakePage:
    def __init__(self, url, title):
        self.url, self.title, self.snapshots = url, title, 0

    def __call__(self, kind):
        if kind == 'snapshot':
            self.snapshots += 1
            return {'url': self.url, 'title': self.title, 'png': 'iVBORw0KGgo='}
        return {'url': self.url, 'title': self.title}


def test_stops_when_the_page_answers_the_task(tmp_path):
    asked = []
    page = FakePage('https://en.wikipedia.org/wiki/Special:Search?search=Marie+Curie', 'Search results - Wikipedia')

    def ask(request):
        asked.append(request)
        return 'YES' if 'wiki/Marie_Curie' in request['messages'][0]['content'][1]['text'] else 'NO'
    s = Supervisor(ask=ask, page=page)
    s.reset('Open the Wikipedia article about Marie Curie.', tmp_path, 'https://en.wikipedia.org/')
    assert s.check_after_step() is False and asked == []      # search results: not done, no model call needed
    page.url, page.title = 'https://en.wikipedia.org/wiki/Marie_(disambiguation)', 'Marie - Wikipedia'
    assert s.check_after_step() is False and len(asked) == 1
    assert s.check_after_step() is False and len(asked) == 1  # same page, actor did not say done: not asked again
    page.url, page.title = 'https://en.wikipedia.org/wiki/Marie_Curie', 'Marie Curie - Wikipedia'
    assert s.check_after_step() is True
    assert json.loads((tmp_path/'supervisor-complete.json').read_text())['text'] == 'Done — opened “Marie Curie - Wikipedia”.'
    assert asked[0]['plain'] is True and asked[0]['output_schema'] is None


def test_question_tasks_get_an_answer(tmp_path):
    page = FakePage('https://github.com/pricing', 'Pricing · GitHub')
    s = Supervisor(ask=lambda r: 'YES' if 'YES or NO' in r['messages'][0]['content'][1]['text'] else
                   'GitHub Team costs $4 per user per month.', page=page)
    s.reset('What is the price of the GitHub Team plan?', tmp_path, 'https://github.com/')
    assert s.check_after_step() is True
    assert s.complete['text'] == 'GitHub Team costs $4 per user per month.'


class Done:
    def __init__(self, success=True, text='Opened it.'):
        self.value = {'action': [{'done': {'success': success, 'text': text}}]}

    def model_dump(self, **_):
        return self.value


def test_premature_done_is_blocked(tmp_path):
    """jQuery API (web-v3 1-...-C): done on jquery.com before opening api.jquery.com."""
    s = Supervisor(ask=lambda r: 'NO', page=None)
    s.reset('Open the jQuery API documentation site.', tmp_path, 'https://jquery.com/')
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}
    reason = asyncio.run(s.check_done(Done(), image, {'url': 'https://jquery.com/', 'title': 'jQuery'}))
    assert 'not finished' in reason and s.complete is None
    blank = asyncio.run(s.check_done(Done(False), image, {'url': 'about:blank', 'title': ''}))
    assert 'blank' in blank
    s2 = Supervisor(ask=lambda r: 'YES', page=None)
    s2.reset('Open the jQuery API documentation site.', tmp_path, 'https://jquery.com/')
    assert asyncio.run(s2.check_done(Done(), image, {'url': 'https://api.jquery.com/', 'title': 'jQuery API'})) is None
    assert s2.complete == {'text': 'Opened it.', 'how': 'done_verified'}


@pytest.mark.skipif(not EPISODES.exists(), reason='recorded web-v3 episodes not available')
def test_recorded_loops_are_caught():
    """Replay the recorded trajectories of the looping failures through the supervisor's rules."""
    def replay(name):
        s = Supervisor(ask=None, page=None)
        directory = EPISODES/name
        first = json.loads((directory/'observation-0000.json').read_text())
        s.reset(json.loads((directory/'started.json').read_text())['block']['goal'], None, first['url'])
        for path in sorted(directory.glob('observation-*.json')):
            s.observed(json.loads(path.read_text()))
        rules = []
        for path in sorted(directory.glob('assessment-*.json')):
            record = json.loads(path.read_text())
            verdict = s.review_assessment(record['transition'], record['assessment'])
            rules.append((verdict.get('supervisor') or {}).get('rule'))
        return rules
    assert 'revisit' in replay('0-gov-uk-apply-driving-licence-C')
    assert 'scroll_streak' in replay('0-ted-talks-C')
