"""WebFARM v4: output repair, link ranking, finish check, page returns and site memory."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from web_agent.eval.task2 import ablation, finish_check, live, output_repair, page_match, webfarm_v4
from web_agent.eval.task2.assessment import recovery_note
from web_agent.eval.task2.model_worker import native_messages
from web_agent.eval.task2.native_model import LocalInternVL
from web_agent.eval.task2.site_pages import SitePages
from web_agent.memory.experience import ExperienceMemory, advice


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


HERE = Path(__file__).parent
loops, seeact, rules = load('v4_loop', HERE/'test_live_loop.py'), load('v4_seeact', HERE/'test_seeact_framework.py'), load('v4_rules', HERE/'test_ablation.py')


# --- output repair -------------------------------------------------------------------------------

@pytest.mark.parametrize('action,fixed', [
    ({'DoneAction': {'text': 'x', 'success': True}}, {'done': {'text': 'x', 'success': True}}),
    ({'click': {'click': 453}}, {'click': {'index': 453}}),
    ({'click': 7}, {'click': {'index': 7}}),
    ({'send_keys': 'Enter'}, {'send_keys': {'keys': 'Enter'}}),
    ({'scroll': {'down': True, 'pages': 720.0}}, {'scroll': {'down': True, 'pages': 1.0}}),        # pixels
    ({'scroll': {'down': True, 'pages': 50}}, {'scroll': {'down': True, 'pages': 10.0}}),
    ({'scroll': {'down': False, 'pages': 90000}}, {'scroll': {'down': False, 'pages': 10.0}}),
])
def test_unambiguous_slips_are_repaired(action, fixed):
    answer, repairs = output_repair.repair({'action': [action]})
    assert answer['action'] == [fixed] and len(repairs) == 1


@pytest.mark.parametrize('action', [{'click': {'index': 4}}, {'scroll': {'down': True, 'pages': 1.5}}, {'fly': {'to': 'x'}}, {'go_back': {}}, {'click': None}])
def test_valid_and_unknown_actions_are_left_alone(action):
    assert output_repair.repair({'action': [action]}) == ({'action': [action]}, [])
    assert output_repair.repair({'memory': 'no action'}) == ({'memory': 'no action'}, [])


class Output:
    """Stands in for Browser Use's strict output model: the names of the actions are checked."""
    def __init__(self, value):
        self.action = [SimpleNamespace(model_dump=lambda _a=a, **kw: _a) for a in value['action']]
        self.value = value

    def model_dump(self, **kw):
        return self.value

    @staticmethod
    def model_json_schema():
        return {'type': 'object'}

    @staticmethod
    def model_validate(value, strict=True):
        if any(set(a) - {'done', 'click', 'navigate', 'scroll'} for a in value['action']):
            raise ValueError('unknown action')
        return Output(value)


def actor_with(tmp_path, monkeypatch, replies):
    views = ModuleType('browser_use.llm.views'); views.ChatInvokeCompletion = lambda **kw: SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, 'browser_use.llm.views', views)
    requests, replies = [], list(replies)

    class Worker:
        def call(self, op, request):
            requests.append(request)
            reply = replies.pop(0)
            return {'raw_response': reply if isinstance(reply, str) else json.dumps(reply), 'limit_hit': False}
    return LocalInternVL(Worker(), tmp_path, live.Budget()), requests


def test_unreadable_answer_is_asked_again_once(tmp_path, monkeypatch):
    actor, requests = actor_with(tmp_path, monkeypatch, [{'memory': 'forgot'}, {'action': [{'click': {'index': 3}}]}])
    actor.output_repair = True
    assert asyncio.run(actor.ainvoke([], Output)).completion.value['action'] == [{'click': {'index': 3}}]
    assert actor.budget.calls == {'actor': 1, 'actor_format': 1} and actor.format_retries == 1
    text = native_messages(requests[1])[0][-1]['content'][0]['text']
    assert 'no "action" list' in text and '"index": 12' in text
    actor, _ = actor_with(tmp_path/'b', monkeypatch, [{'memory': 'forgot'}, {'memory': 'again'}])
    (tmp_path/'b').mkdir(); actor.output_repair = True
    with pytest.raises(ValueError, match='action list'):
        asyncio.run(actor.ainvoke([], Output))


def test_broken_later_action_does_not_lose_the_first(tmp_path, monkeypatch):
    actor, _ = actor_with(tmp_path, monkeypatch, [{'action': [{'scroll': {'down': True}}, {'fly': {}}]}])
    actor.output_repair = True
    assert asyncio.run(actor.ainvoke([], Output)).completion.value['action'] == [{'scroll': {'down': True}}]
    assert output_repair.format_feedback('{"action": [{"cl', 'x').startswith('Your answer was cut off')


# --- ranking -------------------------------------------------------------------------------------

def link(text, href):
    return {'text': text, 'href': href, 'visible': True}


CC = [link('Attribution 4.0 International license', 'https://creativecommons.org/licenses/by/4.0/'),
      link('CC Licenses', 'https://creativecommons.org/cc-licenses/'), link('Blog', 'https://creativecommons.org/blog/')]


def test_ranking_prefers_the_link_that_names_the_page():
    goal = 'Open the Creative Commons page that explains the CC licenses.'
    assert page_match.rank(goal, CC, 'https://creativecommons.org/')[0]['href'].endswith('/cc-licenses/')
    wiki = [link('Photosynthesis (disambiguation)', 'https://en.wikipedia.org/wiki/Photosynthesis_(disambiguation)'),
            link('Photosynthesis', 'https://en.wikipedia.org/wiki/Photosynthesis')]
    assert page_match.rank('Open the Wikipedia article about photosynthesis.', wiki, 'https://en.wikipedia.org/')[0]['href'].endswith('/Photosynthesis')
    about = [link('Contact', 'https://www.ietf.org/contact/'), link('About', 'https://www.ietf.org/about/')]
    assert page_match.rank('Open the page that explains what the IETF is (About the IETF).', about, 'https://www.ietf.org/')[0]['text'] == 'About'
    named = [link('Red Hat Enterprise Linux', 'https://www.redhat.com/en/rhel'), link('What is Linux?', 'https://www.redhat.com/en/topics/linux/what-is-linux')]
    assert page_match.rank('Find the Red Hat article titled "What is Linux?" and open it.', named, 'https://www.redhat.com/')[0]['score'] == 1.0


def test_search_text_is_short_and_without_duplicates():
    assert page_match.search_query('Open the EPA page about how to recycle (recycling basics).', 'https://www.epa.gov/') == 'recycle basics'
    assert page_match.search_query('Search for "black holes" on arXiv.', 'https://arxiv.org/') == 'black holes'


# --- finish check --------------------------------------------------------------------------------

def test_exact_link_refuses_only_when_the_open_page_does_not_fit():
    goal = 'Open the Creative Commons page that explains the CC licenses.'
    def facts(url, title):
        links, score = page_match.rank_with_page(goal, CC, url, title)
        return {'goal_links': links, 'page_score': score, 'url': url, 'title': title}
    wrong = facts('https://creativecommons.org/licenses/by/4.0/', 'Deed - Attribution 4.0 International - Creative Commons')
    assert page_match.exact_link(wrong)['text'] == 'CC Licenses' and 'fits the task better' in finish_check.refusal('better_link', wrong)['text']
    assert page_match.exact_link(facts('https://creativecommons.org/cc-licenses/', 'CC Licenses - Creative Commons')) is None
    assert page_match.exact_link({}) is None and page_match.exact_link({'goal_links': [{'score': 1.0}]}) is None  # v3 facts have no page score


@pytest.mark.parametrize('raw,said', [('YES', True), ('No.', False), ('no, it is a list', False), ('maybe', None), ('', None)])
def test_reply_of_the_check(raw, said):
    assert finish_check.confirmed(raw) is said


def test_question_never_contains_the_completion_rule():
    text = finish_check.question('Open the Debian news page.', {'url': 'https://www.debian.org/project/news', 'title': 'Page not found',
                                                               'goal_links': [link('News', 'https://www.debian.org/News/')]})
    assert 'Page not found' in text and "'News'" in text and text.endswith('YES or NO.')


NOTE = {'schema': 'task2.recovery_note.v3', 'text': 'FINISH CHECK: not finished', 'facts': {}}
DONE = {'action': [{'done': {'text': 'x', 'success': True}}]}


def test_refused_finish_offers_options_and_does_not_give_in(tmp_path, monkeypatch):
    option = {'label': 'Open News', 'action': {'navigate': {'url': 'https://a.org/n'}}}
    async def refuse(completion, messages, prefix):
        return NOTE, ('context', [option])
    actor, _ = actor_with(tmp_path, monkeypatch, [DONE, '1'])                       # picks the option
    actor.finish_check = refuse
    assert asyncio.run(actor.ainvoke([], Output)).completion.value['action'] == [option['action']] and actor.option_choices == 1
    (tmp_path/'b').mkdir()
    actor, requests = actor_with(tmp_path/'b', monkeypatch, [DONE, '0', DONE, '1'])  # turns the options down, says done again: must pick
    actor.finish_check = refuse
    assert asyncio.run(actor.ainvoke([], Output)).completion.value['action'] == [option['action']] and actor.finish_overrides == 0
    assert requests[2]['previous_proposal_rejection'] == {'stage': 'finish_check', 'reason': NOTE['text']}
    asked = [json.dumps(r['messages']) for r in (requests[1], requests[3])]
    assert '0. None of these' in asked[0] and '0. None of these' not in asked[1]
    (tmp_path/'c').mkdir()
    actor, _ = actor_with(tmp_path/'c', monkeypatch, [DONE, DONE])                      # nothing to offer: it may stop
    async def refuse_bare(completion, messages, prefix):
        return NOTE, None
    actor.finish_check = refuse_bare
    assert 'done' in asyncio.run(actor.ainvoke([], Output)).completion.value['action'][0] and actor.finish_overrides == 1


def v4_settings(tmp_path, **extra):
    return dict(recovery_mode='v3', memory_mode='experience', recovery_trigger_probability=.9, repeat_rule=3, recovery_options=True,
                experience_memory={'directory': str(tmp_path/'memory'), 'write': True}, v4=webfarm_v4.frozen(), **extra)


def test_each_part_belongs_to_its_configurations(tmp_path):
    parts = {}
    for system, config in ablation.CONFIGURATIONS.items():
        p = webfarm_v4.Parts(v4_settings(tmp_path), config, episode_id='e', goal='g')
        parts.setdefault(config.number, set()).add((p.output_repair, p.link_ranking, p.unchanged, p.returns, p.finish_limit, p.site_memory))
        assert p.search_steps == (config.number > 1) and p.focus_clicks == (config.number > 2)
    assert parts == {1: {(True, False, False, None, 0, False)}, 2: {(True, True, False, None, 0, False)}, 3: {(True, True, True, 3, 0, False)},
                     4: {(True, True, True, 3, 0, True)}, 5: {(True, True, True, 3, 3, False)}, 6: {(True, True, True, 3, 3, True)}}


def test_without_the_switches_everything_is_v3(tmp_path):
    for config in ablation.CONFIGURATIONS.values():
        p = webfarm_v4.Parts({}, config, episode_id='e', goal='g')
        assert not (p.output_repair or p.link_ranking or p.unchanged or p.returns or p.finish_limit or p.site_memory or p.search_steps or p.focus_clicks)
        assert p.facts_request('u') == {} and p.memory_request('https://a.org/x', 'https://a.org/') == {'url': 'https://a.org/'}
    with pytest.raises(ValueError):
        webfarm_v4.Parts({'v4': {'finish_check': True}}, config, episode_id='e', goal='g')
    assert webfarm_v4.frozen(['page_returns'])['page_returns'] is None and webfarm_v4.frozen(['finish_check'])['finish_check'] is False
    with pytest.raises(ValueError):
        webfarm_v4.frozen(['memory'])


# --- going round in circles ----------------------------------------------------------------------

def test_third_arrival_is_a_failure_and_blocks_the_ways_already_taken():
    rule = ablation.RepeatRule(live.same_action, live.page_path, 3, unchanged=True, returns=3)
    hub, tax = 'https://www.gov.uk/browse/driving', 'https://www.gov.uk/browse/driving/tax'
    def go(n, before, after, who, p=.3):
        t = rules.transition(n, target=who)
        return rule.apply(rules.judged(t, 'SUCCESS', p), t, identity=who, url_before=before, url_after=after, gate=.9, label=f"click '{who}'")
    out = [go(0, hub, tax, 'Tax'), go(1, tax, hub, 'Driving'), go(2, hub, tax, 'Tax'), go(3, tax, hub+'?x=1', 'Driving')]
    assert [o.get('rule') for o in out] == [None, None, None, 'returned_page'] and out[3]['arrivals'] == 3
    assert 'outcome_probabilities' not in out[3] and out[3]['trained']['outcome_probabilities']['FAILURE'] == .3
    assert [a['label'] for a in rule.opened_from(hub)] == ["click 'Tax'"]           # taken twice, listed once
    blocked = []
    added = webfarm_v4.block_failed(blocked, {'action_type': 'CLICK', 'target': 'Driving', 'value': None, 'xpath': 'Driving'}, label='x',
                                    url=hub, assessment=out[3], page_changed=True, detector=rule)
    assert added == 2 and blocked[0]['xpath'] == 'Tax'
    assert live.same_action(blocked[1], {'action_type': 'NAVIGATE', 'target': None, 'value': tax}, None)   # nor by its address
    t = SimpleNamespace(**vars(rules.transition(3)), value_=None)
    note = recovery_note(t, out[3], opened=["click 'Tax'"])['text']
    assert 'come to this page 3 times' in note and "click 'Tax'" in note and 'Opening those again' in note
    assert 'will be blocked' not in recovery_note(t, out[3], opened=["click 'Tax'"], guard=False)['text']


def test_unchanged_page_counts_only_when_switched_on():
    t = rules.transition(0, changed=False)
    ask = lambda **kw: ablation.RepeatRule(live.same_action, live.page_path, 3, **kw).apply(
        rules.judged(t, 'SUCCESS', .1), t, identity='x', url_before='u', url_after='u', gate=.9).get('rule')
    assert ask() is None and ask(unchanged=True) == 'page_unchanged'


# --- memory --------------------------------------------------------------------------------------

def test_site_pages_come_from_other_tasks_of_the_same_site(tmp_path):
    pages = SitePages(tmp_path/'m')
    assert pages.known('https://a.org/', goal='g', episode_id='e') == []
    assert pages.add('https://www.a.org/docs#top', 'Docs | A', start_url='https://a.org/', goal='g1', episode_id='e1')
    assert not pages.add('https://a.org/', 'Home', start_url='https://a.org/', goal='g1', episode_id='e1')
    assert not pages.add('https://a.org/x', 'Page not found', start_url='https://a.org/', goal='g1', episode_id='e1') and not pages.add('about:blank', 'x', start_url='https://a.org/', goal='g', episode_id='e')
    assert [p['href'] for p in pages.known('https://a.org/start', goal='g2', episode_id='e2')] == ['https://www.a.org/docs']
    assert pages.known('https://a.org/', goal='g1', episode_id='second-repeat') == []       # never the task's own pages
    assert pages.known('https://b.org/', goal='g2', episode_id='e2') == []


def record(goal, page, element=None, episode='old'):
    return {'episode_id': episode, 'incident_id': 'i', 'task_goal': goal, 'page_url': page, 'failure_type': None, 'strategy': None, 'resolved': True,
            'failed_action': {'action_type': 'SCROLL', 'element': element, 'value': None},
            'recovery_attempts': [{'action_type': 'NAVIGATE', 'element': None, 'value': 'https://a.org/b', 'assessed_outcome': 'SUCCESS', 'led_to': 'https://a.org/b'}]}


def test_failure_records_are_found_across_the_site_but_not_for_the_same_task(tmp_path):
    memory = ExperienceMemory(tmp_path, threshold=.8, checkpoint_sha256='c')
    v = np.ones(768)
    menu = {'tag': 'a', 'text': 'Menu', 'attributes': {}}
    for r in (record('same goal', 'https://a.org/x'), record('g2', 'https://www.a.org/x'), record('g3', 'https://a.org/y', menu),
              record('g4', 'https://a.org/z'), record('g5', 'https://b.org/x')):
        memory.add(r, v)
    hits = memory.query(v, current_episode='now', current_controls=[{'text': 'Menu', 'name': None}], current_url='https://www.a.org/x',
                        current_goal='same goal', scope='site')
    assert [(h.record['task_goal'], h.exclusion_reason) for h in hits[:2]] == [('g2', None), ('g3', None)] and not hits[2].admitted
    shown = [advice(h) for h in hits if h.admitted]
    assert 'other_page' not in shown[0] and shown[1]['other_page'] and shown[0]['recovery_attempts'][0]['led_to'] == 'https://a.org/b'
    old = memory.query(v, current_episode='now', current_controls=[], current_url='https://a.org/x')
    assert {h.exclusion_reason for h in old} == {'NO_RECORDED_ELEMENT'}                     # v3 behaviour is unchanged


# --- both loops ----------------------------------------------------------------------------------

@pytest.mark.parametrize('system', ['A', 'A2', 'A3', 'A4', 'A5', 'C'])
def test_browser_use_loop_runs_every_configuration_with_v4(tmp_path, monkeypatch, system):
    r, _, _ = loops.run_loop(tmp_path, monkeypatch, system, .99, **v4_settings(tmp_path))
    c = r['counters']
    assert ('finish_overrides' in c) == (system in ('A5', 'C')) and 'output_repairs' in c
    assert (tmp_path/'episode'/'note-0000.json').exists() == (system != 'A')


FACTS = {'goal_links': [{'text': 'Pricing', 'href': 'https://a.org/pricing', 'visible': True, 'score': 1.0}], 'page_score': 0.0, 'title': 'Home'}
STOP = 'ELEMENT: Z\nACTION: TERMINATE\nVALUE: None'


def seeact_v4(tmp_path, scenario, system):
    return asyncio.run(seeact.fw.seeact_framework_episode(
        block={'task': 't', 'repeat_id': 0, 'browser_reset_seed': 0, 'goal': 'Open the cPanel pricing page.'}, root=tmp_path/'ep', system=system,
        browser_worker=SimpleNamespace(call=scenario.browser), model_worker=SimpleNamespace(call=scenario.model),
        seeact_worker=SimpleNamespace(call=scenario.seeact), settings=dict(seeact.settings(tmp_path), v4=webfarm_v4.frozen(), repeat_rule=3)))


@pytest.mark.parametrize('system,checked', [('S2', False), ('S3', False), ('S4', False), ('S5', True), ('T', True)])
def test_seeact_finish_is_checked_only_with_the_guard_of_webfarm(tmp_path, system, checked):
    sc = seeact.Scenario(tmp_path, turns=[STOP, STOP], verdicts={}, facts=FACTS, terminal_after=1 if checked else None)
    r = seeact_v4(tmp_path, sc, system)
    assert r['completion'] is checked and r['counters'].get('finish_refused', 0) == int(checked)
    assert sc.executed[0][:2] == (('GOTO', 'https://a.org/pricing') if checked else ('TERMINATE', 'None'))


def test_seeact_finish_confirmed_by_the_model_stops(tmp_path):
    sc = seeact.Scenario(tmp_path, turns=[STOP], verdicts={}, facts=dict(FACTS, page_score=.9))
    model = sc.model
    sc.model = lambda op, **kw: {'raw_response': 'YES', 'limit_hit': False} if op == 'generate' and 'YES or NO' in json.dumps(kw['request']) else model(op, **kw)
    r = seeact_v4(tmp_path, sc, 'T')
    assert r['stop_reason'] == 'agent_done' and r['counters']['finish_checks'] == 1 and r['model_calls']['finish_check'] == 1


@pytest.mark.parametrize('done,facts,last,expected', [
    ({'text': 'x', 'success': False}, FACTS, False, 'gave_up'),
    ({'text': 'x', 'success': True}, FACTS, False, 'better_link'),
    ({'text': 'x', 'success': True}, dict(FACTS, page_score=.9), False, 'not_confirmed'),
    ({'text': 'x', 'success': False}, FACTS, True, None),       # the last step can only be `done`
])
def test_browser_use_finish_check(tmp_path, monkeypatch, done, facts, last, expected):
    seen, asked = [], []

    class Checked(LocalInternVL):
        async def ready(self):
            await super().ready()
            if self.finish_check and not seen:
                self.last_step = last
                completion = SimpleNamespace(action=[SimpleNamespace(model_dump=lambda **kw: {'done': done})])
                seen.append(await self.finish_check(completion, [], self.output/'actor-x'))

        async def ask(self, messages, text):
            assert 'YES or NO' in text
            return {'raw_response': 'NO'}
    monkeypatch.setattr(live, 'LocalInternVL', Checked)
    kept = loops.live.asyncio.to_thread

    async def to_thread(fn, *args, **kw):
        if args and args[0] == 'facts':
            asked.append((kw['ranking'], kw['known'], kw['exclude']))
            return dict(facts, url='https://a.org/')
        return await kept(fn, *args, **kw)
    monkeypatch.setattr(live.asyncio, 'to_thread', to_thread)
    settings = dict(v4_settings(tmp_path), recovery_options=False)
    r, _, _ = loops.run_loop(tmp_path, monkeypatch, 'C', .1, label='SUCCESS', **settings)
    assert asked[:1] in ([], [('v4', [], [])]) and all(e == (['https://a.org/'] if expected != 'gave_up' else []) for _, _, e in asked[1:])
    if expected is None:
        assert seen == [None] and 'finish_checks' not in r['counters']
    else:
        note, offer = seen[0]
        assert note['finish_check'] == expected and offer is None and r['counters']['finish_refused'] == 1
        assert r['model_calls'].get('finish_check', 0) == (expected == 'not_confirmed')


class Page:
    """A page with fixed links for the browser worker's facts."""
    url = 'https://a.org/hub'

    def __init__(self, *links):
        self.links = [link(t, h) for t, h in links]

    def title(self):
        return 'Hub'

    def evaluate(self, script):
        return {'links': self.links, 'searches': [], 'field': None, 'scroll_y': 0, 'viewport_h': 1, 'page_h': 1, 'at_top': True, 'at_bottom': True}


def test_facts_leave_out_wrong_pages_and_links_the_browser_refuses():
    from web_agent.eval.task2.web_worker import page_facts
    page = Page(('Pricing', 'https://a.org/pricing/'), ('Pricing', 'https://www.linkedin.com/pricing'), ('Pricing plans', 'https://a.org/plans'))
    ask = lambda **kw: [l['href'] for l in page_facts(page, 'Open the pricing page.', 'v4', allowed_domains=['*.a.org'], **kw)['goal_links']]
    assert ask() == ['https://a.org/pricing/', 'https://a.org/plans']
    assert ask(exclude=['https://www.a.org/pricing']) == ['https://a.org/plans']
    known = [{'text': 'Pricing | A company', 'href': 'https://a.org/pricing', 'visible': True, 'known': True}]
    links = page_facts(Page(), 'Open the pricing page.', 'v4', known)['goal_links']
    assert [(l['href'], l['score'], l['known']) for l in links] == [('https://a.org/pricing', 1.0, True)]          # one row per page, best title part
    assert 'title' not in page_facts(page, 'Open the pricing page.')                                          # v3 facts are unchanged


def test_page_refused_as_finish_is_not_offered_again(tmp_path):
    p = webfarm_v4.Parts(v4_settings(tmp_path), ablation.CONFIGURATIONS['C'], episode_id='e', goal='g')
    p.wrong.append('https://a.org/x')
    assert p.facts_request('https://a.org/', ['https://a.org/y'])['exclude'] == ['https://a.org/x', 'https://a.org/y']
    assert p.facts_request('https://a.org/')['exclude'] == ['https://a.org/x']                                # the loop exclusion was for one call
    assert p.memory_request('about:blank', 'https://a.org/')['url'] == 'https://a.org/'


def test_quoted_search_text_is_not_a_page_name():
    goal = 'Search GOV.UK for "renew passport" and open the page about renewing an adult passport.'
    assert page_match.phrase(goal) is None and 'adult' in [w for w, _ in page_match.goal_words(goal, 'https://www.gov.uk/')]
    assert page_match.search_query(goal, 'https://www.gov.uk/') == 'renew passport'
    assert page_match.phrase("Open the 'About Yale' page.") == 'About Yale'
    assert page_match.phrase('Find the Red Hat article titled "What is Linux?" and open it.') == 'What is Linux?'
    assert page_match.phrase("Open NASA's A to Z list of missions.") is None and page_match.phrase("Open the World's Children's page.") is None


def test_memory_of_a_site_covers_its_other_hosts(tmp_path):
    pages = SitePages(tmp_path/'m')
    assert pages.add('https://api.jquery.com/on/', '.on() | jQuery API', start_url='https://jquery.com/', goal='g1', episode_id='e1')
    assert [p['href'] for p in pages.known('https://jquery.com/', goal='g2', episode_id='e2')] == ['https://api.jquery.com/on/']
    memory = ExperienceMemory(tmp_path/'x', threshold=.8, checkpoint_sha256='c')
    menu = {'tag': 'a', 'text': 'Menu', 'attributes': {}}
    memory.add(dict(record('g1', 'https://api.jquery.com/on/', menu), start_url='https://jquery.com/'), np.ones(768))
    hits = memory.query(np.ones(768), current_episode='now', current_controls=[{'text': 'Menu', 'name': None}], current_url='https://jquery.com/download/',
                        start_url='https://jquery.com/', current_goal='g2', scope='site')
    assert [h.exclusion_reason for h in hits] == [None]


def test_seeact_cannot_stop_by_insisting(tmp_path):
    sc = seeact.Scenario(tmp_path, turns=[STOP], verdicts={}, facts=FACTS, terminal_after=1)
    model, choices = sc.model, iter(['0', '1'])
    def answer(op, **kw):
        if op == 'generate' and 'Recovery options for the next action' in json.dumps(kw['request']['messages']):
            return {'raw_response': next(choices), 'limit_hit': False}
        if op == 'generate' and 'FINISH CHECK' in json.dumps(kw['request']['messages'][-1]):
            return {'raw_response': STOP, 'limit_hit': False}
        return model(op, **kw)
    sc.model = answer
    r = seeact_v4(tmp_path, sc, 'T')
    assert sc.executed == [('GOTO', 'https://a.org/pricing', None)] and r['completion'] and 'finish_overrides' not in r['counters']


@pytest.mark.parametrize('goal,url,queries', [
    ('Use the search box to open the Wikipedia article about black holes.', 'https://en.wikipedia.org/', ['black holes']),
    ('Find the MDN reference page of the CSS property justify-content.', 'https://developer.mozilla.org/', ['justify-content', 'MDN CSS property justify content']),
    ('Search the PHP manual for the function array_map and open its page.', 'https://www.php.net/', ['array_map']),
    ('Open the USPS page about Priority Mail (not Priority Mail Express).', 'https://www.usps.com/', ['Priority Mail']),
    ("Open the Let's Encrypt statistics page.", 'https://letsencrypt.org/', ['statistics']),
    ('On Bible Gateway, look up the passage John 3 in the King James Version (KJV).', 'https://www.biblegateway.com/', ['passage John 3 King James Version', 'James Version']),
    ('Open the page that explains what the IETF is (About the IETF).', 'https://www.ietf.org/', [])])
def test_search_texts_name_the_subject(goal, url, queries):
    assert page_match.search_queries(goal, url) == queries
    assert page_match.search_query(goal, url, len(queries)) == ''


def test_search_steps_change_the_text_and_leave_out_opened_pages(tmp_path):
    goal, url, old = 'Open the MDN page about the Fetch API.', 'https://developer.mozilla.org/', lambda g, u: 'old'
    p = webfarm_v4.Parts(v4_settings(tmp_path), ablation.CONFIGURATIONS['A2'], episode_id='e', goal=goal)
    assert p.query(goal, url, old) == 'MDN Fetch API'
    p.searches = 1
    assert p.query(goal, url, old) == 'Fetch API'
    p.executed({'action_type': 'NAVIGATE', 'value': 'https://a.org/x'}); p.executed({'action_type': 'CLICK', 'value': None})
    assert p.facts_request(url)['exclude'] == ['https://a.org/x'] and 'settle' not in p.facts_request(url) and p.facts_request(url, results=True)['settle']
    assert webfarm_v4.Parts({}, ablation.CONFIGURATIONS['A2'], episode_id='e', goal=goal).query(goal, url, old) == 'old'


def test_only_the_trained_verdict_on_a_text_field_click_is_put_aside(tmp_path):
    p = webfarm_v4.Parts(v4_settings(tmp_path), ablation.CONFIGURATIONS['C'], episode_id='e', goal='g')
    failure, click = {'signals': {'outcome_label': 'FAILURE'}}, {'action_type': 'CLICK', 'target': '5'}
    field = lambda **a: {'tag': 'input', 'attributes': a}
    assert p.focus_click(failure, click, field(type='search')) and p.focus_click(failure, click, field())
    assert not p.focus_click(dict(failure, rule='page_unchanged'), click, field()) and not p.focus_click({'signals': {'outcome_label': 'SUCCESS'}}, click, field())
    assert not p.focus_click(failure, click, field(type='submit')) and not p.focus_click(failure, click, {'tag': 'a'}) and not p.focus_click(failure, click, None)
    assert not p.focus_click(failure, {'action_type': 'TYPE', 'target': '5'}, field())
    assert not p.focus_click(failure, {'action_type': 'CLICK', 'target': 'input type="submit"|go'}, field())


def test_done_after_a_guard_retry_is_checked_too(tmp_path, monkeypatch):
    option = {'label': 'x', 'action': {'navigate': {'url': 'https://a.org/x', 'new_tab': False}}}
    other = json.dumps({'action': [{'navigate': {'url': 'https://a.org/bad', 'new_tab': False}}]})
    actor, requests = actor_with(tmp_path, monkeypatch, [other, DONE, '1'])
    async def guard(completion):
        return 'tried' if 'bad' in json.dumps(completion.model_dump(exclude_none=True)) else None
    async def check(completion, messages, prefix):
        return (NOTE, ('context', [option])) if 'done' in completion.model_dump(exclude_none=True)['action'][0] else None
    actor.guard, actor.finish_check, actor.guard_regenerations = guard, check, 2
    assert asyncio.run(actor.ainvoke([], Output)).completion.value['action'] == [option['action']]
    assert actor.guard_blocks == 1 and actor.finish_overrides == 0 and len(requests) == 3


class FakePage:
    """A page whose navigation is committed after `commit` waits (never when None)."""

    def __init__(self, commit):
        self.commit, self.waits, self.handlers, self.main_frame = commit, 0, {}, object()

    def on(self, name, handler):
        self.handlers[name] = handler

    def wait_for_timeout(self, ms):
        self.waits += 1
        if self.waits == self.commit:
            self.handlers['framenavigated'](self.main_frame)


def navigation(commit):
    from types import SimpleNamespace
    from web_agent.eval.task2.web_worker import PendingNavigations
    handlers, page = {}, FakePage(commit)
    pending = PendingNavigations(SimpleNamespace(on=lambda name, handler: handlers.__setitem__(name, handler)))
    handlers['page'](page)
    request = SimpleNamespace(is_navigation_request=lambda: True, frame=SimpleNamespace(parent_frame=None, page=page))
    return pending, page, handlers, request


def test_score_waits_for_a_navigation_under_way():
    pending, page, handlers, request = navigation(commit=4)
    pending.wait(lambda: page)
    assert page.waits == 0                         # nothing under way: no delay
    handlers['request'](request); pending.wait(lambda: page)
    assert page.waits == 4 and not pending.open


def test_score_wait_ends_when_the_navigation_fails_or_never_comes():
    pending, page, handlers, request = navigation(commit=None)
    handlers['request'](request); handlers['requestfailed'](request); pending.wait(lambda: page)
    assert page.waits == 0
    handlers['request'](request); pending.wait(lambda: page, limit=1.0)
    first = page.waits; pending.wait(lambda: page, limit=1.0)
    assert first >= 19 and page.waits == first     # a download is waited for once


@pytest.mark.parametrize('goal,site,title,kept', [
    ('Open the WHO fact sheet about diabetes.', 'https://www.who.int/', 'Fact sheets', True),
    ('Open the WHO fact sheet about diabetes.', 'https://www.who.int/', 'Malaria', False),
    ("Find the Let's Encrypt documentation page about rate limits.", 'https://letsencrypt.org/', "Documentation - Let's Encrypt", True),
    ('Open the arXiv list of recent papers in Mathematics (math).', 'https://arxiv.org/', 'Computer Science', False),
    ('Find the MDN reference page of the HTTP status code 404 Not Found.', 'https://developer.mozilla.org/', 'CSS properties - CSS | MDN', False),
    ('Open the Hugging Face page about tasks.', 'https://huggingface.co/', 'Hugging Face', False),  # only the name of the site
])
def test_memory_offers_only_pages_about_the_task(goal, site, title, kept):
    known = [{'text': title, 'href': site+'x', 'visible': True, 'known': True}]
    assert bool(page_match.fitting_memory(goal, known, site)) is kept


def test_a_page_from_memory_is_offered_once_and_takes_no_place_of_a_link():
    links = [{'text': f'Rate limits {n}', 'href': f'https://a.org/{n}', 'visible': True} for n in ('one', 'two', 'three', 'four')]
    known = [{'text': 'Documentation', 'href': 'https://a.org/docs'+tail, 'visible': True, 'known': True} for tail in ('?show=2000', '', '?page=2')]
    found, _ = page_match.rank_with_page('Find the documentation page about rate limits.', links+known, 'https://a.org/', 'Home')
    assert len([l for l in found if not l.get('known')]) == 3
    assert [l['href'] for l in found if l.get('known')] == ['https://a.org/docs']
