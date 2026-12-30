"""Configurations 2-5 of both agents: which parts run, the rule detector, separate memories and the analysis."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from web_agent.eval.task2 import ablation, live
from web_agent.eval.task2.assessment import recovery_note

sys.path.insert(0, str(Path(__file__).parent))  # the scripted agents of the neighbouring tests
import test_live_loop
import test_seeact_framework as seeact

ROOT = Path(__file__).resolve().parents[2]
V3 = {'recovery_mode': 'v3', 'memory_mode': 'experience', 'recovery_trigger_probability': .9, 'guard_regenerations': 2,
      'experience_memory': {'directory': 'store', 'threshold': .5, 'write': True}}
BLOCK_LINE = 'Repeating exactly that action will be blocked'
CLICK_A = 'ELEMENT: A\nACTION: CLICK\nVALUE: None'
CLICK_B = 'ELEMENT: B\nACTION: CLICK\nVALUE: None'


def compare_agents():
    spec = importlib.util.spec_from_file_location('compare_agents', ROOT/'scripts/compare_agents.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_six_configurations_per_agent():
    rows = [(c.number, c.detector, c.guard, c.memory) for c in ablation.CONFIGURATIONS.values()]
    assert rows[:6] == rows[6:] == [(1, None, False, False), (2, 'rules', True, False), (3, 'trained', False, False),
                                    (4, 'trained', False, True), (5, 'trained', True, False), (6, 'trained', True, True)]
    assert ablation.configuration('B', 'browser_use') == ablation.CONFIGURATIONS['A5']
    for system, agent in (('B', 'seeact'), ('T', 'browser_use'), ('A2', 'seeact'), ('X', 'browser_use')):
        with pytest.raises(ValueError):
            ablation.configuration(system, agent)


@pytest.mark.parametrize('system', ['A2', 'A3', 'A4', 'A5', 'C'])
def test_browser_use_runs_only_the_parts_of_its_configuration(tmp_path, monkeypatch, system):
    c = ablation.CONFIGURATIONS[system]
    r, issued, order = test_live_loop.run_loop(tmp_path, monkeypatch, system, .99, **V3)
    assert r['system'] == system and r['episode_id'].endswith('-'+system)
    assert ('assess', 'a0') in order if c.detector == 'trained' else 'assess' not in [k for k, _ in order]
    assert ('assessment' in r['model_calls']) == (c.detector == 'trained')
    assert (('memory', 'store') in order) == c.memory == ('memory_query' in r['model_calls'])
    assert (tmp_path/'episode'/'memory-0000.json').exists() == c.memory
    assert ('guard', c.guard) in order
    note = issued[1]['text']  # the page did not change after the typed text, so every detector reports a failure
    assert 'did not make progress' in note and (BLOCK_LINE in note) == c.guard
    assert ('learned confidence' in note) == (c.detector == 'trained')
    assert r['counters']['assessments'] == 1 and r['recovery_attempts'] == 2


@pytest.mark.parametrize('system', ['A2', 'A3', 'A4', 'A5'])
def test_reduced_configurations_need_the_v3_settings(tmp_path, monkeypatch, system):
    with pytest.raises(ValueError, match='v3'):
        test_live_loop.run_loop(tmp_path, monkeypatch, system, .99)


@pytest.mark.parametrize('system', ['S2', 'S3', 'S4', 'S5', 'T'])
def test_seeact_runs_only_the_parts_of_its_configuration(tmp_path, system):
    # Step 0 clicks A and nothing changes; step 1 proposes A again, then B if it is asked again.
    c = ablation.CONFIGURATIONS[system]
    sc = seeact.Scenario(tmp_path, turns=[CLICK_A, [CLICK_A, CLICK_B]], verdicts={0: ('FAILURE', .97)}, terminal_after=2,
                         elements=seeact.ELEMENTS[:2])  # no search box, so no options are offered
    calls = []
    model = sc.model
    sc.model = lambda op, **kw: (calls.append(op), model(op, **kw))[1]
    r = seeact_run(tmp_path, sc, system)
    assert r['system'] == system and r['episode_id'].endswith('-'+system)
    assert ('assess' in calls) == (c.detector == 'trained') and ('experience' in calls) == c.memory
    assert ('experience_write' in calls) == c.memory
    assert sc.executed[0] == ('CLICK', 'None', 'A')
    assert sc.executed[1] == ('CLICK', 'None', 'B' if c.guard else 'A')
    assert r['counters']['guard_blocks'] == int(c.guard) and r['counters']['guard_overrides'] == 0
    note = json.loads((tmp_path/'ep'/'note-0000.json').read_text())['text']
    assert (BLOCK_LINE in note) == c.guard and ('learned confidence' in note) == (c.detector == 'trained')


def seeact_run(tmp_path, scenario, system):
    import asyncio
    worker = lambda fn: SimpleNamespace(call=fn)
    block = {'task': 'cpanel-pricing', 'repeat_id': 0, 'browser_reset_seed': 0, 'goal': 'Open the cPanel pricing page.'}
    return asyncio.run(seeact.fw.seeact_framework_episode(
        block=block, root=tmp_path/'ep', browser_worker=worker(scenario.browser), model_worker=worker(scenario.model),
        seeact_worker=worker(scenario.seeact), settings=seeact.settings(tmp_path), system=system))


def test_failed_actions_stay_out_of_the_options_without_the_guard(tmp_path):
    # Opening the goal link failed; it must not be offered again even though nothing blocks it (configuration 3).
    facts = {'goal_links': [{'text': 'Pricing', 'href': 'https://a.org/pricing', 'visible': True},
                            {'text': 'Plans', 'href': 'https://a.org/plans', 'visible': True}]}
    sc = seeact.Scenario(tmp_path, turns=['ELEMENT: Z\nACTION: GOTO\nVALUE: https://a.org/pricing', CLICK_B],
                         verdicts={0: ('FAILURE', .97)}, facts=facts, terminal_after=2, choice='1')
    seeact_run(tmp_path, sc, 'S3')
    assert sc.executed[1][:2] == ('GOTO', 'https://a.org/plans')


def transition(n, action='CLICK', target='4', value=None, changed=True):
    return SimpleNamespace(action_type=action, target=target, value=value, phase='interaction_assessment', episode_id='e',
                           action_id=f'a{n}', incident_id=None, terminated=False, truncated=False,
                           before=SimpleNamespace(sha256=f's{n}'), after=SimpleNamespace(sha256=f's{n+1}' if changed else f's{n}'))


def test_rule_detector():
    detector = ablation.RuleDetector(live.same_action, live.page_path)
    judge = lambda t, before='https://a.org/x', after='https://a.org/x', identity='xp': detector.assess(
        t, identity=identity, url_before=before, url_after=after)['rule']
    assert judge(transition(0, changed=False)) == 'page_unchanged'
    assert judge(transition(1, changed=False), after='https://a.org/y') is None          # the address changed
    detector = ablation.RuleDetector(live.same_action, live.page_path)
    assert [judge(transition(n)) for n in range(3)] == [None, None, 'repeated_action']   # third time on this page
    assert judge(transition(3), identity='other') is None                                 # another element
    assert judge(transition(4), before='https://a.org/x?q=1') == 'repeated_action'        # a query is the same page
    assert judge(transition(5), before='https://a.org/new') is None                       # a new page starts again
    scroll = ablation.RuleDetector(live.same_action, live.page_path)
    results = [scroll.assess(transition(n, 'SCROLL', None, json.dumps({'down': d}, sort_keys=True)), identity=None,
                             url_before='u', url_after='u')['rule'] for n, d in enumerate((True, False, True, True))]
    assert results == [None, None, None, 'repeated_action']                               # directions counted apart
    result = scroll.assess(transition(9), identity='z', url_before='u', url_after='u')
    assert result['signals'] == {'outcome_label': 'SUCCESS'} and 'outcome_probabilities' not in result and result['model_calls'] == 0


def judged(t, label, p):
    return {'episode_id': 'e', 'action_id': t.action_id, 'incident_id': None, 'phase': t.phase, 'model_calls': 1,
            'signals': {'outcome_label': label, 'failure_type': 'NONE'}, 'outcome_probabilities': {'FAILURE': p, 'SUCCESS': 1-p}}


def test_repeat_rule_adds_failures_and_keeps_the_trained_output():
    rule = ablation.RepeatRule(live.same_action, live.page_path, 3)
    def step(n, label, p, page='https://a.org/x'):
        t = transition(n); a = judged(t, label, p)
        return a, rule.apply(a, t, identity='xp', url_before=page, url_after=page, gate=.9)
    # The IETF menu and TED scrolling of 2026-12-30: every step alone looks fine or uncertain.
    for n, (label, p) in enumerate((('SUCCESS', .36), ('SUCCESS', .33))):
        a, out = step(n, label, p); assert out is a
    a, out = step(2, 'SUCCESS', .45)
    assert out['signals']['outcome_label'] == 'FAILURE' and out['rule'] == 'repeated_action' and out['times_on_page'] == 3
    assert 'outcome_probabilities' not in out and out['trained']['outcome_probabilities']['FAILURE'] == .45
    assert out['trained']['signals']['outcome_label'] == 'SUCCESS' and a['signals']['outcome_label'] == 'SUCCESS'
    assert step(3, 'FAILURE', .65)[1]['rule'] == 'repeated_action'      # an uncertain failure would have been ignored
    a, out = step(4, 'FAILURE', .97); assert out is a                   # a confident one keeps its confidence
    a, out = step(5, 'SUCCESS', .1, 'https://a.org/new'); assert out is a
    for bad in (True, 1, '3'):
        with pytest.raises(ValueError):
            ablation.RepeatRule(live.same_action, live.page_path, bad)


@pytest.mark.parametrize('system', ['A', 'A2', 'A3', 'A4', 'A5', 'C'])
@pytest.mark.parametrize('rule', [None, 3])
def test_browser_use_repeat_rule_opens_recovery_on_the_third_time(tmp_path, monkeypatch, system, rule):
    monkeypatch.setattr(ablation.RuleDetector, 'REPEATS', 99)  # leave only the rule under test
    extra = dict(V3, **({'repeat_rule': rule} if rule else {}))
    r, issued, _ = test_live_loop.run_loop(tmp_path, monkeypatch, system, .01, acting=3, label='SUCCESS', **extra)
    trained = ablation.CONFIGURATIONS[system].detector == 'trained'
    assert r['counters'].get('repeat_failures', 0) == int(bool(rule) and trained)
    if trained:
        assert issued[1] is issued[2] is None and bool(issued[3]) == bool(rule)
        if rule:
            assert 'did not make progress' in issued[3]['text'] and 'learned confidence' not in issued[3]['text']
            assert 'Already done successfully' not in issued[3]['text']


@pytest.mark.parametrize('system', ['S3', 'S4', 'S5', 'T'])
@pytest.mark.parametrize('rule', [None, 3])
def test_seeact_repeat_rule_opens_recovery_on_the_third_time(tmp_path, monkeypatch, system, rule):
    sc = seeact.Scenario(tmp_path, turns=[CLICK_A, CLICK_A, CLICK_A, [CLICK_A, CLICK_B]], verdicts={}, terminal_after=4,
                         elements=seeact.ELEMENTS[:2])
    if rule:
        plain = seeact.settings
        monkeypatch.setattr(seeact, 'settings', lambda path: plain(path, repeat_rule=rule))
    r = seeact_run(tmp_path, sc, system)
    assert r['counters'].get('repeat_failures', 0) == int(bool(rule))
    assert (tmp_path/'ep'/'note-0002.json').exists() == bool(rule)
    # With the rule the third click opens recovery, whose only option here is to go back; without it the loop goes on.
    assert sc.executed[3][0] == ('GO BACK' if rule else 'CLICK')


def test_note_default_still_announces_the_block():
    t = transition(0)
    judged = {'episode_id': 'e', 'action_id': 'a0', 'incident_id': None, 'phase': t.phase, 'signals': {'outcome_label': 'FAILURE'}}
    assert BLOCK_LINE in recovery_note(t, judged)['text'] and BLOCK_LINE not in recovery_note(t, judged, guard=False)['text']


def test_freeze_six_configurations_with_separate_memories(tmp_path, monkeypatch):
    module = compare_agents()
    calibration = tmp_path/'manifest.json'; calibration.write_text('{"admission_threshold": 0.8}')
    monkeypatch.setattr(module, 'CALIBRATION', calibration)
    module.freeze(tmp_path/'run', 2, ['ted-talks'], ablation.AGENTS['browser_use'], 'qwen25_shared')
    plan = json.loads((tmp_path/'run/plan.json').read_text())
    order = [e['system'] for e in plan['episodes']]
    assert order == ['A', 'A2', 'A3', 'A4', 'A5', 'C', 'C', 'A5', 'A4', 'A3', 'A2', 'A']
    assert plan['model_backend'] == 'qwen25_shared' and plan['settings']['repeat_rule'] == 3
    assert {'src/web_agent/eval/task2/ablation.py', 'src/web_agent/eval/task2/shared_model.py'} <= set(plan['sources'])
    stores = {s: module.settings_for(plan, s)['experience_memory'] for s in ('A4', 'C')}
    assert stores['A4']['directory'] == str(tmp_path/'run/memory/A4') and stores['C']['directory'] == str(tmp_path/'run/memory/C')
    assert stores['C']['threshold'] == .8 and plan['settings']['experience_memory']['directory'] == str(tmp_path/'run/memory')
    for bad in (dict(only=['no-such-task']), dict(systems=('A', 'A')), dict(systems=('Q',)), dict(backend='x')):
        with pytest.raises(SystemExit):
            module.freeze(tmp_path/'bad', 1, **bad)
        assert not (tmp_path/'bad').exists()


def test_task_level_analysis(tmp_path, capsys):
    done = lambda ok: {'completion': ok, 'elapsed_seconds': 10, 'counters': {'guard_blocks': 1}}
    tasks = [f't{i}' for i in range(8)]
    split = {t: 'held_out' if i > 5 else 'development' for i, t in enumerate(tasks)}
    results = {}
    for i, t in enumerate(tasks):
        for r in (0, 1):
            results[(r, t, 'A')] = done(i == 7)
            results[(r, t, 'A5')] = done(i in (6, 7))
            results[(r, t, 'C')] = done(i < 6 or (i == 7 and r == 0))  # better on six tasks, worse on one
    del results[(1, 't0', 'C')]                                         # an unfinished task is left out
    block = ablation.analyse(results, ('A', 'A5', 'C'), split, 2)['browser_use']
    primary = block['comparisons']['all']['primary']
    assert (primary['tasks'], primary['better'], primary['worse'], primary['same']) == (7, 5, 1, 1)
    assert primary['sign_test_p'] == pytest.approx(2*(1+6)/2**6)
    assert block['comparisons']['held_out']['primary']['tasks'] == 2
    assert [e['baseline'] for e in block['comparisons']['all']['secondary']] == ['A5'] and 'holm_p' in block['comparisons']['all']['secondary'][0]
    row = block['configurations'][0]
    assert row['scopes']['all'] == {'episodes': 16, 'planned': 16, 'completed': 2, 'rate': .125, 'wilson_95': pytest.approx([.0350, .3602], abs=1e-3)}
    assert row['counters']['guard_blocks'] == {'total': 16, 'episodes': 16}
    ablation.print_analysis({'browser_use': block}); assert 'Holm p' in capsys.readouterr().out
    assert ablation.holm([.01, .04, .03, .5]) == pytest.approx([.04, .09, .09, .5])
    assert ablation.exact_sign_p(0, 0) == 1 and ablation.exact_sign_p(6, 0) == pytest.approx(.03125)


def test_trained_assessor_against_simple_rules_is_in_the_holm_family():
    done = lambda ok: {'completion': ok, 'elapsed_seconds': 1, 'counters': {}}
    tasks = [f't{i}' for i in range(8)]
    # 5 beats 2 on every task; 6 equals 5, so 6 beats 2 as well and ties with 5.
    results = {(r, t, s): done(s != 'A2') for r in (0, 1) for t in tasks for s in ('A2', 'A5', 'C')}
    tests = ablation.analyse(results, ('A2', 'A5', 'C'), dict.fromkeys(tasks, 'held_out'), 2)['browser_use']['comparisons']['all']['secondary']
    found = {(e['system'], e['baseline']): e for e in tests}
    assert set(found) == {('C', 'A2'), ('C', 'A5'), ('A5', 'A2')}
    e = found[('A5', 'A2')]
    assert (e['better'], e['worse'], e['tasks']) == (8, 0, 8) and e['holm_p'] == pytest.approx(3*2/2**8)
    only_full = ablation.analyse(results, ('A2', 'C'), dict.fromkeys(tasks, 'held_out'), 2)['browser_use']['comparisons']['all']['secondary']
    assert [(e['system'], e['baseline']) for e in only_full] == [('C', 'A2')]


def test_report_of_a_finished_six_configuration_run(tmp_path, monkeypatch, capsys):
    module = compare_agents()
    calibration = tmp_path/'manifest.json'; calibration.write_text('{"admission_threshold": 0.8}')
    monkeypatch.setattr(module, 'CALIBRATION', calibration)
    module.freeze(tmp_path/'run', 2, ['ted-talks', 'coursera-degrees'], ablation.AGENTS['seeact'])
    for e in json.loads((tmp_path/'run/plan.json').read_text())['episodes']:
        folder = module.folder_for(tmp_path/'run', e); folder.mkdir(parents=True)
        (folder/'result.json').write_text(json.dumps({'completion': e['system'] == 'T', 'elapsed_seconds': 1,
            'counters': {'executed_recoveries': 0, 'memory_exposures': 0}}))
    module.report(tmp_path/'run')
    report = json.loads((tmp_path/'run/report.json').read_text())
    tests = report['configurations']['seeact']['comparisons']['all']
    assert tests['primary']['better'] == 2 and len(tests['descriptive']) == 4
    pairs = [(e['system'], e['baseline']) for e in tests['secondary']]
    assert pairs == [('T', 'S2'), ('T', 'S3'), ('T', 'S4'), ('T', 'S5'), ('S5', 'S2')]
    assert report['seeact_pairs']['helped'] == 4 and '6 vs 1' in capsys.readouterr().out


def test_shared_actor_runs_the_frozen_base_and_restores_the_assessor(monkeypatch):
    torch = pytest.importorskip('torch'); peft = pytest.importorskip('peft')
    from web_agent.eval.task1 import qwen25_backends
    from web_agent.eval.task2.shared_model import SharedQwen25Actor
    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(4, 4))
    x = torch.randn(2, 4); plain = base(x).detach()
    model = peft.get_peft_model(base, peft.LoraConfig(r=2, target_modules=['0'], init_lora_weights=False))
    model.eval().requires_grad_(False)
    adapted = model(x)
    monkeypatch.setattr(qwen25_backends, 'qwen25_generation_config', lambda paths: SimpleNamespace())
    monkeypatch.setattr(torch, 'autocast', lambda *a, **k: __import__('contextlib').nullcontext())  # numbers are compared on the CPU
    actor = SharedQwen25Actor(SimpleNamespace(model=SimpleNamespace(encoder=SimpleNamespace(model=model)), processor=None), {})
    with actor.generation_context():
        assert torch.equal(actor.model(x), plain)
    assert torch.equal(model(x), adapted) and not torch.equal(adapted, plain)
    actor.assert_adapter_state()                     # LoRA active again and nothing trainable
    with pytest.raises(RuntimeError):
        with actor.generation_context():
            raise RuntimeError('generation failed')
    actor.assert_adapter_state()
    model.base_model.disable_adapter_layers()
    with pytest.raises(ValueError):
        actor.assert_adapter_state()


def test_only_long_prompts_run_the_feed_forward_in_blocks(monkeypatch):
    torch = pytest.importorskip('torch')
    from web_agent.eval.task2 import shared_model
    monkeypatch.setattr(shared_model, 'LONG_PROMPT', 6); monkeypatch.setattr(shared_model, 'BLOCK', 4)
    seen, mlp = [], torch.nn.Linear(3, 3)
    plain = mlp.forward
    mlp.forward = lambda hidden: (seen.append(hidden.shape[1]), plain(hidden))[1]
    shared_model.run_long_feed_forward_in_blocks([SimpleNamespace(mlp=mlp)])
    x = torch.randn(1, 10, 3)
    assert torch.allclose(mlp(x), plain(x)) and seen == [4, 4, 2]
    seen.clear(); assert torch.equal(mlp(x[:, :6]), plain(x[:, :6])) and seen == [6]
