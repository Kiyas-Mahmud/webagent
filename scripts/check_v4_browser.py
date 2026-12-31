"""WebFARM v4 parts in the real Browser Use loop on real websites, with a scripted model (no GPU).

  .task2-assets/browser-use-env/bin/python scripts/check_v4_browser.py OUT_DIR [scenario ...]

Checks that each part acts at the right moment. It says nothing about how often the
real model solves a task.
"""
import asyncio
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
os.chdir(ROOT)
os.environ['ANONYMIZED_TELEMETRY'] = 'false'
os.environ['BROWSER_USE_CONFIG_DIR'] = str(ROOT/'.task2-assets/browser-use-config')
from web_agent.eval.task2 import webfarm_v4  # noqa: E402
from web_agent.eval.task2.campaign import BROWSER_PYTHON  # noqa: E402
from web_agent.eval.task2.ipc import Worker  # noqa: E402

GOV, DEBIAN = 'https://www.gov.uk/browse/driving', 'https://www.debian.org'


def go(url):
    return {'navigate': {'url': url, 'new_tab': False}}


def done(success=True):
    return {'done': {'text': 'finished', 'success': success}}


class Model:
    """Answers from a list. `picks`: replies to the option questions, `says`: to the finish question."""

    def __init__(self, acts, picks=(), says=(), failed=()):
        self.acts, self.picks, self.says, self.failed = list(acts), list(picks), list(says), set(failed)
        self.asked, self.stored = [], []

    def call(self, op, **kw):
        if op == 'reset':
            return {}
        if op == 'generate':
            text = json.dumps(kw['request']['messages'], ensure_ascii=False)
            if kw['request'].get('plain'):
                kind, queue = ('finish', self.says) if 'YES or NO' in text else ('options', self.picks)
                self.asked.append((kind, kw['request']['messages'][0]['content'][-1]['text']))
                if queue and callable(queue[0]):
                    return {'raw_response': queue.pop(0)(self.asked[-1][1]), 'limit_hit': False}
                return {'raw_response': queue.pop(0) if queue else ('NO' if kind == 'finish' else '1'), 'limit_hit': False}
            self.asked.append(('act', (kw['request'].get('previous_proposal_rejection') or {}).get('stage')))
            act = self.acts.pop(0) if self.acts else done(False)
            if callable(act):
                act = act(text)
            answer = act if isinstance(act, str) else json.dumps({'evaluation_previous_goal': '', 'memory': '', 'next_goal': '', 'action': [act]})
            return {'raw_response': answer, 'limit_hit': False}
        if op == 'assess':
            t = kw['transition']; bad = int(t['action_id'][1:]) in self.failed
            return {'phase': t['phase'], 'episode_id': t['episode_id'], 'action_id': t['action_id'], 'incident_id': t['incident_id'],
                    'signals': {'outcome_label': 'FAILURE' if bad else 'SUCCESS'}, 'outcome_probabilities': {'FAILURE': .97 if bad else .2, 'SUCCESS': .03 if bad else .8}}
        if op == 'experience':
            self.stored.append(('query', kw['url'], kw.get('scope'))); return {'vector': [.1], 'store_probability': .9, 'examples': [], 'candidates': []}
        if op == 'experience_write':
            self.stored.append(('write', kw['record'])); return {'memory_id': 'm', 'store_size': 1}
        raise AssertionError(op)


def field(prompt):
    """Click the first listed text input."""
    return {'click': {'index': int(re.search(r'\[(\d+)\]<input', prompt).group(1))}}


def click(text):
    """Click the first listed link whose text starts like this, as the model would: by index."""
    def act(prompt):
        found = re.search(r'\[(\d+)\]<a[^\[]*?>\\n(?:\\t)*'+re.escape(text), prompt)
        if not found:
            raise RuntimeError(f'link {text!r} is not listed')
        return {'click': {'index': int(found.group(1))}}
    return act


SCENARIOS = {}


def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn


@scenario
async def exact_link(run):
    m = Model([go(DEBIAN+'/project/news'), done()], picks=['1'])
    r, folder = await run('debian-news', 'C', m)
    check('a wrong finish is refused by the exact link and the option leads to the target', r['completion'] and r['counters']['finish_refused'] == 1)
    check('  and the episode ends in the step that reaches it', r['agent_steps'] == 2)
    check('  without a model question', not [a for a in m.asked if a[0] == 'finish'])


@scenario
async def insisting(run):
    m = Model([go(DEBIAN+'/project/news'), done(), done()], picks=['0', '1'])
    r, _ = await run('debian-news', 'A5', m)
    check('saying done twice does not end the episode', r['completion'] and r['counters']['finish_overrides'] == 0)


@scenario
async def same_without_finish_check(run):
    r, _ = await run('debian-news', 'A2', Model([go(DEBIAN+'/project/news'), done()]))
    check('configuration 2 (simple rules) may stop where it wants', not r['completion'] and r['stop_reason'] == 'agent_done' and 'finish_checks' not in r['counters'])
    r, _ = await run('debian-news', 'A4', Model([go(DEBIAN+'/project/news'), done()]))
    check('configuration 4 (no guard) too', not r['completion'] and r['stop_reason'] == 'agent_done')


@scenario
async def giving_up_and_limit(run):
    m = Model([done(False), done(False), done(False), done(False)], picks=['3', '3', '3', '3'])
    r, _ = await run('ietf-about', 'C', m)
    check('giving up is refused at most 3 times', r['counters']['finish_refused'] == 3 and r['stop_reason'] == 'agent_done')
    m = Model([go('https://www.ietf.org/technologies/'), done()], says=['YES'])
    r, _ = await run('ietf-process-rfcs', 'C', m)
    question = [a[1] for a in m.asked if a[0] == 'finish']
    check('YES lets it stop; the question shows page and task, not the rule', r['stop_reason'] == 'agent_done' and len(question) == 1 and 'ietf.org/technologies' in question[0])


@scenario
async def circles(run):
    tax = GOV+'/vehicle-tax-mot-insurance'
    m = Model([go(GOV), click('Vehicle tax'), go(GOV), click('Vehicle tax'), go(GOV)], picks=['1'])
    r, folder = await run('gov-uk-apply-driving-licence', 'A5', m)
    note = json.loads((folder/'note-0004.json').read_text())
    choice = [json.loads(p.read_text()) for p in sorted(folder.glob('*choice.json'))][0]
    print('   options:', [o['label'][:110] for o in choice['options']])
    check('the third arrival opens recovery', 'come to this page 3 times' in note['text'])
    check('  names the way already taken', 'Vehicle tax' in note['text'].split('Already opened')[1].split('\n')[0])
    check('  and does not offer it again', not any(tax in json.dumps(o['action']) for o in choice['options']))


@scenario
async def circles_guard(run):
    m = Model([go(GOV), click('Vehicle tax'), go(GOV), click('Vehicle tax'), go(GOV), click('Vehicle tax'), {'scroll': {'down': True, 'pages': 1.0}}], picks=['0'])
    r, folder = await run('gov-uk-apply-driving-licence', 'A5', m)
    check('the guard blocks clicking the same way a third time', r['counters']['guard_blocks'] >= 1)


@scenario
async def memory(run):
    a = Model([go(GOV), go(GOV+'/driving-licences')])
    r, folder = await run('gov-uk-state-pension-age', 'C', a, steps=3)
    check('pages of a task are kept', r['counters'].get('pages_kept') == 2)
    b = Model([{'scroll': {'down': True, 'pages': 1.0}}], failed=[0], picks=['0'])
    r, folder = await run('gov-uk-apply-driving-licence', 'C', b, steps=2)
    note = json.loads((folder/'note-0000.json').read_text()); known = [l for l in note['facts']['goal_links'] if l.get('known')]
    print('   known pages offered:', [(l['text'], l['href'], l['score']) for l in known])
    check('another task of the site is offered them', bool(known) and 'earlier task on this site' in note['text'])
    c = Model([{'scroll': {'down': True, 'pages': 1.0}}], failed=[0], picks=['0'])
    r, folder = await run('gov-uk-state-pension-age', 'C', c, steps=2, repeat=1)
    note = json.loads((folder/'note-0000.json').read_text())
    check('the same task in repeat 2 is not', not any(l.get('known') for l in note['facts']['goal_links']))
    d = Model([{'scroll': {'down': True, 'pages': 1.0}}], failed=[0], picks=['0'])
    r, folder = await run('gov-uk-apply-driving-licence', 'A5', d, steps=2)
    note = json.loads((folder/'note-0000.json').read_text())
    check('configuration 5 (no memory) is not', not any(l.get('known') for l in note['facts']['goal_links']) and not d.stored)


@scenario
async def repair(run):
    broken = '{"memory": "scrolling", "next_goal": "Scroll down 720px", "plan_update": ["Scroll down 720px"]}'
    m = Model([{'scroll': {'down': True, 'pages': 720.0}}, broken, {'navigate': DEBIAN+'/News/'}])
    r, folder = await run('debian-news', 'A', m)
    scroll = json.loads((folder/'action-0000.json').read_text())['native_output']['action'][0]
    check('720 pages becomes one page, a missing action is asked again, a bare address is accepted',
          r['completion'] and scroll['scroll']['pages'] == 1.0 and r['counters']['format_retries'] == 1)
    m = Model([{'DoneAction': {'text': 'x', 'success': True}}])
    r, _ = await run('debian-news', 'A', m, repeat=1)
    check('DoneAction is understood; the agent alone gets no finish check', r['stop_reason'] == 'agent_done' and r['agent_steps'] == 1)


@scenario
async def target_on_the_last_step(run):
    # The last step can only be `done`, so the last chance to arrive is the step before it.
    r, _ = await run('debian-news', 'A', Model([go(DEBIAN+'/News/')]), steps=2)
    check('arriving on the target ends the episode at once', r['completion'] and r['agent_steps'] == 1)
    r, folder = await run('github-pricing', 'A2', Model([click('Pricing')]), steps=3)
    check('  also by a click', r['completion'] and r['agent_steps'] == 1)


@scenario
async def enter_opens_target(run):
    # The page opens some 0.3 s after Enter: the score has to wait for it (2 episodes lost on 2026-12-31).
    typed = lambda prompt: {'input': {'index': field(prompt)['click']['index'], 'text': 'serendipity', 'clear': True}}
    r, _ = await run('wiktionary-wiki-serendipity', 'A', Model([typed, {'send_keys': {'keys': 'Enter'}}]))
    check('a search that opens the target ends the episode in the same step', r['completion'] and r['agent_steps'] == 2)


@scenario
async def search(run):
    # Judged a failure by the (scripted) assessor: clicking into the search field, then a scroll.
    m = Model([field, {'scroll': {'down': True, 'pages': .5}}], failed=[0, 1], picks=['1', '1', '1'])
    r, folder = await run('wikipedia-wiki-black-hole', 'A5', m)
    check('a click into a text field opens no recovery', not (folder/'note-0000.json').exists() and r['counters'].get('focus_clicks') == 1)
    offered = [a[1] for a in m.asked if a[0] == 'options']
    check('  the search option names the subject only', any("'black holes'" in o for o in offered) and not any('box black' in o for o in offered))


@scenario
async def slow_results(run):
    which = lambda text: str(next(int(n) for n, line in re.findall(r'\n(\d+)\. (.*)', text) if 'earch this site' in line or 'Press Enter' in line))
    m = Model([{'scroll': {'down': True, 'pages': .3}}], failed=[0], picks=[which]*4)
    m.picks = [which, which, '1']
    r, folder = await run('epa-climate-change', 'A3', m)
    results = [json.loads(f.read_text()) for f in folder.glob('results-facts-*.json')]
    print('   offered on the results page:', [l['href'] for f in results for l in f['goal_links']])
    check('results that load late are offered and lead to the target', r['completion'] and bool(results) and bool(results[0]['goal_links']))


@scenario
async def last_step(run):
    m = Model([{'scroll': {'down': True, 'pages': 1.0}}, done(False)])
    r, _ = await run('debian-news', 'C', m, steps=2)
    check('the forced done of the last step is not refused', r['stop_reason'] == 'agent_done' and 'finish_checks' not in r['counters'])


results = []


def check(what, ok):
    results.append(bool(ok)); print(('PASS ' if ok else 'FAIL ')+what, flush=True)


async def main(out, names):
    from web_agent.eval.task2.live import episode
    out.mkdir(parents=True, exist_ok=False)
    tasks = {t['id']: t for t in json.loads((ROOT/'configs/eval/task2/web_tasks_v3.json').read_text())['tasks']}
    base = json.loads((ROOT/'configs/eval/task2/qwen25_v1.json').read_text())['settings']

    async def one(name):
        browser = Worker(BROWSER_PYTHON, 'web_agent.eval.task2.web_worker', [out/name/'browser'], out/f'{name}.log',
                         env={'PLAYWRIGHT_BROWSERS_PATH': '/home/aiub/kiyas/table2-inputs/miniwob-browsers'})
        count = 0

        async def run(task, system, model, steps=15, repeat=0):
            nonlocal count
            count += 1
            settings = dict(base, max_agent_steps=steps, memory_mode='experience', repeat_rule=3, v4=webfarm_v4.frozen(),
                            experience_memory={'directory': str(out/name/'memory'/system), 'threshold': .8, 'write': True})
            settings['budget'] = dict(base['budget'], max_executor_requests=15)
            folder = out/name/f'{count}-{task}-{system}'
            block = {'task': task, 'repeat_id': repeat, 'browser_reset_seed': 0, 'goal': tasks[task]['goal']}
            # The worker keeps one screenshot folder per episode id: a task may run once per configuration and repeat.
            return await episode(system=system, block=block, root=folder, browser_worker=browser, model_worker=model, settings=settings), folder
        print(f'--- {name}', flush=True)
        try:
            await asyncio.wait_for(SCENARIOS[name](run), 100)
        except Exception as exc:
            check(f'{name}: {type(exc).__name__}: {str(exc)[-600:]}', False)
        finally:
            browser.close()
    for name in names or SCENARIOS:
        await one(name)
    print(f'{sum(results)}/{len(results)} checks passed', flush=True)
    os._exit(0 if all(results) else 1)


if __name__ == '__main__':
    import logging
    logging.disable(logging.WARNING)
    asyncio.run(main(Path(sys.argv[1]).resolve(), sys.argv[2:]))
