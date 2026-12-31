"""Error rates of the WebFARM v4 finish check on correct and on wrong pages.

  pages --out DIR [--runs RUN ...]       opens the pages (browser only, no GPU)
  judge DIR                              asks the frozen actor about each page (needs a free GPU)

Correct pages: the target page of each task that has one address. Wrong pages: every
page on which an agent said "done, successful", from configs/eval/task2/v4_wrong_finishes.json
or from the given runs. The harness stops an
episode by itself on the target page, so the runs alone cannot show how often the check
would refuse a correct finish; this script measures it. Use development tasks only.
"""
import argparse
import base64
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
TASKS = ROOT/'configs/eval/task2/web_tasks_v3.json'
WRONG = ROOT/'configs/eval/task2/v4_wrong_finishes.json'


def wrong_pages(runs):
    if not runs:
        return [(p['task'], p['url']) for p in json.loads(WRONG.read_text())['pages']]
    found = set()
    for run in runs:
        for path in sorted(Path(run).glob('episodes/*/result.json')):
            result = json.loads(path.read_text())
            if result['completion'] or result['stop_reason'] != 'agent_done':
                continue
            last = sorted(path.parent.glob('action-*.json'))[-1]
            actions = (json.loads(last.read_text()).get('native_output') or {}).get('action') or [{}]
            if (actions[0].get('done') or {}).get('success'):
                found.add((result['block']['task'], json.loads((path.parent/last.name.replace('action', 'score')).read_text())['url']))
    return sorted(found)


def pages(out, runs):
    from playwright.sync_api import sync_playwright
    from web_agent.eval.task2.web_worker import CHROME, USER_AGENT, page_facts, screenshot, task_complete
    out.mkdir(parents=True, exist_ok=False)
    suite = json.loads(TASKS.read_text()); tasks = {t['id']: t for t in suite['tasks']}
    jobs = [('correct', i, 'https://'+(t['success'].get('page') or t['success'].get('page_prefix') or t['success'].get('site')))
            for i, t in tasks.items() if 'query' not in t['success']] + [('wrong', i, u) for i, u in wrong_pages(runs) if u.startswith('http')]
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        context = browser.new_context(viewport=suite['viewport'], user_agent=USER_AGENT, locale='en-US')
        for n, (kind, task, url) in enumerate(jobs):
            page = context.new_page()
            try:
                page.goto(url, wait_until='domcontentloaded', timeout=30000); page.wait_for_timeout(1500)
                if task_complete(tasks[task]['success'], page.url) != (kind == 'correct'):
                    raise RuntimeError('page redirected to '+page.url)
                screenshot(page, out/f'{n:03d}.png')
                rows.append({'kind': kind, 'task': task, 'goal': tasks[task]['goal'], 'image': f'{n:03d}.png',
                             'facts': page_facts(page, tasks[task]['goal'], 'v4', allowed_domains=tasks[task]['allowed_domains'])})
            except Exception as exc:
                print('skipped', kind, task, str(exc).splitlines()[0][:120], flush=True)
            page.close()
    (out/'pages.json').write_text(json.dumps(rows, indent=1)+'\n')
    print({k: sum(r['kind'] == k for r in rows) for k in ('correct', 'wrong')})


def judge(out, backend):
    from web_agent.eval.task2 import finish_check, page_match
    from web_agent.eval.task2.ipc import Worker
    rows = json.loads((out/'pages.json').read_text())
    worker = Worker(ROOT/'.venv/bin/python', 'web_agent.eval.task2.model_worker', [backend], out/'model.log')
    try:
        worker.call('initialize', timeout=1200)
        for r in rows:
            image = 'data:image/png;base64,'+base64.b64encode((out/r['image']).read_bytes()).decode()
            text = finish_check.question(r['goal'], r['facts'])
            request = {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': image}}, {'type': 'text', 'text': text}]}],
                       'output_schema': None, 'advice': None, 'plain': True}
            r['raw_response'] = worker.call('generate', request=request)['raw_response']
            r['exact_link'] = page_match.exact_link(r['facts']) is not None
            r['refused'] = r['exact_link'] or finish_check.confirmed(r['raw_response']) is False
            print(f"{r['kind']:8s}{'refused' if r['refused'] else 'allowed':9s}{r['task']}", flush=True)
    finally:
        worker.close()
    summary = {k: {'pages': len(x), 'refused': sum(r['refused'] for r in x), 'by_exact_link': sum(r['exact_link'] for r in x)}
               for k in ('correct', 'wrong') for x in [[r for r in rows if r['kind'] == k]]}
    (out/'finish_check.json').write_text(json.dumps({'summary': summary, 'pages': rows}, indent=1)+'\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('pages'); p.add_argument('--out', type=Path, required=True); p.add_argument('--runs', nargs='+')
    j = sub.add_parser('judge'); j.add_argument('dir', type=Path); j.add_argument('--backend', default='qwen25_shared')
    args = parser.parse_args()
    pages(args.out, args.runs) if args.command == 'pages' else judge(args.dir, args.backend)
