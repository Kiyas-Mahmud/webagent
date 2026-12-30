"""Benchmarks for WARD's fast actor and its completion check, on recorded web-v3 episodes.

  actor  — replays recorded actor requests (``actor-*-started.json``) against the vLLM actor and compares
           with the frozen 4-bit actor's recorded answers (``actor-*-raw.json``): latency, tokens/s, valid
           JSON, same action type, same target (index / URL / text).
  judge  — the supervisor's YES/NO completion question on recorded screenshots: positives are the pages
           where the hidden URL rule ended an episode (target reached); negatives are start pages and
           the pages of failed episodes. Reports precision / recall.

Run in any env with the repo on PYTHONPATH (no GPU needed here; the server does the work):
  PYTHONPATH=src python scripts/webfarm_bench_actor.py actor --n 60
  PYTHONPATH=src python scripts/webfarm_bench_actor.py judge
"""
import argparse
import base64
import json
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from webfarm_browser.actor_client import VllmActor            # noqa: E402
from webfarm_browser.repair import repair_actor_output         # noqa: E402
from webfarm_browser.supervisor import judge_text, page_key, parse_verdict, pre_verdict   # noqa: E402

RUN = ROOT/'.task2-assets/comparison/web-v3'


def parsed(raw, schema):
    text, _ = repair_actor_output(raw, schema)
    try:
        value = json.loads(text)
        action = value['action'][0]
        (name, params), = action.items()
        return name, params
    except Exception:
        return None


def same_target(a, b):
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] == 'done':
        return a[1].get('success') == b[1].get('success')
    for key in ('index', 'url', 'text', 'keys'):
        if key in a[1] or key in b[1]:
            return a[1].get(key) == b[1].get(key)
    return True


def actor(args):
    client = VllmActor()
    calls = []
    for episode in sorted((RUN/'episodes').iterdir()):
        for started in sorted(episode.glob('actor-*-started.json')):
            raw = started.with_name(started.name.replace('-started', '-raw'))
            if raw.exists() and not started.with_name(started.name.replace('-started', '-choice')).exists():
                calls.append((started, raw))
    random.Random(7).shuffle(calls)
    calls = calls[:args.n]
    rows = []
    for i, (started, raw) in enumerate(calls):
        request = json.loads(started.read_text())['request']
        recorded = json.loads(raw.read_text())
        t = time.monotonic()
        result = client.generate(request)
        seconds = time.monotonic() - t
        mine, theirs = parsed(result['raw_response'], request['output_schema']), parsed(recorded['raw_response'], request['output_schema'])
        rows.append({'call': f'{started.parent.name}/{started.name}', 'seconds': seconds, 'tokens': result['token_count'],
                     'prompt_tokens': result['prompt_tokens'], 'recorded_seconds': recorded.get('latency_seconds'),
                     'recorded_tokens': recorded.get('token_count'), 'valid': mine is not None,
                     'recorded_valid': theirs is not None,
                     'same_type': mine is not None and theirs is not None and mine[0] == theirs[0],
                     'same_target': same_target(mine, theirs), 'mine': mine, 'theirs': theirs})
        print(f"{i+1}/{len(calls)} {seconds:5.1f}s tok={result['token_count']} type={rows[-1]['same_type']} "
              f"target={rows[-1]['same_target']} {mine and mine[0]} vs {theirs and theirs[0]}", flush=True)
    both = [r for r in rows if r['recorded_valid']]
    secs = sorted(r['seconds'] for r in rows)
    summary = {
        'n': len(rows), 'p50_seconds': statistics.median(secs), 'p90_seconds': secs[int(0.9*(len(secs)-1))],
        'decode_tok_per_s_median': statistics.median(r['tokens']/r['seconds'] for r in rows if r['tokens']),
        'recorded_p50_seconds': statistics.median(r['recorded_seconds'] for r in rows if r['recorded_seconds']),
        'valid': sum(r['valid'] for r in rows)/len(rows),
        'same_type': sum(r['same_type'] for r in both)/len(both),
        'same_target': sum(r['same_target'] for r in both)/len(both),
    }
    print(json.dumps(summary, indent=1))
    out = Path(args.out or ROOT/'results/webfarm_browser/bench_actor.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1))


def screenshots():
    """(episode, goal, observation, image path, label) for the judge benchmark."""
    images = {d.name: d for d in (RUN/'browser').glob('*/*') if d.is_dir()}
    for episode in sorted((RUN/'episodes').iterdir()):
        started, result = episode/'started.json', episode/'result.json'
        if not (started.exists() and result.exists()):
            continue
        info, result = json.loads(started.read_text()), json.loads(result.read_text())
        root = images.get(info['episode_id'])
        if root is None:
            continue
        goal = info['block']['goal']
        observations = sorted(episode.glob('observation-*.json'))
        last = json.loads(observations[-1].read_text())
        first = json.loads(observations[0].read_text())
        if result['completion'] and not last['url'].startswith('about:'):
            yield episode.name, goal, first['url'], last, root/last['image'], True
        if len(observations) > 2:
            yield episode.name, goal, first['url'], first, root/first['image'], False
        if result['completion']:
            # hard negatives: pages on the way (search results, menus), not the start and not the target
            for path in observations[1:-1]:
                middle = json.loads(path.read_text())
                if page_key(middle['url']) not in (page_key(first['url']), page_key(last['url'])) \
                        and not middle['url'].startswith('about:'):
                    yield episode.name, goal, first['url'], middle, root/middle['image'], False
                    break
        if not result['completion'] and len(observations) > 3:
            middle = json.loads(observations[len(observations)//2].read_text())
            yield episode.name, goal, first['url'], middle, root/middle['image'], False


def judge(args):
    client = VllmActor()
    rows = []
    for name, goal, start, obs, path, label in screenshots():
        if not path.exists():
            continue
        early = pre_verdict(goal, obs['url'], start)
        if early:
            rows.append({'episode': name, 'url': obs['url'], 'label': label, 'verdict': False, 'raw': early,
                         'seconds': 0.0, 'rule': True})
            continue
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()}}
        request = {'messages': [{'role': 'user', 'content': [image, {'type': 'text', 'text': judge_text(goal, obs['url'], '')}]}],
                   'output_schema': None, 'advice': None, 'plain': True}
        t = time.monotonic()
        raw = client.generate(request, max_tokens=4)['raw_response']
        verdict = parse_verdict(raw)
        rows.append({'episode': name, 'url': obs['url'], 'label': label, 'verdict': verdict, 'raw': raw,
                     'seconds': time.monotonic() - t, 'rule': False})
        print(f"{'POS' if label else 'neg'} {verdict} {time.monotonic()-t:4.2f}s {name} {obs['url'][:70]}", flush=True)
    tp = sum(r['label'] and r['verdict'] is True for r in rows)
    fp = sum((not r['label']) and r['verdict'] is True for r in rows)
    fn = sum(r['label'] and r['verdict'] is not True for r in rows)
    tn = sum((not r['label']) and r['verdict'] is not True for r in rows)
    summary = {'n': len(rows), 'positives': tp+fn, 'negatives': fp+tn, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
               'precision': tp/max(1, tp+fp), 'recall': tp/max(1, tp+fn),
               'p50_seconds': statistics.median(r['seconds'] for r in rows if not r['rule']),
               'decided_by_rule': sum(r['rule'] for r in rows)}
    print(json.dumps(summary, indent=1))
    out = Path(args.out or ROOT/'results/webfarm_browser/bench_judge.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('what', choices=['actor', 'judge'])
    parser.add_argument('--n', type=int, default=60)
    parser.add_argument('--out')
    args = parser.parse_args()
    {'actor': actor, 'judge': judge}[args.what](args)
