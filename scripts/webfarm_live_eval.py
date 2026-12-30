"""Run a set of tasks live through a running WebFARM Browser server and report what happened.

The server must be running with the live agent (``python -m webfarm_browser``); its token in
``WEBFARM_TOKEN``. Each task is started like the UI does it (WS ``start``), its events are collected until
``session.finished``, and the run directory is read for timing (actor calls, supervisor checks).

  WEBFARM_TOKEN=... python scripts/webfarm_live_eval.py --port 8765 [--only 1,3]
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import statistics
import time
import urllib.request

import websockets

ROOT = Path(__file__).resolve().parents[1]

# (goal, start page). 1-9 are the research tasks WARD failed or looped on in web-v3 (system C or A);
# 10-12 are open-web tasks with no recorded run.
TASKS = [
    ('Open the Wikipedia article about Marie Curie.', 'https://en.wikipedia.org/wiki/Main_Page'),
    ('Use the search box to open the Wikipedia article about black holes.', 'https://en.wikipedia.org/wiki/Main_Page'),
    ('Use GOV.UK to open the page for applying for your first provisional driving licence.', 'https://www.gov.uk/'),
    ('Open the TED page that lists talks.', 'https://www.ted.com/'),
    ('Open the NOAA page about weather.', 'https://www.noaa.gov/'),
    ('Open the EPA page about how to recycle (recycling basics).', 'https://www.epa.gov/'),
    ('Open the Debian news page.', 'https://www.debian.org/'),
    ('Open the jQuery API documentation site.', 'https://jquery.com/'),
    ('Open the IETF page about RFCs.', 'https://www.ietf.org/'),
    ('What is the price of the GitHub Team plan per user per month?', 'https://github.com/pricing'),
    ('Find the population of Tokyo on Wikipedia.', 'https://en.wikipedia.org/wiki/Main_Page'),
    ('Open the downloads page of the official Python website.', 'https://www.python.org/'),
]


def health(base, token):
    with urllib.request.urlopen(f'{base}/api/health?token={token}', timeout=5) as response:
        return json.loads(response.read())


def timing(run_dir):
    actor = []
    for raw in sorted(run_dir.glob('actor-*-raw.json')):
        value = json.loads(raw.read_text())
        if value.get('latency_seconds'):
            actor.append(value['latency_seconds'])
    judges = [json.loads(p.read_text()) for p in sorted(run_dir.glob('supervisor-*.json'))]
    result = json.loads((run_dir/'result.json').read_text()) if (run_dir/'result.json').exists() else {}
    return {'actor_calls': len(actor), 'actor_p50': statistics.median(actor) if actor else None,
            'judge_calls': sum(j['kind'] == 'judge' and j.get('raw') is not None for j in judges),
            'overrides': [j['rule'] for j in judges if j['kind'] == 'override'],
            'done_blocked': sum(j['kind'] == 'done_blocked' for j in judges),
            'repairs': sum(bool(json.loads(p.read_text()).get('repairs')) for p in run_dir.glob('actor-*-raw.json')),
            'stop_reason': result.get('stop_reason'), 'elapsed': result.get('elapsed_seconds'),
            'steps': result.get('agent_steps')}


async def run_task(base, token, home, goal, start_url, deadline):
    async with websockets.connect(f"{base.replace('http', 'ws')}/ws?token={token}", max_size=None) as socket:
        await socket.send(json.dumps({'cmd': 'start', 'goal': goal, 'start_url': start_url}))
        session, messages, last_url, finished = None, [], None, None
        started = time.monotonic()
        while time.monotonic() - started < deadline:
            raw = await asyncio.wait_for(socket.recv(), timeout=deadline)
            if isinstance(raw, bytes):
                continue
            event = json.loads(raw)
            if event.get('type') == 'error' and not session:
                return {'goal': goal, 'error': event.get('message')}
            session = session or event.get('session_id')
            if event.get('type') == 'agent.message':
                messages.append(event.get('text'))
            elif event.get('type') == 'frame':
                last_url = event.get('url')
            elif event.get('type') == 'session.finished':
                finished = event
                break
        if finished is None:
            await socket.send(json.dumps({'cmd': 'stop', 'session_id': session}))
        run_dir = Path(home).expanduser()/'sessions'/session/'run'
        await asyncio.sleep(1)
        return {'goal': goal, 'start_url': start_url, 'session_id': session,
                'completion': bool(finished and finished.get('completion')), 'final_url': last_url,
                'last_message': messages[-1] if messages else None, 'wall_seconds': round(time.monotonic()-started, 1),
                **(timing(run_dir) if run_dir.exists() else {})}


async def main(args):
    token = os.environ['WEBFARM_TOKEN']
    base = f'http://127.0.0.1:{args.port}'
    while health(base, token).get('live_state') != 'ready':
        print('waiting for WARD to load...', health(base, token).get('live_state'), flush=True)
        await asyncio.sleep(10)
    chosen = [int(x) for x in args.only.split(',')] if args.only else range(1, len(TASKS)+1)
    rows = []
    for n in chosen:
        goal, start = TASKS[n-1]
        row = await run_task(base, token, args.home, goal, start, args.deadline)
        row['task'] = n
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ('task', 'completion', 'steps', 'wall_seconds', 'actor_p50', 'overrides',
                                                   'done_blocked', 'stop_reason', 'final_url', 'last_message')}), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    done = [r for r in rows if r.get('completion')]
    print(f"\ncomplete {len(done)}/{len(rows)}; median wall {statistics.median(r['wall_seconds'] for r in rows):.0f}s; "
          f"median s/step {statistics.median(r['elapsed']/r['steps'] for r in rows if r.get('steps')):.1f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--home', default=os.environ.get('WEBFARM_HOME', '~/.webfarm'))
    parser.add_argument('--only')
    parser.add_argument('--deadline', type=float, default=600)
    parser.add_argument('--out', default=str(ROOT/'results/webfarm_browser/live_eval.json'))
    asyncio.run(main(parser.parse_args()))
