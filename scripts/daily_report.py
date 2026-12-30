"""Interim report of a compare_agents.py run: counts only, no tests, reads the run and changes nothing in it.

  python3 scripts/daily_report.py RUN_DIR OUT_DIR   # writes README.md, daily/<date>.md, episodes.csv
"""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

NAMES = ['Agent alone', 'Agent + simple rules', 'Agent + assessor and guidance', 'WebFARM without guard',
         'WebFARM without memory', 'Full WebFARM']


def collect(run):
    plan = json.loads((run/'plan.json').read_text()); rows = []
    for e in plan['episodes']:
        path = run/'episodes'/f"{e['repeat']}-{e['task']}-{e['system']}"/'result.json'
        if path.exists():
            r = json.loads(path.read_text())
            rows.append({'repeat': e['repeat'], 'task': e['task'], 'split': e['split'], 'system': e['system'],
                         'completed': int(r['completion']), 'steps': r['agent_steps'], 'seconds': round(r['elapsed_seconds']),
                         'recoveries': r['counters']['executed_recoveries'],
                         'finished_at': datetime.fromtimestamp(path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')})
    return plan, rows


def render(run, plan, rows, now):
    today = now.strftime('%Y-%m-%d'); total = len(plan['episodes']); systems = list(plan['systems'])
    new = [r for r in rows if r['finished_at'].startswith(today)]
    # Only blocks (task x repeat) that all configurations have finished are comparable.
    blocks = {}
    for r in rows:
        blocks.setdefault((r['repeat'], r['task']), {})[r['system']] = r
    full = [b for b in blocks.values() if len(b) == len(systems)]
    log = run/'interrupted.jsonl'; reruns = len(log.read_text().splitlines()) if log.exists() else 0
    seconds = sum(r['seconds'] for r in rows)/len(rows) if rows else 0
    lines = [f'# {run.name}: report {today}', '', f'Written {now:%Y-%m-%d %H:%M}.', '',
             f'- **Finished: {len(rows)} / {total} episodes ({100*len(rows)/total:.1f}%)**',
             f'- Finished today: {len(new)}', f'- Left: {total-len(rows)}, about {(total-len(rows))*seconds/3600:.0f} hours at the speed so far',
             f'- Tasks finished by all {len(systems)} configurations: {len(full)} of {total//len(systems)} (task x repeat)',
             f'- Episodes interrupted and run again (never counted): {reruns}', '']
    lines += ['**This run is finished.** The tests come from `compare_agents.py report`.' if len(rows) == total else
              '**Interim counts, not a result.** Tasks, code and settings must not be changed because of them.', '',
              f'Completed tasks, only where all {len(systems)} configurations have finished:', '',
              '| # | Configuration | All | Development | Held-out |', '|---|---|---|---|---|']
    for i, s in enumerate(systems):
        cells = []
        for split in (None, 'development', 'held_out'):
            part = [b[s] for b in full if split in (None, b[s]['split'])]
            cells.append(f"{sum(r['completed'] for r in part)}/{len(part)}")
        lines.append(f"| {i+1} | {NAMES[i] if len(systems) == 6 else plan['systems'][s]} | {' | '.join(cells)} |")
    return '\n'.join(lines)+'\n'


def main():
    run, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); now = datetime.now()
    plan, rows = collect(run); text = render(run, plan, rows, now)
    (out/'daily').mkdir(parents=True, exist_ok=True)
    (out/'README.md').write_text(text); (out/'daily'/f'{now:%Y-%m-%d}.md').write_text(text)
    with (out/'episodes.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, ['repeat', 'task', 'split', 'system', 'completed', 'steps', 'seconds', 'recoveries', 'finished_at'])
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)}/{len(plan['episodes'])} episodes finished")


if __name__ == '__main__':
    main()
