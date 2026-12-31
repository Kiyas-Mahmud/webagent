"""Send the logs of the live runs on this PC to GitHub, one branch logs/<run> per run. See docs/SEEACT_PC_GUIDE.md.

  python scripts/pack_logs.py push [--pictures]     reports, logs and the commits of this checkout
  python scripts/pack_logs.py stranded OLD NEW      would the code NEW strand an unfinished run of this checkout?

Runs are read, never changed. The pictures inside the request files are left out (they repeat the
screenshots); screenshots go along only with --pictures, as JPEG and for failed episodes only:
the repository is public and they are large.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from daily_report import collect, render  # noqa: E402
from datetime import datetime  # noqa: E402

PICTURE = re.compile(rb'data:image/[a-z]+;base64,[A-Za-z0-9+/=]+')
SECRET = re.compile(rb'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|\bhf_[A-Za-z0-9]{30,}|\bsk-[A-Za-z0-9_-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY')
TEXT = {'.json', '.jsonl', '.txt', '.log', '.md', '.csv'}
LIMIT = 50_000_000  # GitHub warns above 50 MB a file


def git(*args, env=None, check=True):
    r = subprocess.run(['git', *map(str, args)], cwd=ROOT, env=dict(os.environ, **(env or {})), capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f'git {args[0]} failed: {r.stderr.strip()}')
    return r.stdout.strip()


def runs():
    """(checkout, run folder) of every frozen run on this PC; pilots and retired runs are no results."""
    for line in git('worktree', 'list', '--porcelain').splitlines():
        if line.startswith('worktree '):
            checkout = Path(line[9:])
            for plan in sorted(checkout.glob('.task2-assets/comparison/*/plan.json')):
                if not plan.parent.name.startswith(('pilot', 'retired')):
                    yield checkout, plan.parent


def pack(checkout, run, out, pictures):
    """Copy the readable part of a run to `out`; returns the number of finished episodes."""
    plan, rows = collect(run)
    files = [p for p in run.rglob('*') if p.is_file() and p.suffix in TEXT]
    log = checkout/'.task2-assets'/f'{run.name}.log'
    for path, name in [(p, p.relative_to(run)) for p in files]+([(log, Path('run.log'))] if log.exists() else []):
        data = PICTURE.sub(b'(picture left out)', path.read_bytes())
        if SECRET.search(data):
            raise SystemExit(f'NOT PUSHED: {path} looks as if it holds a password or token. Tell Kiyas.')
        if len(data) > LIMIT:
            print(f'  left out, too large: {name}'); continue
        (out/name).parent.mkdir(parents=True, exist_ok=True); (out/name).write_bytes(data)
    failed = {f"{r['repeat']}-{r['task']}-{r['system']}" for r in rows if not r['completed']}
    if pictures:
        from PIL import Image
        ids = {f"{r['task']}-r{r['repeat']}-{r['system']}" for r in rows if not r['completed']}
        for path in run.rglob('*.png'):
            parts = path.relative_to(run)
            if not (failed | ids) & set(parts.parts):
                continue
            target = out/parts.with_suffix('.jpg'); target.parent.mkdir(parents=True, exist_ok=True)
            Image.open(path).convert('RGB').save(target, 'JPEG', quality=55)
    # The date of the newest episode, so that the same logs give the same files.
    newest = max((r['finished_at'] for r in rows), default=plan['frozen_at'][:16].replace('T', ' '))
    names = '\n'.join(f'- `{f}`' for f in sorted(failed)) or '- none'
    (out/'README.md').write_text(render(run, plan, rows, datetime.strptime(newest, '%Y-%m-%d %H:%M')).rstrip()+f'''

## Logs

`episodes/<repeat>-<task>-<configuration>/`: per step `actor-*` (what the model was asked and answered), `*-choice` (options offered and picked),
`*-finish` (finish check), `action-*`, `score-*`, `assessment-*`, `note-*`, `memory-*`, and `result.json`. Also `plan.json`, `memory/`, `run.log`.
Pictures: {'failed episodes only' if pictures else 'left out; they are on the SeeAct PC (`scripts/seeact_pc.sh push --pictures`)'}.

Failed episodes:

{names}
''')
    return len(rows), len(plan['episodes'])


def push_logs(checkout, run, pictures):
    branch = f'logs/{run.name}'; ref = f'refs/heads/{branch}'
    with tempfile.TemporaryDirectory(dir=ROOT/'.task2-assets') as tmp:
        out = Path(tmp)/'files'; out.mkdir()
        done, total = pack(checkout, run, out, pictures)
        remote = git('ls-remote', 'origin', ref).split('\t')[0]
        if remote:
            git('fetch', '-q', '--no-tags', 'origin', ref)
        env = {'GIT_INDEX_FILE': str(Path(tmp)/'index')}
        git(f'--work-tree={out}', 'add', '-A', '-f', '.', env=env)
        tree = git('write-tree', env=env)
        if remote and git('rev-parse', remote+'^{tree}') == tree:
            print(f'{run.name}: {done}/{total} episodes, logs already on GitHub'); return
        name, mail = git('log', '-1', '--format=%an%n%ae').split('\n')  # this PC has no git name of its own
        env = {'GIT_AUTHOR_NAME': name, 'GIT_AUTHOR_EMAIL': mail, 'GIT_COMMITTER_NAME': name, 'GIT_COMMITTER_EMAIL': mail}
        commit = git('commit-tree', tree, *(['-p', remote] if remote else []), '-m', f'logs({run.name}): {done}/{total} episodes', env=env)
        git('push', '-q', 'origin', f'{commit}:{ref}')
        if git('ls-remote', 'origin', ref).split('\t')[0] != commit:
            raise SystemExit(f'PUSH NOT CONFIRMED: {branch}')
        size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())/1e6
        print(f'{run.name}: {done}/{total} episodes, {size:.0f} MB of logs pushed to {branch}')
    # The short report on results/live-<run>, as before.
    report = subprocess.run([checkout/'scripts/lab.sh', 'report'], env=dict(os.environ, RUN=run.name), capture_output=True, text=True)
    print('  '+(report.stdout.strip().splitlines() or ['no output'])[-1] if report.returncode == 0 else f'  REPORT NOT PUSHED: {report.stderr.strip()[-300:]}')


def push_code():
    branch = git('branch', '--show-current')
    if changed := git('status', '--porcelain', '--untracked-files=no'):
        print(f'NOT PUSHED, changed but not committed on this PC (tell Kiyas):\n{changed}')
    git('fetch', '-q', 'origin')
    behind, ahead = map(int, git('rev-list', '--left-right', '--count', f'origin/{branch}...HEAD').split())
    if ahead and behind:
        raise SystemExit(f'CODE NOT PUSHED: {branch} differs on GitHub and on this PC. Tell Kiyas.')
    if ahead:
        git('push', '-q', 'origin', f'HEAD:refs/heads/{branch}')
    print(f'code ({branch}): '+(f'{ahead} commit(s) pushed' if ahead else 'nothing to push')+(f'; {behind} new on GitHub, say "pull"' if behind else ''))


def stranded(old, new):
    """Exit 1 when an unfinished run of this checkout was frozen with files that `new` changes."""
    changed = set(git('diff', '--name-only', old, new).splitlines()); bad = []
    for checkout, run in runs():
        plan, rows = collect(run)
        if checkout == ROOT and len(rows) < len(plan['episodes']) and changed & set(plan['sources']):
            bad.append(f'{run.name} ({len(rows)}/{len(plan["episodes"])})')
    if bad:
        raise SystemExit('NOT PULLED: the new code would make it impossible to finish '+', '.join(bad)+'. Say "run" to finish first, or ask Kiyas.')


if __name__ == '__main__':
    if sys.argv[1:2] == ['stranded'] and len(sys.argv) == 4:
        stranded(*sys.argv[2:])
    elif sys.argv[1:2] == ['push'] and set(sys.argv[2:]) <= {'--pictures'}:
        for checkout, run in runs():
            push_logs(checkout, run, '--pictures' in sys.argv)
        push_code()
        print('DONE')
    else:
        raise SystemExit(__doc__)
