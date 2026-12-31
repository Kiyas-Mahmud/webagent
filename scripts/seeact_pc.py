"""Helper of scripts/seeact_pc.sh: what `push` sends (docs/PUSH_RULE.md) and whether `pull` is safe."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import push_logs  # noqa: E402

ROOT = push_logs.ROOT
git = lambda *a: push_logs.text('git', *a, check=True)  # noqa: E731


def runs():
    """(checkout, run folder, planned, finished) of every frozen run on this PC, in any checkout; no pilots, no retired runs."""
    for line in git('worktree', 'list', '--porcelain').splitlines():
        if line.startswith('worktree '):
            for plan in sorted(Path(line[9:]).glob('.task2-assets/comparison/*/plan.json')):
                if not plan.parent.name.startswith(('pilot', 'retired', 'dev-')):
                    done = {p.parent.name for p in plan.parent.glob('episodes/*/result.json')}
                    yield Path(line[9:]), plan.parent, json.loads(plan.read_text()), done


def on_github(run):
    ref = f'refs/heads/results/live-{run.name}'
    if not git('ls-remote', 'origin', ref):
        return set()
    git('fetch', '-q', '--no-tags', 'origin', ref)
    return set(push_logs.text('git', 'show', 'FETCH_HEAD:logs/pushed.txt').splitlines())


def push(note):
    failed = []; active = push_logs.text('systemctl', '--user', 'list-units', 'webfarm-*', '--state=active', '--no-legend', '--plain')
    for checkout, run, plan, done in runs():
        going = f"webfarm-{run.name.removeprefix('six-')}.service" in active
        if not going and not done-on_github(run):
            print(f"{run.name}: {len(done)}/{len(plan['episodes'])} episodes, already on GitHub"); continue
        report = subprocess.run([checkout/'scripts/lab.sh', 'report'], env=dict(os.environ, RUN=run.name), capture_output=True, text=True)
        if report.returncode or 'Pushed to GitHub' not in report.stdout:
            failed.append(f'report of {run.name}: {(report.stderr or report.stdout).strip()[-300:]}')
        else:
            print(f"{run.name}: {len(done)}/{len(plan['episodes'])} episodes. "+report.stdout.strip().splitlines()[-1])
        push_logs.ROOT, push_logs.RUNS = checkout, run.parent  # older checkouts do not have push_logs.py
        try:
            push_logs.push(run, note=note)
        except SystemExit as exc:
            failed.append(f'logs of {run.name}: {exc}')
        push_logs.ROOT = ROOT
    branch = git('branch', '--show-current')
    if changed := git('status', '--porcelain', '--untracked-files=no'):
        failed.append(f'changed on this PC but not committed:\n{changed}')
    git('fetch', '-q', 'origin')
    behind, ahead = map(int, git('rev-list', '--left-right', '--count', f'origin/{branch}...HEAD').split())
    if ahead and behind:
        failed.append(f'code: {branch} has different new commits here and on GitHub')
    elif ahead:
        git('push', '-q', 'origin', f'HEAD:refs/heads/{branch}'); print(f'code: {ahead} commit(s) pushed to {branch}')
    else:
        print('code: nothing to push'+('; there is something new on GitHub: say "pull"' if behind else ''))
    if failed:
        raise SystemExit('NOT PUSHED (tell Kiyas):\n- '+'\n- '.join(failed))
    print('DONE')


def stranded(old, new):
    """Exit 1 when an unfinished run of this checkout was frozen with files that `new` changes."""
    changed = set(git('diff', '--name-only', old, new).splitlines())
    bad = [f"{run.name} ({len(done)}/{len(plan['episodes'])})" for checkout, run, plan, done in runs()
           if checkout == ROOT and len(done) < len(plan['episodes']) and changed & set(plan['sources'])]
    if bad:
        raise SystemExit('NOT PULLED: the new code would make it impossible to finish '+', '.join(bad)+'. Say "run" to finish first, or ask Kiyas.')


if __name__ == '__main__':
    if sys.argv[1:2] == ['stranded'] and len(sys.argv) == 4:
        stranded(*sys.argv[2:])
    elif sys.argv[1:] == ['push'] or sys.argv[1:3] == ['push', '--note'] and len(sys.argv) == 4 and Path(sys.argv[3]).is_file():
        push(Path(sys.argv[3]).resolve() if len(sys.argv) == 4 else None)
    else:
        raise SystemExit('push [--note EXISTING_FILE] | stranded OLD NEW')
