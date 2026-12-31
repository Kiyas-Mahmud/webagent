#!/usr/bin/env python3
"""Push the full logs of the live runs to GitHub, so that problems can be solved from another place.

  python3 scripts/push_logs.py             every run in .task2-assets/comparison with something new
  python3 scripts/push_logs.py RUN [...]   only these runs
  python3 scripts/push_logs.py --note NOTE.md [RUN ...]   also a note: what was done, problems, open questions
  python3 scripts/push_logs.py --dry RUN   build the files, push nothing

Goes to the branch of the daily report, results/live-RUN, in the folder logs/:
  STATUS.md                    commit, service, GPU, disk, errors and the end of the run log
  episodes/<date>_<time>.tar.xz  episodes finished since the last push (never rewritten)
  latest.tar.xz                plan, memory, run/model/browser logs, unfinished and interrupted episodes
  notes/<date>_<time>.md       the notes given with --note
  pushed.txt                   episodes already on GitHub
Screenshots stay on the PC (they are too large); every JSON file is kept, with embedded images cut out.
Only reads the run folder and never touches the checkout, so it is safe while a run is going.
"""
from datetime import datetime
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'.task2-assets/comparison'
IMAGE = re.compile(rb'(data:image/[a-z]+;base64,)[A-Za-z0-9+/=\\]{200,}')
RAW_IMAGE = re.compile(rb'"[A-Za-z0-9+/]{4000,}={0,2}"')
SECRET = re.compile(rb'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|sk-ant-[\w-]{20,}|\bhf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY')
SKIP = {'.png', '.jpg', '.jpeg', '.webp', '.npy'}
PART = 150_000_000  # uncompressed bytes in one archive: stays far below GitHub's 100 MB for one file


def sh(*command, env=None, data=None, check=True):
    r = subprocess.run(command, cwd=ROOT, env={**os.environ, **(env or {})}, input=data, capture_output=True)
    if check and r.returncode:
        raise SystemExit(f"FAILED: {' '.join(command[:4])}\n{r.stderr.decode(errors='replace')[-800:]}")
    return r.stdout


def text(*command, check=False):
    try:
        return sh(*command, check=check).decode(errors='replace').strip()
    except FileNotFoundError:
        return ''


def read(path):
    data = path.read_bytes()
    data = RAW_IMAGE.sub(b'"[image removed]"', IMAGE.sub(rb'\1[removed]', data))
    if SECRET.search(data):
        raise SystemExit(f'STOPPED: {path} looks like it holds a password or key. Nothing was pushed for this run.')
    return data


def files_of(folder):
    return [p for p in sorted(folder.rglob('*')) if p.is_file() and not p.is_symlink() and p.suffix.lower() not in SKIP]


def pack(target, paths, base):
    with tarfile.open(target, 'w:xz', preset=6) as tar:
        for p in paths:
            try:
                data = read(p)
            except FileNotFoundError:
                continue  # a running episode may replace a file
            info = tarfile.TarInfo(str(p.relative_to(base))); info.size = len(data); info.mtime = int(p.stat().st_mtime) if p.exists() else 0
            tar.addfile(info, io.BytesIO(data))


def status(run, now, done, new):
    log = ROOT/f'.task2-assets/{run.name}.log'
    lines = log.read_text(errors='replace').splitlines() if log.exists() else []
    errors = [l for l in lines if re.search(r'INFRASTRUCTURE|Traceback|\w+Error\b|Killed|out of memory', l)]
    active = text('systemctl', '--user', 'is-active', 'webfarm-'+run.name.removeprefix('six-')) or 'unknown'
    return '\n'.join([
        f'# {run.name}: state at {now:%Y-%m-%d %H:%M}', '',
        f'- Run service: {active}', f'- Finished episodes: {done} ({new} new in this push)',
        f"- Code: {text('git', 'rev-parse', '--abbrev-ref', 'HEAD')} {text('git', 'rev-parse', '--short', 'HEAD')}",
        f"- Changed files not committed: {text('git', 'status', '--short') or 'none'}",
        f"- GPU (used, total, load, temperature): {text('nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu', '--format=csv,noheader') or 'unknown'}",
        f"- Disk: {(text('df', '-h', str(ROOT)).splitlines() or ['unknown'])[-1]}", '',
        f'## Errors in the run log: {len(errors)}, last 30', '```', *[l[:400] for l in errors[-30:]], '```', '',
        '## End of the run log', '```', *[l[:400] for l in lines[-60:]], '```', ''])


def push(run, dry=False, note=None):
    branch, ref = f'results/live-{run.name}', f'refs/heads/results/live-{run.name}'
    parent = text('git', 'ls-remote', 'origin', ref, check=True).split('\t')[0]
    old = set()
    if parent:
        sh('git', 'fetch', '-q', '--no-tags', 'origin', ref)
        old = set(text('git', 'show', f'{parent}:logs/pushed.txt').splitlines())
    now, episodes = datetime.now(), run/'episodes'
    folders = sorted(p for p in episodes.iterdir() if p.is_dir()) if episodes.exists() else []
    done = [p for p in folders if (p/'result.json').exists()]
    new = [p for p in done if p.name not in old]
    with tempfile.TemporaryDirectory() as t:
        out, made = Path(t), []
        groups, size = [[]], 0
        for e in new:
            paths = files_of(e); n = sum(p.stat().st_size for p in paths)
            if groups[-1] and size+n > PART:
                groups.append([]); size = 0
            groups[-1] += paths; size += n
        for i, group in enumerate(g for g in groups if g):
            made.append((out/f'e{i}', f"logs/episodes/{now:%Y-%m-%d_%H%M%S}{f'_{i+1}' if len(groups) > 1 else ''}.tar.xz"))
            pack(made[-1][0], group, run)
        rest = [p for p in run.iterdir() if p.is_file() and p.suffix.lower() not in SKIP]
        rest += [p for f in ('memory', 'interrupted') if (run/f).exists() for p in files_of(run/f)]
        rest += [p for f in folders if f not in done for p in files_of(f)]
        rest += [p for p in [ROOT/f'.task2-assets/{run.name}.log'] if p.exists()]
        rest += [p for f in (ROOT/'.task2-assets').glob('finish-check*') if f.is_dir() for p in files_of(f)]
        pack(out/'latest', rest, ROOT/'.task2-assets'); made.append((out/'latest', 'logs/latest.tar.xz'))
        (out/'status').write_text(status(run, now, len(done), len(new))); read(out/'status'); made.append((out/'status', 'logs/STATUS.md'))
        (out/'pushed').write_text('\n'.join(sorted(old | {p.name for p in new}))+'\n'); made.append((out/'pushed', 'logs/pushed.txt'))
        if note:
            read(note); made.append((note, f'logs/notes/{now:%Y-%m-%d_%H%M%S}.md'))
        total = sum(p.stat().st_size for p, _ in made)/1e6
        if max(p.stat().st_size for p, _ in made) > 95e6:
            raise SystemExit('STOPPED: one archive is over 95 MB; GitHub would refuse it.')
        if dry:
            for p, name in made:
                print(f'  {p.stat().st_size/1e6:7.2f} MB  {name}')
            print(f'{run.name}: {len(new)} new episodes, {total:.1f} MB. Nothing pushed (--dry).'); return
        index = {'GIT_INDEX_FILE': str(out/'index')}
        if parent:
            sh('git', 'read-tree', parent, env=index)
        for p, name in made:
            blob = sh('git', 'hash-object', '-w', '--no-filters', str(p)).decode().strip()
            sh('git', 'update-index', '--add', '--cacheinfo', f'100644,{blob},{name}', env=index)
        tree = sh('git', 'write-tree', env=index).decode().strip()
        # Same author as the project's earlier commits; the lab PCs have no git name of their own.
        name, mail = text('git', 'log', '-1', '--format=%an'), text('git', 'log', '-1', '--format=%ae')
        who = {f'GIT_{r}_{k}': v for r in ('AUTHOR', 'COMMITTER') for k, v in (('NAME', name), ('EMAIL', mail))}
        message = f'logs({run.name}): {now:%Y-%m-%d %H:%M}, {len(done)} episodes, {len(new)} new'
        if os.environ.get('CLAUDECODE'):
            message += '\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>'
        commit = sh('git', 'commit-tree', tree, *(['-p', parent] if parent else []), '-m', message, env=who).decode().strip()
        sh('git', 'push', '-q', 'origin', f'{commit}:{ref}')
        if text('git', 'ls-remote', 'origin', ref).split('\t')[0] != commit:
            raise SystemExit(f'PUSH NOT CONFIRMED: {branch}')
        print(f'Logs pushed to GitHub: {branch} ({commit[:7]}), {len(new)} new episodes, {total:.1f} MB.')


def main():
    args = sys.argv[1:]; dry = '--dry' in args; names = [a for a in args if a != '--dry']; note = None
    if '--note' in names:
        i = names.index('--note'); note = Path(names[i+1]).resolve(); del names[i:i+2]
        if not note.is_file():
            raise SystemExit(f'No such note: {note}')
    runs = [RUNS/n for n in names] if names else sorted((p.parent for p in RUNS.glob('*/plan.json')), key=lambda p: p.name)
    if not names:  # pilots and retired runs are pushed only when named
        runs = [r for r in runs if not re.match(r'(pilot|retired|dev-)', r.name)]
    if not runs:
        raise SystemExit(f'No run found in {RUNS}')
    for run in runs:
        if not (run/'plan.json').exists():
            raise SystemExit(f'No such run: {run}')
        push(run, dry, note)


if __name__ == '__main__':
    main()
