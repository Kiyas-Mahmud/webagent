#!/bin/bash
# The SeeAct PC in three words. Guide: docs/SEEACT_PC_GUIDE.md
#   scripts/seeact_pc.sh pull              get new code and instructions
#   scripts/seeact_pc.sh run               start, or continue, the run ordered in configs/eval/task2/seeact_pc_run.json
#   scripts/seeact_pc.sh push [--note F]   send reports, logs, a note and commits to GitHub (docs/PUSH_RULE.md)
#   scripts/seeact_pc.sh status | stop
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT" || exit 1
PY=.task2-assets/browser-use-env/bin/python; ORDER=configs/eval/task2/seeact_pc_run.json
export PYTHONPATH=src
active() { systemctl --user list-units 'webfarm-*' --state=active,activating --no-legend --plain | awk '{sub(/\.service$/,"",$1); sub(/^webfarm-/,"",$1); print $1}' | head -1; }
order() { python3 -c "import json,sys; v=json.load(open('$ORDER')).get(sys.argv[1]); print(*v if isinstance(v,list) else [v])" "$1"; }
# Folder of a run: it may belong to another checkout on this PC. A unit is named after the run without 'six-'.
folder() { git worktree list --porcelain | sed -n 's/^worktree //p' | while read -r d; do for n in "$1" "six-$1"; do
  [ -f "$d/.task2-assets/comparison/$n/plan.json" ] && { echo "$d $n"; break 2; }; done; done; }
control() { local d n; read -r d n < <(folder "$1"); [ -n "${d:-}" ] || { echo "No run $1 on this PC."; return 1; }; RUN=$n "$d/scripts/lab.sh" "$2"; }

case "${1:-}" in
pull)
  now=$(active); [ -z "$now" ] || { echo "NOT PULLED: the run $now is going. Wait for its end, or stop it first."; exit 1; }
  [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "NOT PULLED: files were changed on this PC:"; git status --short --untracked-files=no; exit 1; }
  git fetch -q origin || { echo "NOT PULLED: GitHub did not answer."; exit 1; }
  old=$(git rev-parse HEAD); new=$(git rev-parse '@{u}')
  [ "$old" != "$new" ] || { echo "Nothing new."; exit 0; }
  # A frozen run refuses other code. Do not strand one that is not finished.
  python3 scripts/seeact_pc.py stranded "$old" "$new" || exit 1
  git merge -q --ff-only "$new" || { echo "NOT PULLED: this PC has commits that GitHub does not have. Push first, then tell Kiyas."; exit 1; }
  echo "Pulled:"; git log --oneline "$old..$new"
  .venv/bin/python -m pytest -q tests/task2 2>&1 | tail -1
  echo "Next run: $(order name)  (systems $(order systems); tasks $(order tasks); repeats $(order repeats))" ;;
run)
  now=$(active); [ -z "$now" ] || { echo "Already running: $now"; control "$now" status; exit 0; }
  [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "NOT STARTED: files were changed on this PC:"; git status --short --untracked-files=no; exit 1; }
  name=$(order name); out=.task2-assets/comparison/$name
  if [ ! -f "$out/plan.json" ]; then
    tasks=$(python3 - "$ORDER" <<'P'
import json, sys
want = json.load(open(sys.argv[1]))['tasks']; suite = json.load(open('configs/eval/task2/web_tasks_v3.json'))['tasks']
pick = {'all': lambda t: True, 'development': lambda t: t.get('split') == 'development',
        'v4': lambda t: t.get('split') == 'development' or t.get('kind') == 'multi_page'}
print(*(want if isinstance(want, list) else [t['id'] for t in suite if pick[want](t)]))
P
) || exit 1
    off=$(order off); [ -z "$off" ] || off="--off $off"
    # shellcheck disable=SC2046,SC2086
    $PY scripts/compare_agents.py freeze --out "$out" --repeats "$(order repeats)" --backend qwen25_shared --tasks $tasks --systems $(order systems) $off || exit 1
  fi
  RUN=$name scripts/lab.sh start ;;
push)
  exec python3 scripts/seeact_pc.py push "${@:2}" ;;
status)
  now=$(active); control "${now:-$(order name)}" status ;;
stop)
  now=$(active); [ -n "$now" ] || { echo "Nothing is running."; exit 0; }; control "$now" stop ;;
*) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
