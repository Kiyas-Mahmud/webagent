#!/bin/bash
# Daily control of the frozen live comparison. See docs/DAILY_RUN_GUIDE.md.
#   scripts/lab.sh start    start, or continue where it stopped
#   scripts/lab.sh stop     finish the current episode, then stop
#   scripts/lab.sh status   progress
#   RUN=<folder> scripts/lab.sh ...   another run than the default one
#   scripts/lab.sh report   write today's report and push it to GitHub
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT" || exit 1
if [ -z "${RUN:-}" ]; then
  RUN=six-browser-use; [ -d .task2-assets/comparison/$RUN ] || RUN=six-seeact
fi
OUT=.task2-assets/comparison/$RUN; LOG=.task2-assets/$RUN.log; UNIT=webfarm-${RUN#six-}
[ -f "$OUT/plan.json" ] || { echo "No frozen run in $OUT"; exit 1; }
total=$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['episodes']))" "$OUT/plan.json")
finished() { find "$OUT/episodes" -mindepth 2 -maxdepth 2 -name result.json 2>/dev/null | wc -l; }
active() { systemctl --user is-active --quiet "$UNIT"; }

case "${1:-}" in
start)
  active && { echo "Already running: $(finished)/$total finished."; exit 0; }
  pgrep -f "compare_agents.py run" >/dev/null && { echo "Another comparison is running on this PC; not starting."; exit 1; }
  [ "$(finished)" -ge "$total" ] && { echo "All $total episodes are finished."; exit 0; }
  systemctl --user reset-failed "$UNIT" 2>/dev/null
  systemd-run --user --collect --quiet --unit="$UNIT" --setenv=RUN="$RUN" --description="WebFARM $RUN" "$ROOT/scripts/lab.sh" _loop || exit 1
  sleep 20
  if active; then echo "Started. $(finished)/$total were already finished; continuing from there."
  else echo "It did not stay up. Last lines of the log:"; tail -5 "$LOG"; exit 1; fi ;;
_loop)  # up to 4 passes, so that episodes lost to a network or website error are tried again
  export PYTHONPATH=src
  for try in 1 2 3 4; do
    systemd-inhibit --what=shutdown:sleep:idle --who=WebFARM --why="$RUN" \
      .task2-assets/browser-use-env/bin/python -u scripts/compare_agents.py run "$OUT" >> "$LOG" 2>&1
    echo "=== pass $try ended $(date '+%F %T'): $(finished)/$total finished" >> "$LOG"
    [ "$(finished)" -ge "$total" ] && break
    sleep 30
  done ;;
stop)
  active || { echo "Not running. $(finished)/$total finished."; exit 0; }
  # Stop just after an episode ends: a half-done episode would be thrown away and run again.
  before=$(finished); echo "Waiting for the current episode to finish (up to 6 minutes)..."
  for _ in $(seq 360); do [ "$(finished)" -gt "$before" ] && break; active || break; sleep 1; done
  systemctl --user stop "$UNIT"; sleep 2
  active && { echo "Still running!"; exit 1; }
  echo "Stopped. $(finished)/$total finished. The PC can be shut down now." ;;
status)
  active && echo "RUNNING" || echo "NOT RUNNING"
  python3 scripts/progress.py "$OUT" --once
  grep -E "completed=|INFRASTRUCTURE|=== pass" "$LOG" | tail -3 ;;
report)
  # Goes to its own branch without touching this checkout, so it is safe while the run is going.
  set -e
  branch=results/live-$RUN; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
  line=$(python3 scripts/daily_report.py "$OUT" "$tmp/files")
  remote=$(git ls-remote origin "refs/heads/$branch" | cut -f1)
  export GIT_INDEX_FILE=$tmp/index
  parent=()
  if [ -n "$remote" ]; then git fetch -q --no-tags origin "refs/heads/$branch"; git read-tree "$remote"; parent=(-p "$remote"); fi
  while read -r f; do
    git update-index --add --cacheinfo "100644,$(git hash-object -w "$tmp/files/$f"),$f"
  done < <(cd "$tmp/files" && find . -type f | sed 's|^\./||')
  # Same author as the project's earlier commits; this PC has no git name of its own.
  name=$(git log -1 --format=%an); mail=$(git log -1 --format=%ae)
  msg="report($RUN): $(date +%F), $line"
  [ -n "${CLAUDECODE:-}" ] && msg="$msg"$'\n\n'"Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
  commit=$(GIT_AUTHOR_NAME=$name GIT_AUTHOR_EMAIL=$mail GIT_COMMITTER_NAME=$name GIT_COMMITTER_EMAIL=$mail \
    git commit-tree "$(git write-tree)" "${parent[@]}" -m "$msg")
  git push -q origin "$commit:refs/heads/$branch"
  [ "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" = "$commit" ] || { echo "PUSH NOT CONFIRMED"; exit 1; }
  cat "$tmp/files/README.md"; echo; echo "Pushed to GitHub, branch $branch (${commit:0:7})." ;;
*) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
