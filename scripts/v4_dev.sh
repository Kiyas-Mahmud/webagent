#!/bin/bash
# WebFARM v4 development tests on one PC. See docs/V4_TEST_GUIDE.md.
#   scripts/v4_dev.sh setup          link the environments of the older checkout, then check that everything is there
#   scripts/v4_dev.sh finish         error rate of the finish check (GPU, a few minutes)
#   scripts/v4_dev.sh start          development run: agent alone, simple rules, no memory, full WebFARM (continues if it was stopped)
#   scripts/v4_dev.sh off PART       full WebFARM once more on the same tasks without one part
#   scripts/v4_dev.sh status|stop|report [PART]
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT" || exit 1
PY=.task2-assets/browser-use-env/bin/python; BROWSER_PY=/home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python
export PYTHONPATH=src
name() { [ -n "${1:-}" ] && echo "v4-dev-no-$1" || echo v4-dev; }
# Fixed rule, not chosen by result: the 20 development tasks and the 17 multi-page tasks (harder, several per website).
tasks() { python3 -c "import json;print(*[t['id'] for t in json.load(open('configs/eval/task2/web_tasks_v3.json'))['tasks'] if t.get('split')=='development' or t.get('kind')=='multi_page'])"; }

check() {
  local missing=0
  for p in .venv/bin/python $PY $BROWSER_PY \
    /home/aiub/kiyas/table2-inputs/miniwob-browsers/chromium-1117/chrome-linux/chrome \
    /home/aiub/kiyas/table2-evidence/p4-qwen25-embeddings-v1/manifest.json \
    /home/aiub/kiyas/webagent/.task1-assets/Qwen2.5-VL-7B-Instruct \
    /home/aiub/kiyas/webagent_full/data/original/final_data_set_40k/images \
    /home/aiub/kiyas/webagent_comparison/outputs/model_comparison/qwen25vl_7b_gold_v2_8_dgx/seed_42/full/checkpoints/Y_QWEN25VL_7B_GOLD_V2_8_DGX_FULL_SEED42/best_e0_outcome-mcc0.678.ckpt
  do [ -e "$p" ] && echo "OK       $p" || { echo "MISSING  $p"; missing=1; }; done
  return $missing
}
gpu_free() {
  pgrep -f "compare_agents.py run|check_finish.py judge" >/dev/null && { echo "Another WebFARM or SeeAct run is using this PC. Stop it first."; return 1; }
  return 0
}
start() {  # start RUN SYSTEMS... [-- PART]
  local run=$1; shift; local off=(); local systems=()
  while [ $# -gt 0 ]; do [ "$1" = -- ] && { off=(--off "$2"); break; }; systems+=("$1"); shift; done
  if [ ! -f ".task2-assets/comparison/$run/plan.json" ]; then
    # shellcheck disable=SC2046
    $PY scripts/compare_agents.py freeze --out ".task2-assets/comparison/$run" --repeats 1 --backend qwen25_shared \
      --tasks $(tasks) --systems "${systems[@]}" "${off[@]}" || return 1
  fi
  RUN=$run scripts/lab.sh start
}

case "${1:-}" in
setup)
  old=${2:-}
  if [ -z "$old" ]; then
    while read -r d; do [ "$d" != "$ROOT" ] && [ -x "$d/$PY" ] && { old=$d; break; }; done < <(git worktree list --porcelain | sed -n 's/^worktree //p')
  fi
  mkdir -p .task2-assets/comparison
  if [ -n "$old" ]; then
    [ -e .venv ] || [ ! -e "$old/.venv" ] || ln -s "$old/.venv" .venv
    for d in browser-use-env seeact-env external; do
      [ -e ".task2-assets/$d" ] || [ ! -e "$old/.task2-assets/$d" ] || ln -s "$old/.task2-assets/$d" ".task2-assets/$d"
    done
    echo "Environments from $old"
  fi
  check && echo "Everything is there." ;;
finish)
  check >/dev/null || { check; exit 1; }
  gpu_free || exit 1
  out=.task2-assets/finish-check-dev
  [ -f $out/pages.json ] || PLAYWRIGHT_BROWSERS_PATH=/home/aiub/kiyas/table2-inputs/miniwob-browsers $BROWSER_PY scripts/check_finish.py pages --out $out || exit 1
  .venv/bin/python scripts/check_finish.py judge $out ;;
start) check >/dev/null || { check; exit 1; }; start v4-dev A A2 A5 C ;;
off)
  [ -n "${2:-}" ] || { echo "Which part? output_repair link_ranking search_steps focus_clicks detector_rules page_returns finish_check site_memory"; exit 1; }
  start "$(name "$2")" C -- "$2" ;;
status|stop) RUN=$(name "${2:-}") scripts/lab.sh "$1" ;;
report)
  $PY scripts/compare_agents.py report ".task2-assets/comparison/$(name "${2:-}")" || exit 1
  RUN=$(name "${2:-}") scripts/lab.sh report ;;
*) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
