# WebFARM v4: next steps (for the Claude on the PC that ran `v4-dev`)

Written 2026-12-31 on the v3.4 PC. User decision: this work is done on the PC that has the `v4-dev` logs.
Read `project_progress.md` (top entry) and `docs/V4_TEST_GUIDE.md` first. The user writes Banglish: answer short, in simple words.

Result of `v4-dev` (37 development tasks, 1 repeat): agent alone 13, simple rules 27, no memory 34, full WebFARM 33.

## Work, in this order

1. **Read the logs** in `.task2-assets/comparison/v4-dev/episodes`:
   - why C lost `wiktionary-wiki-serendipity` and `wiktionary-wiki-ephemeral` (6 steps, 2 recoveries each; A5 solved both in 2 steps);
   - whether memory helps or hurts: when it was shown, what was offered, what was chosen (C vs A5 +1 -2);
   - why `arxiv-list-math-recent` and `postgresql-licence` failed in all four configurations;
   - how often the finish check refused a correct page.
2. **Finish check:** look at the output of `scripts/v4_dev.sh finish`. If it refuses more than 10 % of the correct pages, change it.
3. **Tell the user the causes, then fix them.** General fixes only, no code for a single task or website. A part that does not help is dropped.
4. Run `PYTHONPATH=src .venv/bin/python -m pytest -q tests/task2` and `scripts/check_v4_browser.py`, update `project_progress.md`, commit and push.
5. **New development run under a new name, all six configurations** (A A2 A3 A4 A5 C; 222 episodes, about 3 hours at the speed of `v4-dev`).
   `scripts/v4_dev.sh start` has the name `v4-dev` and four configurations written in it, so extend the script first.
6. Push the report and stop. **Ask the user before building the new held-out tasks and before the paper run.**

## Rules

- Never weaken the simple rules (A2). No new training or training data. Never choose tasks by who wins.
- All 92 tasks of `web_tasks_v3.json` are development data for v4: no result on them is evidence for the paper.
- Keep the old `v4-dev` folder unchanged. One GPU job at a time.
- The branch `table2/webfarm-v4` is edited on this PC only. The v3.4 PC keeps its Browser Use run and only reads this branch.
