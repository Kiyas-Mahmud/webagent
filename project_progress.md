# Project Progress Tracker

## 2026-12-31 (evening) — Memory filter, and the SeeAct PC works by "pull", "run", "push"
- **Memory filter (`page_match.fitting_memory`), new code, not yet run with the real model:** a remembered page is offered only when every word of its subject is a word of the
  task, once per subject, and on top of the three page links instead of in their place. Replayed on both v4 runs: `Fact sheets` (WHO) and `Documentation` (Let's Encrypt) stay;
  `Malaria`, `Computer Science`, `Artificial Intelligence` go. Rule found on these development logs. `tests/task2` 247 passed; browser check 24/25, the EPA scenario fails
  on and off with old and new code alike (2 of 3 each, side by side).
- **Not done, needs a decision by the user:** memory from the first step. The runtime plan (hard rule 7 and section 8.4) allows memory only after an assessed failure.
- `table2/webfarm-v4-score-fix` is merged here; work goes on in `table2/webfarm-v4` only.
- **SeeAct PC:** the user works from home, a teammate only says pull / run / push. `scripts/seeact_pc.sh`, `docs/SEEACT_PC_GUIDE.md`. `push` follows
  `docs/PUSH_RULE.md` for every run of this PC, in all its checkouts. The branches `logs/six-seeact`, `logs/v4-dev`, `logs/v4-fix-dev20` came from a first version and are not updated. The next run is ordered in `configs/eval/task2/seeact_pc_run.json`: now `v4-six-dev`, all six configurations, 37 tasks, 1 repeat.

## 2026-12-31 (16:40) — Fixed code with the real model: `v4-fix-dev20`, 80/80; what memory does
- **Details in Banglish: `docs/V4_RESULT_AND_MEMORY.md`.** Report: branch `results/live-v4-fix-dev20`. Code `3990cc94`; the 20 development tasks (the user had one hour), 1 repeat.
- Completed: alone 10, simple rules 15, no memory 20, full 17 of 20. The same tasks with the old code: 12 / 17 / 19 / 17. C vs A5 +0 -3, p = 0.25.
- The timing fix works (both Wiktionary tasks solved), but the total of C did not rise: it lost `arxiv-list-cs-ai` and `stanford-admission` by early clicks, with no memory shown.
- **Memory cannot show a gain on this suite:** in `v4-dev` A5 lost 3 tasks and only one of them had an earlier task on its website; 29 of 38 queries found no record of the website.
  It is asked only after a failure, and it offered the same irrelevant page twice (`arxiv-list-math-recent`). Its pages were never picked in either run.
- **Open:** memory from the first step, no duplicate or poorly matching pages, tasks with several per website (ask the user first), at least 3 repeats, configurations A3 and A4.

## 2026-12-31 — First v4 development run (Browser Use, 148/148) and a fix of the score timing (branch `table2/webfarm-v4-score-fix`)
- **Checks before the run:** finish check refuses 4 of 84 correct pages (4.8%, limit 10%) and 5 of 10 wrong ones (3 by the exact-link rule, 2 by the YES/NO question).
  Browser check 23/24 twice, then 24/24: `slow_results` depends on how fast the EPA search answers.
- **Run `v4-dev`, old code `2f17685d`, 37 development tasks x 1:** alone 13, simple rules 27, no memory 34, full 33. No infrastructure errors. Report on `results/live-v4-dev`.
- **Bug: the score did not wait for a page change under way.** After Enter in a search box the old page stays open until the server answers; the score read the
  old address about 0.3 s before the observation saw the new one. Full WebFARM had reached the target in `wiktionary-serendipity` and `-ephemeral`, was then offered
  other links as "search results", left the page and was counted as failed. Counting pages reached, from the logs: 13 / 27 / 34 / 35. The other configurations lose steps, not tasks.
- **Fix:** `web_worker.PendingNavigations`; `settled_url` waits (at most 10 s) while a main-frame navigation is under way. Type + Enter with a scripted model: late 10 of 10
  before, on time 10 of 10 after. `tests/task2` 240 passed, browser check 25/25 (new scenario `enter_opens_target`). **Not yet run with the real model.**
- **Memory:** no measurable effect (6 vs 5: better 1, worse 2). Pages known from earlier tasks were offered in 2 tasks and never picked; a failure record was shown once.
- **Open:** a new run with the fixed code. After a search that opens an article directly the actor is still offered only other links, not "stay here".

## 2026-12-31 (15:30) — First v4 run with the real model: `v4-dev` complete, 148/148 (other PC)

- Report: branch `results/live-v4-dev` (af6d9186), counts only; the episode logs are still on the other PC. Browser Use, 37 development tasks, 1 repeat.
- Completed: A 13, A2 (simple rules) 27, A5 (no memory) 34, C (full) 33 of 37. Exact McNemar, unadjusted: C vs A2 +7 -1, p = 0.070; A5 vs A2 +7 -0, p = 0.016;
  C vs A5 +1 -2, p = 1.0. 20 development tasks: 12/17/19/17; 17 multi-page tasks: 1/10/15/16.
- The 27 tasks that v3.4 has also finished: A 16 -> 13, A2 23 -> 22, A5 21 -> 25, C 21 -> 24 (different PC and scoring moment, 1 repeat; direction only).
- **Decided with the user:** v3.4 run stopped at 380/1104 and not continued. Paper run of v4: 125 new held-out tasks (25 websites x 5), the same 6
  configurations, 2 repeats; Browser Use on this PC, SeeAct on the other. "Push koro" now means report, note, full logs and code: `docs/PUSH_RULE.md`,
  `scripts/push_logs.py` (checked: 380 episodes, 19,076 files, none missing, only embedded images cut).
- **Not evidence for the paper:** v4 was designed from failures on these tasks. New held-out tasks are needed.
- Open: C lost both Wiktionary tasks (6 steps, 2 recoveries; A5 solved each in 2 steps), cause unknown without the logs; memory shows no gain;
  `arxiv-list-math-recent` and `postgresql-licence` failed in all four. Finish-check error rate not reported yet. Not run: A3, A4, `off PART`.

## 2026-12-31 — WebFARM v4 written (branch `table2/webfarm-v4`, folder `webagent-webfarm-v4`); not yet run with the model
- **Why:** in the v3.4 run simple rules (A2) solve as much as WebFARM (interim). Of 36 failed WebFARM episodes 16 ran out of steps, 12 stopped on a
  wrong page, 6 broke on malformed answers, 2 gave up. Memory was shown in 0 of 57 queries, the guard blocked 3 times in about 150 episodes.
- **The v3.4 run goes on unchanged in `webagent-lab-handoff`.** Its logs, including its held-out tasks, were read to design v4: the 92 tasks of
  `web_tasks_v3.json` are **development data for v4**. v4 needs new held-out tasks. Switches: `settings.v4` (`webfarm_v4.py`), absent = v3.4 behaviour;
  `compare_agents.py freeze --off PART` switches one off for development runs. Both agents.
- **Parts and who has them:**
  1. `output_repair` (all six, Browser Use): `DoneAction` -> `done`, `click.click` -> `click.index`, scroll amounts from 100 read as pixels ("720 pages" took
     160 s a step); an unreadable answer is asked again once in the same step. 1,599 recorded answers replayed: 61 of 99 rejected ones now valid, none lost.
  2. `link_ranking` (2-6): `page_match.py`. On 51 development start pages that link to the target: target among the first three 38 -> 47, first 34 -> 41.
     Tuned on these pages. Links outside the task's allowed domains are left out (LinkedIn, GitHub: offered in 11 of 77 tasks before).
  3. `detector_rules`, `page_returns=3` (3-6): the second simple rule and "back on the same page for the third time". Replayed on 207 recorded
     episodes: page returns fire 8 times, all in 2 failed episodes, never in the 171 solved ones; the unchanged-page rule adds nothing to the trained detector.
  4. `finish_check` (5, 6; part of the guard): giving up early is refused; "done" is refused when a link says exactly what the task asks and the open
     page does not (4 of 12 wrong pages, 0 of 84 correct ones, threshold chosen on them), else the actor answers YES/NO. At most 3 refusals; a refused
     page is not offered again in the episode.
  5. `site_memory` (4, 6): failure records are found across the website and pages opened in earlier tasks join the ranked links. Never from the same task,
     so repeat 2 cannot read repeat 1 of its own task.
- **To disclose:** configuration 2 has the repeat guard but not the finish check, so 5 vs 2 no longer isolates the trained assessor (it compares WebFARM without
  memory with simple rules). The harness stops on the target page by itself, so a check that always refuses would look perfect: report its refusals on correct pages.
- **Open, needs the GPU:** `scripts/check_finish.py judge .task2-assets/finish-check-dev` (84 correct, 10 wrong pages saved), then a development run of v4 and
  each part switched off; a part that does not help is dropped. SeeAct has scripted tests only.
- **Review before the push (same day), found and fixed:** the options offered pages already opened from a page the agent was circling on; a page refused as
  finish could be offered again; `RUN=... scripts/lab.sh start` started the default run in the background; "720 pages" went to the bottom instead of one page.
- `compare_agents.py freeze` labels all tasks of `web_tasks_v2/v3` as development (old label kept as `v3_split`).
- **Where it runs:** user decision: the PC meant for SeeAct drops SeeAct and tests v4; this PC keeps the v3.4 Browser Use run. Commands and the decision rules,
  written before any result: `docs/V4_TEST_GUIDE.md`, `scripts/v4_dev.sh` (37 tasks: 20 development + 17 multi-page; systems A A2 A5 C; 1 repeat).
- **Second review (same day), with `scripts/check_v4_browser.py`: real Browser Use, real websites, scripted model, no GPU.** Found and fixed:
  - **Score one step late, also in every earlier run.** `web_worker` read Playwright's cached address, so an episode ended one step after reaching the target.
    Checked on the two v3.4 runs: all 271 completed episodes ended exactly one step late, none reached the target and was counted as failed, and
    the delay is the same for all configurations. Completion counts stand; steps and seconds there include one extra step. v4 scores at once, so
    its step counts are not comparable with v3.4. The running v3.4 run is left as it is. With the delay the finish check could have refused a correct finish.
  - Saying "done" twice in one step got past the finish check; now the agent has to pick an option.
  - A quoted search text ("renew passport") was taken for the page name and the other task words were ignored for ranking.
  - Memory of a site did not cover its other hosts (jquery.com / api.jquery.com).
  - The analysis text still said 5 vs 2 isolates the trained assessor.
  - Known and left: after two failed recovery attempts the next failure gets no note (3 of 172 in the v3.4 runs).
- **Third review (same day), from the lost v3.4 episodes.** Two new switches, both can be put `--off`:
  - `search_steps` (configurations 2-6): search text without words such as "box" or "reference", code names kept whole (`justify-content`, `array_map`);
    another text after a search that led nowhere; wait until the results have loaded; addresses the agent opened itself are not offered again.
    Measured on the 92 development tasks by typing the text into each site's search box (53 have a visible one): target among the first three
    links 31 -> 38. The tasks are development data, so this number is optimistic.
  - `focus_clicks` (3-6): the trained assessor called all 22 clicks into a text field a sure failure; that verdict is now put aside.
    Simple rules never had this problem, so it cost only the WebFARM configurations.
  - Bug: "done" given as the answer to a guard retry was not finish-checked. Bug: a broken guard retry lost the step.
  - Bug: the going-round-in-circles warning was lost after two recovery attempts, and its note listed the circling clicks as "do not redo, done".
  - Task flaw, not changed: `epa-recycle` accepts only epa.gov/recycle, but "Recycling Basics and Benefits" is another EPA page. Avoid such pairs in the new tasks.
- Tests: `tests/task2` 237 passed, 1 skipped; browser check 24/24. SeeAct: scripted tests only. Real model: not run with v4.

## 2026-12-30 — Six configurations written for both agents; 16 GB backend; Browser Use pilot 12/12
- **Configurations** (`src/web_agent/eval/task2/ablation.py`): Browser Use `A A2 A3 A4 A5 C`, SeeAct `S S2 S3 S4 S5 T` =
  alone / simple rules / assessor + guidance / no guard / no memory / full. Same loops with switches; A, B, C and T are
  unchanged (22 scripted episodes, 486 files identical between the old and new code). Simple rules: screenshot and URL
  unchanged, or the same action for the third time on a page. Guard off: nothing is blocked, the note no longer announces
  a block, failed actions still stay out of the option list.
- **Run script:** `freeze --agent browser_use|seeact`, `--backend qwen25_shared`; each configuration has its own memory folder
  `memory/<system>`; the report adds task-level sign tests (primary 6 vs 1; secondary 6 vs 2-5 and 5 vs 2 = trained assessor vs rules, Holm over the five), overall and per split.
- **16 GB backend** (`shared_model.py`): one model copy, LoRA off for the actor (bf16 autocast) and on for the assessor.
  6.2 GB loaded; storing the token tables in bf16 changed no output; prompts over 16,384 tokens run the feed-forward layers in
  blocks (bit-identical on a 19,773-token prompt); 36,273 tokens fit, 44,000 do not.
- **Pilot** `.task2-assets/comparison/pilot-six-browser-use-20261230` (epa-climate-change = development, cpanel-pricing =
  held-out, already used in October; 1 repeat; not a result): 12/12 finished, 0 infrastructure errors, 20-100 s per episode,
  97 prompts checked, largest 14,344 tokens. Each configuration ran only its own parts. The guard never fired and memory was
  never shown, so those two were exercised live only as far as storing records; their effect is covered by scripted tests.
  The long-prompt blocks were added after the pilot (no pilot prompt was long enough to use them).
  Final code vs pilot code: same answers on 4 replayed prompts, same 11/11 assessor outputs. Note: `actor-*-started.json`
  sorts the schema keys, so a prompt rebuilt from it is not byte-identical to the one the model saw.
- Tests: `tests/task2` 155 passed, 1 skipped. SeeAct S2-S5 have scripted tests only; not run on a real site (SeeAct is not
  installed here).
- **50 new held-out tasks written (2026-12-30): `configs/eval/task2/web_tasks_v3.json`** = the 42 v2 tasks unchanged + 50 new
  (21 new sites, all dataset val/test domains; navigation 18, multi-page 17, filter 6, form 5, search 4). The 42 old tasks keep their v2 rules;
  `compare_agents.py`, `run_agent.py` and `web_worker.py` now read v3 (v2 stays for the October results and figures).
  Each new task was walked start -> target over real links or the site search by a script, no agent or model. Rejected and why: in the file
  (IRS and Psychology Today block their own search, NPR never finishes loading, IKEA bookcases and kernel.org have several valid addresses).
  All 42 old tasks rechecked live today: still valid. Largest start-page prompt 12,718 tokens. Form tasks (user asked, same day):
  new `query` condition in `web_worker.task_complete` = page + submitted field values (case, spaces, number format ignored); 7 tasks use it,
  each filled in and submitted live from its start page, none satisfied before the last step. They replaced 5 navigation and 2 multi-page tasks.
- **Recheck of the 50 tasks inside the agent loop (same day).** Each one was completed in the real Browser Use episode loop with a
  script in place of the model: only elements Browser Use lists, only click/input/select/key/scroll, no typed URLs. 50/50 reachable,
  2-10 steps (median 4, limit 15), largest prompt 13,988 tokens (fits up to 36,273). `lichess-coordinates` was not reachable (link shows only on
  hover, the agent has no hover) and was replaced by `ilovepdf-page-numbers`. This shows the tasks are possible, not that the model solves them.
- `web_worker.open_start`: a start page answering HTTP >= 400 is retried after 10 s and 30 s, then the reset fails (infrastructure error, rerun).
  Before, a 503 start page (Statcounter, three browsers at once) was scored as an agent failure. SeeAct was not checked: not installed here.
- Practice with the real model on three forms outside the suite (first 3 of 6 episodes; not a result): alone 0/2,
  WebFARM 0/1. Causes are the actor's own: a field left empty, the wrong of two "Calculate" buttons. No harness error. Tasks not changed.
- **WebFARM v3.4: repeat rule** (`settings.repeat_rule = 3`, `ablation.RepeatRule`, both agents, configurations 3-6; 1 and 2 unchanged).
  Reason, from development tasks of the first run: the assessor judges single steps, so 14 TED scrolls (P(FAILURE) about 0.01) and
  11 clicks on one IETF menu button (0.33-0.45, as in October) never opened recovery, while the simple rules did on the third time.
  An action made for the third time on a page is now a failure even if the assessor disagrees; its output is kept under `trained`.
  Replayed on the saved development steps it fires in the TED, IETF and arXiv loops and once (a scroll) in Creative Commons.
  Live check, full WebFARM on 8 development tasks chosen for it (`dev-repeat-rule-20261230`, not a result): 4/8, the same as before the
  rule. TED won by the rule, Creative Commons lost by it (three useful scrolls); EPA, IETF and Stanford failed without the rule firing
  (missing action field five times, agent stopped early twice). The rule was not tuned further.
  Decided by the user before any held-out score was read. Disclose in the thesis: WebFARM differs from the October version by this rule.
- First run (commit b244039) stopped at 110/1,104 and kept as `.task2-assets/comparison/retired-six-browser-use-20261230`: not a result.
- **Browser Use run frozen and started 2026-12-30 on this PC** (second start, with the repeat rule, `qwen25_shared`, 1,104 episodes):
  `.task2-assets/comparison/six-browser-use`, user service `webfarm-browser-use`, log `.task2-assets/six-browser-use.log`,
  daily control with `scripts/lab.sh start|stop|status|report` (guide for the team mate: docs/DAILY_RUN_GUIDE.md; reports go to branch `results/live-six-browser-use`). The 17 source files in its plan.json must not change until it ends.
- Next: SeeAct pilot on the other PC (commands in docs/LAB_RUN_PLAN_2026-12-30.md 2.5), then freeze and run there.

## 2026-12-30 — Browser Use installed on the RTX 5060 Ti PC (live runs moved here)
- User decision: Browser Use runs on this PC (16 GB GPU, x86), SeeAct on another PC. LAB_RUN_PLAN still says PC 3 / PC 4.
- Installed: `.task2-assets/browser-use-env` (Browser Use 0.13.10 from the pinned archive, SHA-256 matches; all 105
  recorded package versions equal the DGX record) and `/home/aiub/kiyas/table2-envs/miniwob-feasibility`
  (Playwright 1.44.0, Chromium build 1117). Task 2 tests: 111 passed, 1 skipped.
- Prompt-size probe (scripted reply, not a result): real Browser Use on all 22 start pages, 44 prompts, 6,306-14,810
  tokens, median 7,719. Later pages of an episode were not measured and can be larger.
- GPU: actor + assessor loaded separately do not fit. One shared 4-bit base (LoRA off for the actor) uses 8.3 GB and gave
  the same output as the separate base on one 3,282-token prompt. The current float32 attention runs out of memory at
  about 8k tokens; bf16 autocast ran a real 14,810-token prompt at 14.3 GB peak in 11.4 s, 16k fits, 32k does not. Autocast changed a
  token in one test, so all six configurations must use the same mode.
- Superseded the same day: the low-memory load, configurations 2-5 and the links now exist (entry above).
- P4 calibration `manifest.json` pulled (commit 1572435, threshold 0.8390758037567139, checkpoint `71f867cc…` matches) and
  linked at `/home/aiub/kiyas/table2-evidence/`; `compare_agents.py freeze` works here (checked in a scratch folder).

## 2026-11-01 — Locked Web-Gold-40K test: Qwen2-VL-2B assessor (entry written 2026-12-30)
- `scripts/evaluate_locked_test.py` run on the DGX for checkpoint `9eaab6d2…`
  (`best_e6_outcome-mcc0.624.ckpt`), seed 42, code commit `d4e4bac`. Finished 14:35, 40 chunks.
  The result stayed only on the lab machine until this entry; it was not on GitHub.
- Validation re-scored first: outcome MCC **0.6242 = recorded 0.6242** (guard ±0.005), then the test opened.
- **Test (7,855 interactions, 1,861 recovery cases) vs validation:** step-failure MCC **0.611** (0.624),
  macro-F1 0.798 (0.809); recovery-outcome MCC **0.838** (0.796), macro-F1 0.918 (0.898), acc 92.7 %;
  memory MCC 0.664 (0.663), macro-F1 0.831 (0.830); failure type 0.513 (0.502); strategy 0.411 (0.389);
  action 0.257 (0.327); ECE 0.174 (0.163); bbox IoU 0.105. Files: `results/locked_test/qwen2vl_2b_gold_v2_8_dgx*`
  (JSON, log, per-chunk predictions, validation_vs_test.csv).
- The locked test is therefore done for Qwen2.5-VL-7B and Qwen2-VL-2B. Remaining: InternVL3.5-8B.

## 2026-10-27 — Locked Web-Gold-40K test opened once: selected Qwen2.5-VL-7B assessor
- `scripts/evaluate_locked_test.py` (from origin/Code 190be97) run on the DGX for checkpoint `71f867cc…`
  (`best_e0_outcome-mcc0.678.ckpt`, report `test_rows_read` = 0). The 26 Oct attempts never scored a chunk
  (PC rebooted at 12:12). Run 11:35–16:43, 40 chunks of 400 rows, resumable.
- Validation re-scored first: outcome MCC **0.6783 = recorded 0.6783** (guard ±0.005), then the test opened.
- **Test (7,855 interactions, 1,861 recovery cases) vs validation:** step-failure MCC **0.642** (0.678),
  macro-F1 0.821 (0.839); recovery-outcome MCC **0.854** (0.852), macro-F1 0.925 (0.925), acc 93.4 %;
  memory MCC 0.660 (0.695), macro-F1 0.828 (0.846); failure type 0.533 (0.542); strategy 0.363 (0.347);
  action 0.269 (0.318); ECE 0.100 (0.072); bbox IoU 0.126. Files: `results/locked_test/`
  (JSON, log, per-chunk predictions, validation_vs_test.csv).
- Added `scripts/locked_test_progress.py` (live read-only progress bar, terminal) and notebook cell 5b
  (live bar); notebook cell 4 now prints "already running" instead of raising.
- Next: add the test column to Table 1, RESULTS_FULL_REPORT.md and the handout.

## 2026-10-14 — web-v5-seeact-ours COMPLETE: WebFARM on SeeAct, 84/84
- Run 10:57–14:03 (+ one rerun of cPanel r0: browser page closed after navigation; completed).
  No plan amendments. **SeeAct 52/84 = 61.9 % → SeeAct + WebFARM 69/84 = 82.1 % [72.6, 88.9]**;
  helped 21 / hurt 4 / same 59, p = 0.0009; rescue 66 %, harm 8 %. Dev 60.0 → 77.5 (9/2, p 0.065),
  held-out 63.6 → 86.4 (12/2, p 0.013). Mean 182 → 123 s. BU+WebFARM vs SeeAct+WebFARM 11/8/65,
  p 0.65 (indistinguishable). Activity: 56 episodes with recovery, 97 attempts, 365 assessments,
  160 blocked, 31 gated, 155 option prompts (143 taken: link 58, search 42, Enter 36), guard 45/4,
  memory 81 written / 15 shown. Losses: GitLab r1 (blocked transient click + SeeAct 5-no-op stop),
  Debian security r1 (/security/index.en.html = target page, exact rule misses it; no other run saw
  the variant → candidate neutral re-score), black hole r0 (query 'box article black holes', same as
  C), EU countries r1. Doc: `docs/TASK2_WEB_V5_SEEACT_WEBFARM_RESULTS.md` (Tables 16–20);
  rows for all four systems: `.task2-assets/comparison/four_system_rows.json`.
- `docs/Results_Comparison_Handout.pdf` rebuilt (12 pages): "Ours" → WebFARM throughout; Table 4 gets the
  SeeAct rows (+20.2), Table 5 a SeeAct failure row, Table 11 is now a four-system per-task table generated
  from `four_system_rows.json`; new section Tables 12–20 (four-system completion, all paired tests, by split,
  rescue/harm, cost, recovery activity on both agents, SeeAct failure modes, T stop reasons, the four lost
  pairs) with "What this means" notes; summary and reference [11] SeeAct updated.
- `docs/FIGURE_PLAN_V2.md`: figure list for the two-agent paper. 12 recommended (M1, M2, B1, B3, C1 main
  two-agent bars, C2 transfer slope, C3 paired outcomes, C6 cost, D2 options on both agents, D3 failure-mode
  contrast, D5 intervention timeline, E2 SeeAct case study) + appendix (C4 per-task, E5–E7 pending the
  labelling script). 10 existing figures to regenerate with four systems; 5 new; fig8/fig10/fig13 merged or dropped.
- **Results figures v2 generated** (`docs/figures_v2/`, 16 figures × PDF/SVG/PNG, script
  `scripts/make_results_figures_v2.py`, captions in `docs/figures_v2/README.md`): R01 trained vs prompted
  (v1 unchanged), R02 confusion matrices (from Task 1 per-case records + scoring-only labels; MCC 0.649 /
  0.841 reproduced), R03 main two-agent bars, R04 transfer slope, R05 paired diverging bars, R06 cost,
  R07 step budget, R08 options on both agents, R09 failure modes (scroll vs click loops), R10 detector
  scores, R11 intervention timeline, R12 cPanel case (v1 layout renamed), R13 SeeAct EPA case; appendix
  A1 per-task, A2 per-site, A3 funnel. All numbers asserted against the handout tables; every figure
  rendered and checked for overlaps. Concept: grey alone / blue +WebFARM / red harm; agent by panel,
  line style (dashed SeeAct) or marker (square SeeAct). v1 figures in docs/figures/ kept.
- Case-study figures R12/R13 redesigned (user: too small, then too much text): now the WebVoyager/SeeAct convention - two rows (alone / + WebFARM), two 16:9 frames of 92 mm per row (60 mm was still unreadable; detail frames are zoomed crops), red box on the failing action, blue box on the target, small tags (scroll, x12, P(failure)), the chosen WebFARM option named in the frame label, two-line labels; details moved to the captions in docs/figures_v2/README.md. Found while doing it: raw SeeAct's EPA loop clicks the <dt> title row next to the real <a> link with the same words.
- Case studies final form (user showed a WebVoyager figure): one image per step, step1..step4 per case (docs/figures_v2/R12_case_browser_use_wikipedia/, R13_case_seeact_epa/), 90 mm each, orange box + callout on the acted element, red P1-failure tag, blue WebFARM-option tag, step label under the image; *_all.* = 2x2 preview. Browser Use example switched from cPanel (cookie overlay) to held-out Wikipedia 'Marie Curie' r0 (P = 1.00 at step 2; options search -> Enter). Superseded storyboard files removed (never committed).
- `docs/RESULTS_FULL_REPORT.md`: single detailed results report (Task 1 + Task 2 on both agents, mechanism, case studies, losses, limitations, files, paper wording). Pushed 2026-10-15.
- Next: commit/push everything; decide on the index.en.html re-score; error analysis across 4 systems;
  figures for the two-agent result; rename "Ours" → WebFARM at the end.

## 2026-10-13 — web-v4 resumed; design for SeeAct + framework (system T) written
- **web-v4-seeact COMPLETE 14:30: 84/84.** SeeAct 52/84 = 61.9 % [51.2, 71.6]; Browser Use 61/84 =
  72.6 %; Browser Use + WebFARM 72/84 = 85.7 %. WebFARM vs SeeAct: 23 better / 3 worse / 58 same,
  p < 0.001. Browser Use vs SeeAct: 18 / 9 / 57, p = 0.12. Dev 60.0 / 70.0 / 87.5; held-out 63.6 /
  75.0 / 84.1. SeeAct mean 182 s. Failures: 28/32 budget, 19/32 click loops (85 % CLICK), 56 rejected
  executions (stale/hidden selectors), 0 invalid outputs, 0 limit hits. Coursera r0 needed 4 reset
  attempts (intermittent `load`); plan.json amendments #2 (worker parse/act) and #3 (compare_agents T)
  recorded before the final resumes. Doc: `docs/TASK2_WEB_V4_SEEACT_RESULTS.md` (Tables 12–15).
- **T pilot (`seeact-ours-pilot`, 5 tasks) 5/5 completed** 15:20. EPA: 2 confident failures (0.98,
  0.91) → note + options → actor chose search / Enter / "Climate Change" link, executed as native
  SeeAct TYPE / PRESS ENTER / GOTO, 2 memory writes; cPanel: failure 0.99 → "Pricing" link GOTO
  (Playwright `load` timeout marked it rejected, but the navigation happened; completed). Gate held
  back 3 uncertain alarms (0.84, 0.67, …). Guard never needed. Whole pipeline works on SeeAct
  unchanged. Next: T full run `web-v5-seeact-ours` (84 episodes) on the user's go.
- Resumed `web-v4-seeact` 11:24 (69 done, 15 to run; interrupted/: debian-security r0, coursera r0,
  ietf-about r1). Autostop 16:45 armed.
- `docs/SEEACT_FRAMEWORK_INTEGRATION_PLAN.md`: design only. Reuse the agent-independent modules
  (assess, recovery_note, facts, experience memory, same_action, choose) unchanged; new glue loop
  `seeact_framework.py` with hooks: assessment async after finish, gate 0.9, note appended to SeeAct's
  "Previous Actions" block in turn 0, option prompt replacing the two turns, options mapped to SeeAct
  actions (GOTO/TYPE/PRESS ENTER/PRESS HOME/GO BACK), guard on turn 1 with element identity
  (tag_with_role, description) instead of xpath. live.py untouched. D3–D6 taken as proposed.
- **System T implemented** (same day): `seeact_framework.py` (`seeact_framework_episode`, ~300 lines;
  assess/gate/note/memory logic copied verbatim from live.assess_step), `seeact_worker.py` ops `parse`
  and `act` (additive; S path unchanged; web-v4 plan amendment #2), `compare_agents.py` system `T` +
  `seeact_pairs` report block. Tests: `tests/task2/test_seeact_framework.py` (6: helpers, failure →
  note → option executed as GOTO → memory write, note position + guard regeneration, 0.9 gate +
  moving-scroll rule, wall clock, settings guard); 112 Task 2 tests pass. Real-browser smoke of
  parse/act (TYPE, PRESS ENTER, GOTO, PRESS HOME, GO BACK) passed. **Not yet run with the model**:
  pilot after web-v4 finishes (GPU busy).

## 2026-10-11 — SeeAct raw baseline (system S) implemented; 5-task pilot started
- **System name decided 2026-10-13: WebFARM** (Failure-Aware Recovery and Memory for web agents).
  Replace "Browser Use + Ours" → "Browser Use + WebFARM", "SeeAct + Ours" → "SeeAct + WebFARM" in
  tables, figures and docs at the end (user: do the renaming last). REVIVE rejected.
- Full SeeAct run `web-v4-seeact` (84 S episodes, same plan as web-v3) started 12:08; at 16:23:
  66 results, 2 infra errors (Coursera reset timeout; debian-security r0 hit the 2700 s wall clock
  because SeeAct's element listing takes ~5 min/step on planet.debian.org). **Fixed 16:35:**
  seeact_live now records wall-clock exhaustion as a failed result (`stop_reason: wall_clock`);
  test added (8 pass); plan.json amendment #1 recorded; the Debian episode reruns on resume.
  Preliminary on 66 matched: BU 69.7 %, Ours 84.8 %, SeeAct 63.6 %.
- New: `src/web_agent/eval/task2/seeact_worker.py` (runs in `.task2-assets/seeact-env`; ops attach /
  prepare / finish / close; SeeAct 0.2.9.0 decision code untouched, model call moved out, CDP attach,
  three robustness guards), `seeact_live.py` (`seeact_episode()`, same budget/records/result schema as
  live.py), `seeact_common.py` (domain rule, action-type map). `compare_agents.py`: system `S`,
  `freeze --systems`, report adds `versus_baseline`. Tests: `tests/task2/test_seeact.py` (7) + 98 old pass.
- seeact-env: Python 3.12, playwright 1.44.0 (matches browser env), seeact installed `--no-deps` from
  the clone; its pins (litellm 1.35.32, openai 1.24) are gone from PyPI and only its API engines use
  them, which we never call. litellm 1.104 / openai 2.54 installed so the package imports.
- Scripted smoke (no model): type → Enter → Alan Turing page; GOTO google blocked and undone; invalid
  output → NONE; TERMINATE honoured. Needed a post-action settle (1 s + load ≤ 15 s) and a retry of the
  element listing during navigation ("Execution context was destroyed").
- **Finding (applies to web-v3 too):** the web_worker `score` op reads `page.url` without a Playwright
  round-trip, so it reflects the state as of the previous `observe` flush: in web-v3, 214/217
  URL-changing steps were scored one step late, identically for A and C (this is the "scored after the
  next step" note in the cPanel case study). The S loop keeps the same order (score, then observe) so
  the rule is unchanged; do not "fix" it mid-study.
- Pilot: `.task2-assets/comparison/seeact-pilot` (S only, 1 repeat: alan-turing, ted-talks,
  jquery-download, epa-climate-change, cpanel-pricing), 512-token limit (D1), autostop 16:45 armed.
- **Pilot result: SeeAct 5/5 completed** (2–5 steps, mean 96 s). Valid ELEMENT/ACTION/VALUE in every
  step; turn-0 reasoning 54–102 tokens, 0 limit hits (D1 settled: 512 is enough). One SeeAct-native
  stale-selector click failure on EPA (DOM changed during model time), recovered by SeeAct itself.
- Pilot infra fix: TED /talks never finishes web fonts → Playwright screenshot timeout (episode moved to
  interrupted/). Added web_worker's Chrome `Page.captureScreenshot` fallback to seeact_worker; recorded
  as a plan.json `amendments` entry; TED rerun completed in 3 steps.
- **Caution for the study:** on these 5 tasks web-v3 Browser Use completed 4/10 and Ours 9/10, so SeeAct
  (5/5) may be a stronger raw agent than Browser Use with this 7B actor. The pilot tasks were chosen
  where Ours rescued Browser Use (selection-biased) and ran 5 days after web-v3, so it is not a
  comparison. Only the full paired run (D2) can say where SeeAct stands relative to Ours.

## 2026-10-07 — SeeAct raw-baseline plan (analysis only, nothing implemented)
- User wants other raw open-source agents (no framework) on the same 42 tasks with the same
  Qwen2.5-VL-7B actor, first SeeAct. Plan: `docs/SEEACT_BASELINE_PLAN.md`.
- SeeAct source cloned read-only to `.task2-assets/external/SeeAct` (commit 2434627, pkg 0.2.9.0).
  Findings: 2 model calls per step; viewport-only element list with set-of-mark boxes; hard-coded
  `headless=False`; no local-model engine; crash on `None` element in the execute error path;
  pinned openai/litellm need a separate venv. Integration: CDP attach to web_worker's browser,
  split predict into prepare/finish so the orchestrator's model_worker does the generation.
- Found while checking baselines: web-v3 Browser Use already ran with its built-in loop-detection
  nudge (fired in 17 A episodes, 16 failed; 9 C episodes, 3 failed). Mention in the paper.
- Open decisions: D1 token limit (512 vs 1024 for SeeAct), D2 rerun Ours or only Browser Use as
  drift anchor.

## 2026-10-06 — web-v3 COMPLETE: 168/168 episodes, 84 pairs

- Resumed 12:42 (13 left); the Coursera r0 baseline episode hit a 60 s
  page-load timeout (infrastructure) and was rerun alone at 14:49 → completed.
- **Final (84 pairs, 42 tasks × 2 repeats):**
  - Baseline 61/84 = 72.6 % [62.3, 81.0]; ours 72/84 = 85.7 % [76.7, 91.6]
    (Wilson 95 % CI). Helped 13, hurt 2, same 69; exact sign test p = 0.007.
  - Development (40 pairs): A 28 (70.0 %), C 35 (87.5 %); helped 8, hurt 1;
    p = 0.039; rescue 8/12 = 67 %; harm 1/28 = 4 %.
  - Held-out (44 pairs): A 33 (75.0 %), C 37 (84.1 %); helped 5, hurt 1;
    p = 0.219; rescue 5/11 = 45 %; harm 1/33 = 3 %.
  - Per repeat: r0 A 28 / C 36; r1 A 33 / C 36.
  - Helped: cPanel pricing ×2, EPA climate ×2, bank holidays, renew passport,
    IETF RFCs, Wikipedia community portal, Alan Turing, Eiffel Tower, Marie
    Curie, GOV.UK driving licence, TED talks. Hurt: Wikipedia black hole (r0),
    jQuery API (r1).
  - Both systems failed on all 4 runs: debian-news, epa-recycle, noaa-weather.
  - Cost: mean episode 175 s (C) vs 220 s (A); on the 59 both-completed pairs,
    mean steps 3.32 (C) vs 3.08 (A).
  - Recovery activity (C): 31/84 episodes had ≥1 recovery, 55 recovery
    attempts, 69 option choices, 30 guard blocks, 22 uncertain alarms gated,
    memory shown 10 times, 34 memory writes.
- Next: error analysis (labelling script over all 168 episodes, taxonomy
  F1–F6, pipeline stages for C, tables E1–E3, case studies).

## 2026-10-05 — web-v3 resumed (74/168 done, 94 to run)

- Network back (gov.uk, epa.gov, ietf.org 200). Frozen sources unchanged.
- **Outage rule (decided before resuming, applied to all counted episodes of
  both systems):** an episode with any `chrome-error://` observation is
  infrastructure. Yesterday's outage was intermittent DNS failure, 32 reset
  failures between 13:44:15 and 16:44. Only one counted episode matched:
  `0-ietf-process-rfcs-C` (observations 4–7 chrome-error; ended 13:44:15, the
  second the outage began). Moved to `interrupted/…-network`, logged in
  `interrupted.jsonl`, will be rerun. `0-noaa-weather-C` (about:blank, no
  network-error evidence) and the hurt pair `wikipedia-wiki-black-hole` stay
  counted.
- Run resumed 12:04; auto-stop armed for 16:45.

## 2026-10-04 (end of day) — web-v3 partial: 75/168 episodes, auto-stopped 16:45

- **Partial report (37 complete pairs; not final):** baseline 26/37, ours
  34/38 episodes; helped 8, hurt 1, exact sign p = 0.039.
  - development: 26 pairs, baseline 18, ours 24, helped 6, hurt 0.
  - held-out: 11 pairs, baseline 8, ours 9, helped 2, hurt 1.
  - Helped: EPA climate, bank holidays, renew passport, Wikipedia community
    portal, Alan Turing, Eiffel Tower, Marie Curie (all r0), TED talks (r1).
  - Hurt: `wikipedia-wiki-black-hole` r0 — ours ended on "Black Holes and
    Baby Universes…" with 5 invalid actor outputs (native_max_failures).
- **Network outage during the run:** 31 episodes failed at reset with
  `ERR_NAME_NOT_RESOLVED` (lab DNS/internet down for a stretch). They are
  infrastructure errors: not counted, rerun automatically on the next `run`.
  The run had reached episode 107/168 (repeat 1) when stopped.
- **To check before resuming:** two counted C episodes ended on a browser
  error/blank page (`0-ietf-process-rfcs-C` chrome-error, `0-noaa-weather-C`
  about:blank) and may be outage-damaged. Decide a neutral rule (e.g. an
  episode whose final page is a browser error page is infrastructure, for
  both systems) *before* looking further, then rerun those.
- Also today: `docs/RESULTS_COMPARISON_WITH_LITERATURE.md` (Tables A–D) and
  `docs/Results_Comparison_Handout.pdf` (5 tables + plain-English notes for
  the supervisor; PDF not pushed).
- Resume: same command as the runbook with `web-v3`; ≈ 93 episodes left
  (≈ 6–7 h).

## 2026-10-04 — Task suite v2 (exact-page rules, held-out split); web-v3 run started

- **Decision (user):** drop the two invalid tasks (arXiv paper, Debian distrib)
  rather than reword them; replace them with clean tasks.
- **`configs/eval/task2/web_tasks_v2.json`** — 42 tasks:
  - `development` (20): the 18 kept v1 tasks + `arxiv-list-math-recent` and
    `debian-news`. Recovery v3–v3.3 was designed while observing 10 of these.
  - `held_out` (22): written and live-verified today, before any agent run on
    them. Domains all from the dataset: Wikipedia ×3, Wiktionary, GOV.UK ×2,
    EPA ×2, IETF ×2, WordPress ×2, Yale, Wisconsin, NOAA, europa.eu, GitHub,
    GitLab, Nextcloud, Coursera, cPanel, Stripe.
  - Rejected after live check: w3.org and loc.gov (Cloudflare challenge),
    creativecommons /about and harvard /admissions (redirect elsewhere).
  - **Rules:** `page` (exact host+path, no www/query/fragment/trailing slash),
    `page_prefix` (list pages), `site` (jQuery API). Fixes the v1 substring
    leaks (ephemeral_lake, TED single talks, Yale/IETF/Stanford sub-pages).
    `url_contains` kept in code for reproducing v1 runs.
  - Creative Commons target metadata updated to `/cc-licenses/`.
- `web_worker.task_complete` implements the rules; `STOPWORDS` gained
  you/your/is/are/all/need/… (arXiv "Yang You" link bug).
- `compare_agents.py`: plan schema `web-comparison-v2` carries each task's
  split; `report` adds per-split pairs, helped/hurt, sign test, rescue rate on
  baseline failures and harm rate on baseline successes.
- Tests: `tests/task2` **98 passed** (new: rule unit tests; every v2 target
  satisfies its own rule and no start page does).
- **`comparison/web-v3` frozen 11:26** (168 episodes = 42 × 2 × 2; gate 0.9,
  recovery v3 + options). Run started 11:27, log `comparison/web-v3.log`;
  auto-stop armed for 16:45. Expected ≈ 16–18 h total → finishes on day 3.

## 2026-10-01 (end of day) — v3.3 status, task audit, docs for the methodology

- **Final v3.3 rerun (16:20):** EPA ✓ (13 steps). The chain was P1 1.00 at
  the page bottom → "scroll to top and search" → type → Enter → "Open the link
  'Climate Change'". The TED rerun was also ✓ (14 steps); it is an extra sample,
  and the first v3.3 TED attempt (false "done" at step 0) stays counted as ✗.
- **Development totals since v3:**
  - Rescue set (baseline failed 10/10): **8/21**. IETF, TED and EPA were
    rescued repeatedly (8/13); arXiv and Debian 0/8.
  - Harm set: **10/10 completed** (no harm).
- **Task audit (live, no model):**
  - Substring rules are too lenient:
    - `wiki/ephemeral` matched `ephemeral_lake`: 2 false completions, both
      for system C. web-v2 C is corrected from 21 to 20/38 and hurt from 6
      to 7.
    - TED's homepage has 101 `/talks/<slug>` links that satisfy
      `ted.com/talks`.
    - Yale, IETF and Stanford sub-pages also satisfy their rules.
  - Creative Commons: the target metadata is stale; the new URL is
    `/cc-licenses/`.
  - arXiv: the title-only search never shows 1706.03762 in the top 50 (it
    ranks first with "Vaswani"), so the task is infeasible as written.
  - Debian: the goal names "Getting Debian", but the link text is "Other
    downloads" and the page title is "Download Debian"; "Download" is an ISO
    file.
  - **Author decisions (2026-10-01, to apply Sunday):**
    - arXiv: add the author. 'Search arXiv for the paper "Attention Is All
      You Need" by Vaswani et al. and open its abstract page.'
    - Debian: reword. "Open the Debian web page that lists the different ways
      to download Debian (a web page, not an installer file)." 
- **Docs for writing the methodology at home:**
  - New `docs/TASK2_FAILURE_AWARE_AGENT_METHOD.md`: the full method with
    every setting, the evidence behind each decision, the evaluation protocol,
    development results, the audit, and threats to validity.
  - `AGENT_BUILD_EXPLAINED(_BN).md` gained Step 9 and a status update.
  - The runbook has a status note.
- **Sunday plan:**
  1. Write `web_tasks_v2.json` with exact-page rules and the two decided
     goals.
  2. Add the `you` stopword.
  3. Add about 20 held-out tasks and verify them live.
  4. Freeze `web-v3` and start the paired run (about 16 h over about 3 lab
     days).
  5. Report development and held-out tasks separately.

## 2026-10-01 — Evidence-based analysis of baseline failures; recovery v3

Target, set by the user: tasks that Browser Use alone fails must be completed by
our system. Browser Use still performs every action; the action head is not used.

- **The 11 baseline failures in web-v2:**
  - 9 are no-progress loops:
    - arXiv ×2: the query was typed into the header search input, which is
      hidden at 1280 px; then the actor clicked the input 10–13 times. Its
      own eval: "cannot see it in the image".
    - Debian ×2, EPA ×2, TED r0: scrolling down long after reaching the page
      bottom.
    - IETF ×2: a megamenu toggle clicked 5 times, then scrolling on the wrong
      page.
  - TED r1: false "done" at step 0.
  - jQuery API r1: invalid output format from step 0.
- **P1 detection is not the bottleneck:**
  - In ours, the first confident FAILURE (≥0.9) came at steps 0–2 for arXiv,
    Debian, EPA and TED; IETF only at step 9 (the toggles scored 0.45 because
    the page did change).
  - On completed episodes, only 2 of 40 non-terminal steps scored ≥0.9, and
    both were real failures.
- **The response was the bottleneck:**
  - After advice, the actor repeated the identical action every time.
  - The advice also showed weak heads: Table 1 failure-type macro-F1 0.542,
    strategy macro-F1 0.493, action macro-F1 0.318.
  - Reliable heads: outcome MCC 0.678, recovery outcome 0.852, memory 0.695.
- **Page probe (no model)** for goal-matching links on the start pages:
  - Found: TED "/talks", jQuery "api.jquery.com", IETF "About RFCs" (hidden
    in a menu), and the arXiv "Search" page.
  - EPA and gov.uk have no direct link, but each has a search box.
  - The Debian /distrib link is labelled "Other downloads" and shares no word
    with the goal, so it is not found.
- **v3 implemented** (`recovery_mode: v3` in `qwen25_v1.json`):
  1. Assessment overlaps the next step. Browser Use captures the page first,
     then `LocalInternVL.ainvoke` awaits the assessment before generating, so
     the actor sees the page at the baseline's moment.
  2. On a confident FAILURE, `recovery_note` sends plain text: the outcome
     verdict plus observable facts from the new web_worker `facts` op. Facts:
     page unchanged, page bottom, typed field not submitted (Enter or its
     button), goal-matching links including hidden ones, search box present,
     P4 experiences.
     - Failure-type and strategy labels are logged, never shown.
     - `facts` sees only the goal text, never the completion rule.
  3. Repeat guard: an action judged failed (same type, element xpath and
     value; scroll direction when the page did not move) is blocked on that
     URL. The actor is asked again up to 2 times; if it insists, the action
     runs (no substitution).
  4. Recovery per episode raised from 4 to 15; wall clock 2700 s; memory goes
     inside the note as a single generation.
  - Tests: `tests/task2`, 79 passed.
- **2-hour check** (`.task2-assets/v3-check.log`, ours only, fresh memory):
  - Rescue set: arXiv, Debian, EPA, IETF, TED. The baseline failed 2/2 on
    each. **Pass: ≥3 of 5 completed.**
  - Harm set: Alan Turing, photosynthesis, bank holidays, serendipity, jQuery
    download. **Pass: ≥4 of 5 completed.**
  - Only if both pass: a new full paired run.
  - The first launch was killed after 30 min by the tool's background limit
    (only arXiv finished). The remaining 9 tasks were relaunched detached
    (`setsid nohup`), log `.task2-assets/v3-check-2.log`.
- **v3 check, partial results:**
  - **arXiv ✗**, but the loop was broken. The actor followed the note's
    "Search" link to arxiv.org/search, typed the query there and reached the
    results page, then clicked a footer link. Weaknesses seen:
    - The block list was reset by `?query=` URL changes.
    - The guard was overridden 3 times.
  - **Debian ✗**: the note stopped the scrolling. The actor then chose the ISO
    "Download" link, which Browser Use failed to execute 5 times in a row
    (native_max_failures). Executor-rejected actions were not blocked.
  - **EPA ✗**: the actor understood it should search (guessed `/search`,
    clicked the box 3 times) but never typed the query.
  - **IETF ✓ (rescued; the baseline failed 2/2):**
    - Step 2: P1 flagged the scroll 0.98.
    - The note listed the hidden "About RFCs" link.
    - The actor navigated to it and completed the task in 5 steps.
- **Diagnosis:** after the loop is broken, the actor knows *what* to do (search,
  use a link) but often cannot produce the right Browser Use action JSON.
- **v3.1 implemented** (code + tests ready; launch after the v3 check ends):
  - **Recovery options** (`recovery_options: true`): after a confident
    failure, the actor gets a short question with the screenshot, task and
    note, plus 2–5 numbered concrete actions built from page facts. It answers
    a number; the chosen action is returned as Browser Use's own AgentOutput
    and executed by Browser Use. "0" falls back to normal generation.
    - Options: open goal-matching link; search the site for the goal phrase,
      with an automatic "press Enter" follow-up option; Enter to submit a
      filled field; scroll to top; go back.
    - Options already blocked are not offered.
    - All option actions were validated against the real AgentOutput.
  - Blocks are scoped to the page path (the query string is ignored).
  - Executor-rejected actions are blocked.
  - Scrolls are omitted from the note's "already done" list.
  - Tests: 85 passed.
- **v3 check final (13:09):**
  - **Harm set 5/5 completed (PASS).** Alan Turing, photosynthesis and bank
    holidays, all lost in web-v2, are now completed; bank holidays needed 2
    recoveries.
  - **Rescue set 1/5 (FAIL):** IETF ✓; arXiv, Debian, EPA, TED ✗.
  - TED: the note listed the hidden "TED Talks → /talks" link first, but the
    actor kept scrolling. The page is 13 screens long, so each scroll moves it
    and is not blocked.
- **v3.1 check launched 13:09** (same 10 tasks, fresh memory
  `experience-memory/v31-check`, log `.task2-assets/v31-check.log`).
- **v3.1 check final (14:23):**
  - **Harm set 5/5 (PASS again).**
  - **Rescue set 2/5:**
    - EPA ✓: the scroll was blocked, then the actor navigated to
      /climate-change itself.
    - TED ✓ in 4 steps: P1 0.98 at step 1, the options listed "Open the link
      'TED Talks'", the actor answered 1, and Browser Use navigated to /talks.
    - arXiv ✗: the search option worked and reached the results page, but
      arXiv sorts newest first, so the 2017 paper is not shown; later a
      `chrome-error` page appeared.
    - Debian ✗: the ISO "Download" link failed in Browser Use 5 times; the
      guard was overridden.
    - IETF ✗: my options capped goal links at 2, which cut the third-ranked
      "About RFCs" (the link v3's note led to). The actor took the wrong
      search box instead ("Search the email archive").
  - Across v3 and v3.1, three distinct baseline-failed tasks were rescued:
    IETF, EPA, TED.
- **v3.2** = v3.1 with all 3 goal links offered as options (tests 85 passed).
  Rescue-only check launched 14:23, log `.task2-assets/v32-check.log`. Harm set
  not rerun: the change only affects options after a confident failure, and
  harm was 5/5 under both v3 and v3.1.
- **v3.2 rescue result (15:13): 2/5.** IETF ✓ (the link fix worked) and TED ✓
  (2/2 since v3.1). EPA ✗, arXiv ✗, Debian ✗.
  - EPA failure: at the page bottom, Browser Use's element list omits the
    off-screen header search box, so no search option was offered (only "top"
    and "back", both refused).
  - Later the actor searched by itself and reached the "climate change"
    results. P1 said SUCCESS, so no help followed, and the actor clicked
    "Inspector General". arXiv failed the same way after its search.
- **v3.3**:
  - Search is a three-step recovery plan: type, then a press-Enter option,
    then an "open a goal-matching link on the results page" option (facts
    fetched on the results page).
  - If the search box is off-screen, the option is "scroll to top and search"
    (scroll, then a search option).
  - Tests: 85 passed.
  - Rescue-only check launched 15:14, log `.task2-assets/v33-check.log`.
- **v3.3 result (15:45):**
  - IETF ✓ in 5 steps (2/2 with three links).
  - TED ✗: the actor said "done" at step 0, so no action and nothing to assess
    (same as baseline TED r1).
  - arXiv ✗: result titles are not links, so goal-word matching found
    "Yang You". "you" is missing from STOPWORDS; fix later.
  - Debian ✗.
  - EPA: infrastructure error, not counted. The search plan ran ("scroll to top
    and search" → type → Enter → results page), then `observe` crashed in
    `bind_controls` ("hit point outside its own target box").
- **Worker fix:**
  - `observe` tolerates a `load` timeout (the Stanford cause, 4/4 episodes
    lost in web-v2) and control-extraction errors (controls only feed memory
    applicability).
  - Both are recorded in the observation.
  - Applies equally to A and C.
  - EPA and TED rerun launched 15:46 (log `.task2-assets/v33-rerun.log`).
- **Memory note:** in today's checks, 58 of 60 retrieved candidates were
  excluded as SAME_EPISODE. Each task ran once with an empty store, so reuse
  was never possible; the memory head's storage decisions did run (writes 1–4
  per episode). Training memory: acc 0.858, F1 0.846, MCC 0.695 at epoch 0
  (0.695–0.708 over epochs 0–3), against a majority baseline of acc 0.620.
  Reuse will be measured in the paired run (2 repeats sharing a store).
- **Thesis title fixed by the user:** "A multimodal framework for failure
  detection, adaptive recovery, and experience memory in autonomous web
  agents" (memory wording decided by the user).

## 2026-09-29 — Pilot loss traced to vague recovery advice; advice v2

- Pilot (`comparison/pilot-v1`, stopped at 2/12): Wiktionary "serendipity" —
  baseline completed in 3 steps; ours failed.
- Trace: step 0 identical and correct (TYPE; P1 SUCCESS 0.92, no advice sent).
  Step 1 diverged **before any advice** (actor noise): baseline clicked the
  Search button, ours clicked a suggestion div that did nothing. P1 correctly
  flagged it (FAILURE 0.99, ACTION_MISMATCH, REPLAN). With only "FAILURE /
  REPLAN" and a raw element index as advice, the actor concluded the text was
  not entered and **retyped "serendipity" into the same box**, producing
  "serendipityserendipity", and never recovered.
- Design fix (`recovery_advice` v2 in `assessment.py`, wired in `live.py`): the
  advice names the failed step in observable terms (action, element, value,
  whether the page changed), lists the steps P1 already judged successful with
  "do not redo these", and explains failure-type and strategy labels. It still
  never selects an action. Test added in `tests/task2/test_assessment.py`.
- Second design flaw, found in the 20-task development run
  (`demo/20260928T122723-web-20tasks-ours-s0`): P1 flags **correct TYPE steps**
  as FAILURE (Alan Turing 0.59, Eiffel 0.55, passport 0.85, plus a click at
  0.52). Typing changes few pixels, which is the same "small change = failure"
  bias seen on MiniWoB. Every such false alarm opened recovery. On Alan Turing the actor then
  retyped twice into another element and the task broke. Across the run, all
  non-terminal false alarms on completed tasks were < 0.9; genuine first
  failures were 0.95–1.00 (the exceptions ietf 0.63 and stanford 0.75 had recovery marked
  SUCCESS).
- Fix: **recovery trigger gate**, `settings.recovery_trigger_probability = 0.9`
  in `qwen25_v1.json`. Recovery opens only on argmax FAILURE with P(FAILURE) ≥
  0.9. An uncertain failure sends no advice and is not listed as succeeded, and
  is logged as `gate-NNNN.json` and `counters.uncertain_failures`. The argmax label is
  unchanged. Threshold chosen on development data before any web comparison
  outcome with this code. Test: `test_only_confident_failure_opens_recovery`.
- Tests: `tests/task2` 64 passed.
- Live check of advice v2 (without the gate, started before it was added):
  `demo/20260929T123957-web-4tasks-ours-s0`.
  - **Serendipity**: now completed by ours. The step-1 wrong click was flagged
    (0.99). The actor did not retype; it clicked another element and reached the
    page.
  - **Ephemeral**: completed.
  - **Alan Turing**: step 0 correct (P1 SUCCESS 0.20, no advice), then five
    invalid actor outputs. The actor hallucinated "article opened" and emitted
    `DoneAction` instead of `done`. This is an actor limit independent of our
    system; outputs are not repaired, by rule.
  - **Photosynthesis**: `Page.goto` timeout, infrastructure only.
- `web-v1` is superseded. **`comparison/web-v2` frozen 2026-09-29 13:06** (80
  episodes, gate 0.9, advice v2). The run started 13:06, logs to
  `comparison/web-v2.log`, and is resumable: stop before 17:00, rerun `run` tomorrow.
  Auto-stop armed for 16:45 (scratchpad `autostop.sh`, logs to
  `comparison/web-v2-autostop.log`).
- web-v2 check after the first 6 tasks (repeat 0, 14:18):
  - Both completed: Eiffel, photosynthesis, serendipity (ours recovered after
    2 recovery attempts), ephemeral.
  - Both failed: arXiv abs.
  - Discordant: **Alan Turing, baseline ✅ / ours ❌**. Ours emitted
    `DoneAction` (invalid schema) five times from step 2.
  - The Alan Turing step-2 actor prompts of A and C were diffed. `advice` is null in both (step 0
    was P1 SUCCESS), no memory context was added, and the only differences are
    live-page noise (element indices, the value field mid-autocomplete
    "Alan Tur" vs "Alan Tu", suggestion ids).
  - So this loss is actor sensitivity to page noise under greedy decoding, not an input from our system.
    The user decided: no change, let it run.
- 16:38: run stopped manually at the user's request; auto-stop timer removed.
  **41/80 episodes saved.** The interrupted episode is rerun on the next `run`.
  Resume tomorrow:
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src:scripts systemd-inhibit --what=shutdown:sleep .task2-assets/browser-use-env/bin/python -u scripts/compare_agents.py run .task2-assets/comparison/web-v2 >> .task2-assets/comparison/web-v2.log 2>&1`
- 2026-09-30 10:57: resumed. Frozen sources unchanged, 41/80 already done.
  Three folders were moved to `interrupted/`: the Stanford r0 A+C pair (page-load
  timeout, infrastructure) and the Eiffel r1 A episode (the manual stop).
  Auto-stop moved to `.task2-assets/comparison/autostop.sh`, because the /tmp
  scratchpad does not survive a reboot. Armed for 16:45.
- **web-v2 result (2026-09-30 14:18)**: 76/80 episodes. The Stanford task timed
  out on page load after its 2nd click in all 4 attempts (A and C alike;
  `observe` waits 30 s for the `load` event), so it is excluded for both systems.
  - Completion on 38 pairs: **baseline 27/38, ours 21/38; helped 0, hurt 6,
    exact sign p = 0.031.** Ours is significantly worse.
  - The gate did its job: 9 uncertain failures were suppressed in 7 episodes,
    and all 7 completed.
  - Memory shown 3 times, 25 writes. Mean episode time: A 250 s, C 344 s.
- Cause A — **latency side effect** (3 losses: Alan Turing r0/r1,
  photosynthesis r1). No advice was sent. The synchronous P1 call delays the
  actor's next observation by tens of seconds, so the actor sees a settled page:
  Browser Use's orange interaction highlight has faded and every suggestion
  thumbnail has loaded (screenshots compared). Under greedy decoding the actor
  then hallucinates completion and emits invalid `DoneAction` five times. The
  baseline never did this on these tasks.
- Cause B — **advice misleads after a correct detection** (3 losses: bank
  holidays r0/r1, serendipity r1).
  - Bank holidays: the real error was TYPE with an empty value. P1 outcome was
    right (0.95), but its failure type said PERCEPTION_ERROR ("wrong element")
    and its strategy said REPLAN. The actor then clicked the same box 13 times.
    The baseline simply retyped with text.
  - Serendipity r1: the advice listed the typed step as succeeded, yet the actor
    retyped 10 times. The recovery-outcome head also called a retype SUCCESS.
  - The categorical failure-type and strategy heads are weaker than the outcome
    head and should not be presented as a diagnosis.
- Proposed v3 (not implemented; awaiting the user):
  1. Remove the latency effect: capture the next browser state immediately, as
     the baseline does, and let the actor call wait for the assessment.
  2. Advice gives only the reliable outcome plus observable facts (e.g. "typed
     value was empty", "page unchanged"). No failure-type or strategy labels.
  3. Block an exact repeat of an action that P1 judged failed.
- Candidate for v3, only after web-v2 completes: block exact repeats of an action P1 judged
  failed (same type + element + value). In arXiv abs, ours got 4 recovery
  advisories but the actor kept clicking the same input.

## 2026-09-28 — P1 on MiniWoB: no signal, not a rendering problem

- Measured on all 122 live Qwen2.5 assessments (17 episodes): P1 labels 100%
  FAILURE, including all 32 steps of MiniWoB-completed episodes; P(failure)
  0.92–1.00.
- Rendering diagnostic (recorded transitions re-assessed; original 332×214,
  upscaled onto 1280×720, pasted on a 1280×720 page): 100% FAILURE in every
  condition; mean P(failure) 0.95–0.99 for both completed and failed episodes.
  Screenshot size is not the cause, and no threshold can separate them.
- Consequence: on MiniWoB, B/C recovery is triggered on every step and P4 stores
  every incident as "not resolved"; any B/C gain there could not be attributed to
  trained diagnosis. In-domain (Task 1) the same heads reach interaction MCC 0.649.
- Options (no full-model retraining): run the agent on real websites (training
  domain), or adapt only the small heads/probe on frozen features using labelled
  MiniWoB transitions.
- **Correction (user):** the dataset is the user's own collection
  (`web_agent_gold_v16_500_domain_40k`, 500 real domains), not Mind2Web.
- **Runtime path verified correct:** 240 validation rows through the exact Task 2
  bridge give accuracy 0.825, MCC 0.647 (Task 1: 0.649), predicted FAILURE 54% vs
  gold 56%. Swapping MiniWoB's domain to `apple.com` or its goal to a training
  template leaves 100% FAILURE — the screenshots drive it.
- **Root cause:** in the training data, SUCCESS steps change a median 36% of
  pixels (FAILURE 0.7%; 34% of FAILURE steps identical). MiniWoB steps change a
  median 0.19% (73% under 1%). The heads learned "visible page change = success",
  which real sites exhibit and MiniWoB widgets do not. The 15 identical MiniWoB
  transitions are genuine no-effect actions (non-interactive clicks, TYPE into a
  checkbox) — FAILURE is correct for those.
- **Real-website suite built** (`docs/TASK2_WEB_SUITE.md`): 20 tasks on 15 sites
  from the dataset's domains, 1280×720, URL-rule completion never shown to the
  agent; `web_worker.py`; runner `--suite web`. First live check: P1 gives
  SUCCESS on correct real-site steps (P(failure) 0.00–0.36), FAILURE on a
  bot-block page. DuckDuckGo and Opera removed, Debian goal reworded (engineering,
  before any comparison). 59 Task 2 tests pass.
- **20-task analysis run (ours):** 12/19 completed, 1 infra error. P1 SUCCESS rate
  57% on interaction steps of completed episodes (median P(failure) 0.34) vs 18%
  on failed episodes (1.00); recovery 80% vs 8%. MiniWoB was 0% everywhere. The
  P1 problem is solved by running in the training domain. Fixes from the run:
  runner prints errors and continues instead of hanging; control-snapshot shape
  bug in the rounding clamp; CDP screenshot fallback when fonts never load (TED).
- **Comparison prepared and frozen:** `scripts/compare_agents.py` (freeze / resumable
  run / report with exact sign test). Plan `.task2-assets/comparison/web-v1`:
  20 tasks × 2 repeats × 2 systems = 80 episodes, order alternates per task,
  memory empty at start, 15 steps; refuses to run if any frozen source changed.
  Smoke (jquery-download): baseline and ours both completed; report works.
  Runbook: `docs/TASK2_WEB_COMPARISON_RUNBOOK.md`. **Next (2026-09-29, 10:00):**
  start the run (~6 h), then `report`.

## 2026-09-27 (later) — Agent build first; P4 rebuilt as experience memory

- **User direction:** build the complete agent (Browser Use + our pillars) first;
  the with/without comparison comes later. The v1 headroom screen stopped at 12/75
  (`review_required`, preserved, not a result).
- **Runner:** `scripts/run_agent.py --task T --mode baseline|ours --seed S [S ...]`
  prints a per-step pillar trace; several seeds share one model load and one
  memory store. Browser Use leaves background tasks alive, so the runner exits
  explicitly after saving results.
- **P4 analysis:** the old label store could never help (all 1,974 items lack
  corrective values and element info; 93% always excluded; PC-01 space; read-only).
- **P4 rebuild (`src/web_agent/memory/experience.py`):** incidents opened by P1 are
  recorded with Browser Use's `interacted_element`, P1 diagnosis/strategy, every
  recovery attempt and P1's verdict; the trained memory head (P(store) > 0.5)
  decides writes; resolved and unresolved incidents kept; keys are the selected
  Qwen2.5 memory embedding; retrieval is same-page, top-3, threshold, and requires
  a recorded element visible now. Design and findings: `docs/P4_EXPERIENCE_MEMORY.md`.
- **Calibration finding:** Qwen2.5 memory embedding of the 1,974 training
  transitions — threshold 0.839 (strict relevance), but AUC 0.60 and median top-1
  cosine 0.989: a store classifier, not a retriever. Hence page scoping.
- **P1 finding:** on click-checkboxes-soft the failure head flags nearly every
  checkbox click (P ≈ 0.97–1.00), including correct partial progress.
- Tests: 58 Task 2 tests pass, incl. a live-loop import check inside the isolated
  Browser Use env (caught a numpy import leak).
- **Live P4 demos:** login-user 3 seeds (fresh store): 3 written, admitted and
  shown in episodes 2–3 with concrete element advice; 3/3 completed.
  click-checkboxes-soft: 5 written, element advice correctly not transferable
  across randomised resets; bug fixed (element-less records now excluded).
- **Bottleneck is P1 on MiniWoB:** correct steps are labelled FAILURE, so stored
  experiences say "not resolved" for successful sequences. Next development item:
  measure and address P1 (failure and recovery-outcome heads) on live transitions.

## 2026-09-27 — Task 2 moved to Qwen2.5-VL-7B; headroom protocol task2-qwen25-v1

- **Catch-up, 2026-09-14..23 (previously unlogged):** Task 1 offline assessment
  completed for InternVL (`TASK1_INTERNVL_DUAL_V2_RESULTS.md`) and the selected
  Qwen2.5-VL-7B (`TASK1_QWEN25_DUAL_V1_RESULTS.md`, heads interaction MCC 0.649,
  recovery MCC 0.841, 240/240 and 120/120 valid). Task 2 native Browser Use
  development v4 passed its audit (A/B/C each 4/4). Figures in `evalution/table-02/`.
- **09-16 Task 2 final-run stop diagnosed:** `task2-native-evaluation-v1` stopped
  at 3/90 because the host was powered off from the desktop dialog at 16:50:59
  (journalctl). Not a code defect. Stop receipt written; status set to
  `stopped_superseded`; the 3 episodes stay immutable and unpooled.
- **User decisions:** Qwen2.5-VL-7B (PC-02, validation-selected) is the model for
  Task 2 — frozen base as Browser Use actor, trained heads as assessor. Memory
  keeps the original PC-01 query encoder (store embedding space). Browser Use stays
  the actor framework; AgentLab GenericAgent is the fallback.
- **Why tasks change:** in every saved v1/dev episode the base agent solved the
  task in one step, so B−A was zero by construction. New protocol
  `configs/eval/task2/qwen25_v1.json`: A-only headroom screen (15 harder families
  × 5 resets), frozen selection rule (keep 1–4/5 families, closest to 50%, max 10,
  min 6), A/B/C development, then evaluation with ~100 pairs per contrast on
  disjoint reset seeds. Wall-clock cap raised to 1,800 s as a safety bound so
  assessment latency cannot end B/C episodes; call/executor budgets unchanged.
- **Code:** `campaign_v2.py` (config-driven phases, pid in status), Qwen backend in
  `model_worker.py`, `Qwen25TransitionAssessor` (argmax unchanged, probabilities
  logged), audit generalised (actor label, per-family, A-only screen),
  `task2_supervise_v2.py` (systemd shutdown inhibitor),
  `task2_regression_receipt.py`. 46 Task 2 tests pass (39 old + 7 new); receipt
  `.task2-assets/task2-regression-qwen25-v1.json`.
- **Engineering:** `.task2-assets/engineering-model-qwen25-v1/` PASS — Qwen head
  bridge logits equal Task 1 route, PC-01 memory replay identical, actor ~2 s/call.
- **Live smoke v1 (defect):** Qwen wrapped valid native JSON in a whole-response
  ```` ```json ```` fence after the advisory message; strict parsing rejected it and
  greedy decoding repeated it until `native_max_failures` (B/C failed, A passed).
  Fix: the upstream Browser Use 0.13.10 Ollama `_JSON_FENCE_RE` rule, in the adapter
  and the audit; body never edited; test pins it to the upstream source.
- **Live smoke v2 → host freeze (defect):** enter-text A/B/C all completed, then the
  host OOM-froze at 12:01 during `click-checkboxes-soft`. Reproduced by replaying the
  recorded requests: peak 23–29 GB/call, but the PyTorch caching allocator kept
  ~12 GB per distinct sequence length; GB10 GPU memory is host RAM. Fix:
  `expandable_segments`, `empty_cache()` after each op (numerics unchanged, 12-call
  replay flat at 111 GB free), worker refuses ops below 16 GB free, supervisor kills
  the run below 12 GB. Receipts in each smoke folder; neither run is a result.
- **Live smoke v3: 6/6, audit PASS**, memory flat (83–100 GB free). Findings:
  empty action lists were rejected locally while upstream retries once then
  inserts `done(success=False)` → aligned to upstream (audit check extracted to
  `check_native_selection`, unit-tested); random tab id is the only A/B prompt
  difference (documented limitation); C admitted 0/15 memory candidates (frozen
  rules kept). 50 Task 2 tests; receipt `task2-regression-qwen25-v5.json`.

## 2026-09-13 — Table 2 lab pause and home-session archive

- Prepared `docs/TABLE2_HOME_SESSION_HANDOFF.md` and branch
  `table2/lab-handoff-20260913` for the user's requested GitHub handoff.
- Included current Table 2 implementation, experiments, tests and reports plus
  byte-identical copies of four compact diagnostic summaries with SHA-256/source
  bindings. Full model/data/browser archives remain on the lab machine.
- Recorded the partially completed train-only replay/export investigation:
  sampled replay actions retain text/option/scroll/key arguments absent from
  training exports. All-row coverage and exporter provenance remain unverified.
- Recorded that epoch-0 policy testing is only a proposed development experiment;
  no checkpoint switch, new inference, memory enrichment or retraining occurred.
- Training notebook execution outputs and local editor settings are preserved
  outside the Table 2 commit. No new browser/model processes were found during
  handoff inspection. Historical results and readiness limitations remain intact.

> **READ THIS FIRST** before planning or writing any code. Update it after every task.
> Companion to `docs/` (the specs) — this file is the live build log.

> **Current-authority correction (2026-08-31):** the historical phase/model
> notes below predate the reviewed-Gold v2.8 three-backbone DGX comparison and
> the additive Table 2 runtime. They must not be used to preselect Qwen2-VL-2B
> or to define browser-time recovery/memory behavior. Validation-only model
> selection remains open; use
> `docs/TABLE2_END_TO_END_RUNTIME_AND_POST_TRAINING_PLAN.md` for the current
> E0-E3/Table 2 protocol and `docs/DGX_THREE_MODEL_COMPARISON.md` for the current
> training comparison.

Project: Failure-Aware Resilient Autonomous Web Agent (MSc thesis).
Repo: https://github.com/Kiyas-Mahmud/webagent (branch `Code`).
Historical source corpus: Kaggle `thesisdata` →
`/kaggle/input/datasets/kiyasmahmud/thesisdata/FinalData` (70,965 labeled
steps; train 38,875 / val 16,070 / test 16,020). Current experiment row/split
authority comes only from each reviewed Gold v2.8 run manifest.

## 2026-09-12 (later) — E1 diagnosed: grounding transfer failure, not action class

- **Correction:** an earlier claim in this session that NAVIGATE has no training
  data was **wrong**. It quoted the historical 70,965-row synthetic corpus. The
  registered Gold v2.8 run has NAVIGATE as the *largest* action class — train
  4,770 / validation 1,499, with near-uniform class weights 0.88-1.10. NAVIGATE
  was therefore **not** removed; removing it would have been a method chosen by
  its own outcome.
- Ruled out a runtime defect. Training used QLoRA `load_in_4bit: true`/fp16 and
  the runtime loads the identical 4-bit path, so quantization is matched. The
  action head's bias does not favour NAVIGATE (SELECT 0.116 is largest, NAVIGATE
  0.045), and on a zero embedding the head is near-uniform (0.143-0.182).
- The action head is working and confidently half-right. On MiniWoB it pushes
  TYPE/SELECT/PRESS_KEY from ~17% down to ~2% and splits the rest across
  CLICK 0.310 / SCROLL 0.297 / NAVIGATE 0.328; on `enter-text` TYPE rises
  0.021 to 0.078. In-domain it scores action accuracy 0.422 against a 0.191
  majority baseline (macro-F1 0.327, MCC 0.341). It simply cannot separate the
  three pointer-type classes, and NAVIGATE wins by ~1.5 points.
- Declared and froze `executable_action_selection` (profile
  `miniwob-development-v7`): the trained policy selects among the action classes
  registered executable for the exact current observation, using the same
  oracle-blind evidence the generated interfaces already receive as per-control
  `supported_actions`. The learned distribution is unmodified and still fully
  logged; only the argmax domain narrows. Rationale was a fairness gap — the
  policy was the only system allowed to choose an action the environment cannot
  perform — decided a priori, not from any outcome.
- **The intervention failed on its own terms and is left disabled.** E1 did
  propose CLICK instead of NAVIGATE on all four tasks, and still scored 0/4,
  rejected at the identical stage. The real bottleneck is grounding: the
  predicted box has **zero IoU with every control on every task**, and its centre
  lands on no control. The model predicts y 0.073-0.196 while controls start at
  y 0.243-0.336 — it is pointing at MiniWoB's yellow instruction banner, not the
  page.
- It also degraded E2/E3, via a mechanism worth recording: the failed action's
  type is part of the recovery planner's causal context, so changing it from
  NAVIGATE to CLICK changed that context and the frozen base generator answered
  with PRESS_KEY instead of CLICK. `click-button` E2 went from one recovery CLICK
  scoring reward 1.0 to two PRESS_KEY actions scoring 0.0. Development-v7:
  E0 1/4, E1 0/4, **E2 1/4, E3 1/4** versus v6's 2/4 and 2/4.
- Decision: `executable_action_selection` stays off; `miniwob-development-v6`
  remains the recommended profile. v7 is retained as recorded evidence of a
  declared hypothesis that was tested and rejected. The code default is off, so
  v6 behaviour is unchanged.
- **Thesis consequence, must be stated explicitly:** E1's failure is a P3
  grounding-transfer failure, not an action-class failure. E2-E1 therefore does
  not measure "recovery versus a working trained policy"; it measures recovery
  through an observed-control interface versus a policy whose visual grounding
  does not transfer to this benchmark. Options and their costs are in
  `docs/TABLE2_E1_DIAGNOSIS.md`.
- Verification: 216 focused regression tests pass, including 3 new cases pinning
  the executable-action evidence, the preserved probabilities and the off-by-
  default behaviour. Full Table 2 suite 1,506 passed / 65 failed, with all 65
  still the known process-broker environment condition. No completed package was
  rerun, overwritten or modified.

## 2026-09-12 — Overlapping-target execution defect: diagnosis, fix, development-v6

- Traced the two failures named in `docs/TABLE2_AGENT_SOLVER_HANDOFF.md` to
  different causes. **Overlapping controls: an implementation defect.**
  `resolve_named_target()` matched the model's `o2:c1` to exactly one control and
  then dropped that identity, after which `validate_control_action()` re-derived
  the target by counting box intersections and rejected on two. Probing the exact
  recorded reset in a live browser showed the proxy is wrong in both directions:
  TWO's centre is in two boxes but the page hit-tests it to TWO (a false
  rejection of a correct action), while ONE's centre hit-tests to TWO (a real
  mis-hit that the match count does not express). **Skipped preparation: a model
  choice, not a defect.** The archived receipt binds prompt v3 and the
  screenshot; its suffix carries the goal, the empty TYPE-capable field with
  `supported_actions: ["CLICK","TYPE"]` and the preparation instruction, and the
  raw response is CLICK on Submit. No TYPE was generated, lost or rewritten, so
  the prompt was not touched.
- Fix: when the model names a target, identity comes from the resolved control
  and the executed point is the browser's own hit point for that control. The
  control projection records a per-control `hit_point`; the deterministic
  provider uses it and records `target_control_id`; the validator and the browser
  worker both resolve by that identity and require the browser-verified point.
  Coordinate-grounded predictions and observations without hit evidence keep the
  original geometric rule unchanged, `TARGET_POINT_MATCH_COUNT` included. The
  same defect appeared a second time in `validate_recovery_target_evidence()`,
  whose point override discarded the registration the action's own rectangle
  already had; fixing only the first gate simply moved the rejection there.
- The change never selects, replaces or re-interprets a control, never repairs a
  model-supplied coordinate, and never alters an action type, issued value,
  prompt, planner context or decoding setting. Across ten families at three
  resets, 96 of 96 controls receive a hit point and **88 of them are the
  unchanged box centre**.
- Caught and removed a confound before reporting: the first live run
  (`miniwob-development-v4`) let the interface version reach the E0 prompt as its
  advertised schema label. That single character changed E0's `click-button`
  generation and flipped the episode to success, lifting E0 to 2/4. The label is
  now pinned; the E0 control suffix reproduces the archived development-v3 bytes
  exactly. v4 is retained as a negative control, not as a result.
- **development-v6: 16 matched episodes, audit PASS, `live_path_verified: true`.
  Completions unchanged from development-v3 — E0 1/4, E1 0/4, E2 2/4, E3 2/4.**
  The only difference is `click-button-sequence`, where E2 and E3 each now
  execute one recovery action and the four `parameter_resolution` rejections
  become zero. The episodes still fail: the model clicked TWO before ONE, and its
  second attempt re-emitted the stale `o2:c1` while the current controls were
  `o4:*`. Paired contrasts on four pairs demonstrate nothing and do not revise
  the completed 120-episode evaluation.
- Live multi-step continuation is still not demonstrated: 8 post-recovery
  assessments, all negative; 0 observable effects; 0 continuations. The cause is
  structural — the effect rule credits only exact text insertion, a changed
  selected option, or a changed checkbox/radio state, and `click-button-sequence`
  progresses purely by clicking a button. It can never earn continuation credit
  on these four families however correctly it executes. Extending that vocabulary
  is a method change and was not made.
- Verification: 213 focused regression tests pass, including 13 new
  overlapping-target cases; two real-browser fixtures pass with zero model calls;
  all 139 archived receipts across `miniwob-development-v3`,
  `miniwob-interface-v2-evaluation` and `miniwob-interface-v2-development-r2`
  replay identically, and all 97 archived planner control projections reproduce
  exactly. Full Table 2 suite: **1,503 passed, 65 failed**.
- All 65 failures are in the four process-broker modules and are **pre-existing
  and not from this change**. 63 are environmental: `.venv` sits inside the
  repository root, so setuptools' `_distutils_hack` is counted as a repository
  module outside the broker source closure; running the same modules from a root
  without `.venv` clears them. The remaining genuine one,
  `test_episode_runner_process_backed_parameter_rejection_is_observed_and_bound`,
  comes from the **uncommitted `decision.py` loop-guard change**: reverting only
  this session's edit to that file still fails, while the committed version
  passes. That change is deliberate and is also why every development E1 episode
  ends at `loop` after three steps instead of at the executor budget, but its
  regression test still encodes the old semantics. **Owner decision needed:
  update the test or revert the loop-guard change.** It was not touched here.
- No retraining, checkpoint substitution, decoding change, threshold tuning,
  embedding regeneration or memory-content authoring. No completed package was
  rerun, overwritten or modified — the five earlier evidence directories show
  zero modified files, and the notebook is untouched. Table 2 remains `N/R`;
  final-evaluation readiness remains **false**.
- Detail: `docs/TABLE2_OVERLAPPING_TARGET_DIAGNOSIS.md` and
  `docs/TABLE2_DEVELOPMENT_V6.md`.

## 2026-09-06 — Uncommitted Table 2 integration verification

- Repaired the interrupted split-deployment test edit and synchronized two
  stale fail-closed assertions with the registered
  `PILOT_DGX_REMEASUREMENT_AND_LIVE_TRANSCRIPT_REQUIRED` blocker. Added the
  missing import-time source digest to the deterministic process-broker fixture
  so parent/child source-identity checks bind the bytes actually imported.
- Confirmed that the apparent package-validator hang is not a deadlock. The
  full-pilot integrity test completes after repeatedly recomputing the frozen
  10,000-sample statistics under several deliberate tampering cases. Constant
  task-cluster rate/mean columns now return their mathematically exact
  degenerate percentile interval without redundant random draws; nonconstant
  bootstrap behavior and the registered sample count are unchanged.
- Current uncommitted verification: the complete Table 2 suite passes
  **1,541/1,541**. The repository-wide suite reports **1,662 passed, 4 failed,
  2 warnings**. `git diff` confirms all eight files involved in those four
  failures are unchanged: the historical v2.3/v2.5 notebook stage literals,
  saved execution output in the historical v2.7 resume notebook, and the
  legacy shape test that bypasses `WebAgentModel` initialization and therefore
  omits its bbox attributes. Python compilation, diff whitespace checks, and
  all seven Table 2 YAML parses pass.
- Nothing in this verification was committed or pushed. No DGX checkpoint,
  training code, Gold data, or locked-test data was modified. Table 2 remains
  `N/R`; no live WebArena pilot episode is claimed.
- After that local gate passed, the project owner directed completion of the
  next phase. The outcome-blind Option A replacement is now registered as the
  active ordered 50-task pilot set in
  `benchmarks/table2/pilot/task_manifest_page_state_v2.json`, with its
  permanent combined exclusion authority in
  `benchmarks/table2/pilot/final_exclusion_registry_v2.json`, plus the matching
  page-state source authority, recovery registry, and pending joint-duplicate
  registration. The original 0--49 manifest remains unchanged as the permanent
  historical development exclusion. No task outcome was run or inspected when
  making this registration.
- The permanent final-campaign exclusion guard now binds the union of the
  historical and active registries: 100 unique WebArena development tasks.
  Its embedded source hashes and ordering reproduce exactly from the two
  tracked source manifests. The Kaggle P4 preparation/staging entrypoints and
  WebArena export, preflight, and evaluation entrypoints all load successfully
  under the project runtime. Local deterministic E0--E3 success/failure-memory
  blocks and the 15-scenario x four-system recovery matrix pass as
  `ENGINEERING_SMOKE_ONLY`; these are not live WebArena pilot outcomes.
- A fresh current-worktree smoke rerun passed all three modes: the six-action
  E0--E3 success chain, the P1/P4 failure-memory block, and all 60 controlled
  episodes (15 registered scenarios x E0--E3). The current host audit found no
  BrowserGym/WebArena or Playwright Python deployment, no WA service bindings,
  no Kaggle runtime/data mount, and no completed frozen P4 store. Existing
  Kaggle staging bundles are tied to committed source snapshots and therefore
  cannot represent the present uncommitted worktree. Consequently no live
  WebArena episode or 200-episode result is claimed.
- The dedicated pinned browser environment was subsequently located and
  checked directly: BrowserGym core/WebArena 0.14.3, libwebarena 0.0.4,
  Playwright 1.44.0, Gymnasium 1.0.0, and Cryptography 46.0.5 import, and the
  pinned Chromium launches at 1280x720. This probe exposed and corrected an
  example-map ambiguity: task-source placeholder URLs and the seven live
  BrowserGym service origins now have separate example JSON files. No actual
  WebArena service deployment or P4 store is present.
- Using the separated task-placeholder map, the current source re-exported the
  pinned libwebarena 0.0.4 task member with both registered source hashes
  matching. The ordered active indices were exactly reproduced; the interface
  audit reports 50 compatible page-state tasks, zero answer/fuzzy tasks, zero
  incompatible tasks, and `handoff_eligible: true`. This remains structural
  pre-campaign work because all seven example service origins correctly fail
  the live-service probe and the live reset was not run.
- The public Kaggle API was used only for the registered 24.8 MiB
  `split_train.json`, not the 24.5 GB corpus. Its SHA-256 exactly matches
  `0522807d...ae3de` and it contains the registered 23,499 train rows. A local
  fail-closed candidate-screening rehearsal, combined with the already
  authenticated 608-row supplement, reports exactly 2,065 candidate rows whose
  state artifacts must remain available to the Kaggle job (1,888 original and
  177 supplement); validation, test, and locked-test reads are all zero. The
  review queue is correctly suppressed while those artifacts are absent. No
  images were downloaded and no eligibility or memory-store claim was made.
- The existing clean-commit Kaggle prepare-only transport for `432b5b9` was
  reverified: its Git bundle is complete, its recorded bundle/bootstrap hashes
  match, and the private CPU/no-internet kernel attaches exactly the two Gold
  datasets plus the source-transport dataset. It can support a prepare-only
  rehearsal, but it does not include the present uncommitted Table 2 changes
  and therefore cannot be represented as the final current-source transport.

## 2026-09-05 — Table 2 execution-boundary hardening and external-input stop

- Table 2 remains `N/R`. PC-01 epoch 6, seed 42 remains a provisional
  `PILOT_ONLY` engineering backbone; this work did not retrain PC-01, add model
  seeds, change checkpoint selection, touch the locked Web-Gold test, or modify
  the registered four-pillar training design.
- Revalidated the two public Kaggle source versions without copying the 22 GB
  image corpus. The authenticated train-only files remain
  `split_train.json` (23,499 rows; SHA-256
  `0522807d74256fa303a20d5b8f3bb1653de44aad187660a655580c708c7ae3de`)
  and `supplement_train.json` (608 rows; SHA-256
  `67ade5e971e8fa2f58ec8a269b1e476ae8cc2349a89eb3e3e0d5e161c47c1098`).
  Validation/test reads remain zero. Screening found 6,126 attempted recovery
  records and 2,065 label-only candidate screens, but none is represented as
  an eligible P4 memory without independent recovery/final-success provenance,
  joint duplicate evidence, checkpoint embeddings, and train-only calibration.
- Verified the isolated local x86 browser environment at BrowserGym/WebArena
  0.14.3, `libwebarena` 0.0.4, Playwright 1.44.0, and Chromium
  125.0.6422.26 with a 1280x720 launch. All seven WebArena services, live reset,
  credential capability, and evaluator parity remain absent; this is a local
  compatibility result only.
- Added a generic source-attested child-only WebArena process-broker backend.
  It accepts only the oracle-blind task projection, exposes reset/observe/
  execute/rejected-registration/terminal/close through twelve exact schemas,
  confines screenshot
  transport, maps a narrow observable internal-browser-error state, preserves
  action-bound infrastructure-invalid evidence, poisons ambiguous sessions,
  and rejects unregistered repository imports. Its source is now included in
  all three synchronized broker architecture closures.
- The generic bridge is not a complete live production adapter. Ordinary
  PC-01 production execution now mandates the distinct-process binding and
  cannot select the retained same-process engineering fixture. The child owns
  the sealed stream, writes reset/action/final evidence directly, and exposes
  finalization only through an orchestration capability; the runtime adapter
  retains no sink, key, target, writer, evidence socket, or sealed path. Live
  execution still requires a concrete BrowserGym plus sealed-evaluator child
  factory, scrubbed credential capability, an immutable locally replayed
  measured-timeout bundle, host remeasurement, request/response hash chains,
  oracle-free value-origin evidence, and the complete live deployment package.
  None was invented locally.
- Added timeout-calibration schema v2 and a distinct
  `MEASURED_CALIBRATION_REPLAY_ONLY` scope. A complete local bundle must bind
  the ordered 50 tasks, topology, host/config, preflight, dependency/service
  identities, budgets, safe probes, source closure, measurements, and
  non-persistence evidence. Ordinary and recovery probes separately cover all
  six P3 actions; failed-runtime cleanup is measured. Timeouts are rederived as
  `ceil_100ms(2 * max + 1000ms)` subject to frozen floors/budgets. Broker
  startup/readiness now uses a dedicated framed socket, and connect/send/
  partial-receive/shutdown/wait paths use absolute monotonic deadlines.
  Immutable inputs reject symlinks, hardlinks, writable/raced/ambiguous/
  non-finite/oversized files. `PILOT_ONLY` `EVALUATION` rejects in-memory,
  synthetic, or merely digest-shaped evidence and remains closed until the
  actual measured artifact and typed evidence bundle are locally replayed and
  hash-bound to the frozen campaign, source, hosts, tasks, services, and
  request/response transcript.
- Added verification-only Ed25519 deployment authority schemas for DGX
  startup, model-load completion, before-block, and after-block/value-
  provenance receipts. Challenges are single-use within one locked ledger;
  issue and consume cryptographically replay every preserved signature under
  the active registry. The CLI has no signing/key-generation path. The
  packaged registry intentionally has zero authorities, and the local ledger
  explicitly is not a global replay anchor or dispatch authority. Independent
  Ed25519 deployment signatures and global replay protection are now scoped
  `FINAL_CAMPAIGN_ONLY`; their absence does not block a complete source-
  attested and hash-bound `PILOT_ONLY` package. The pilot still cannot launch
  until all of its measured deployment evidence above exists.
- Campaign kind/evidence label is now one strict joint profile across handoff,
  freeze, validation, execution, summary, and paper-claim paths: only
  `engineering_pilot` + `PILOT_ONLY` or `locked_final` + `FINAL_LOCKED` is
  accepted, and locked-final smoke is forbidden. The standard-library
  bootstrap mirrors these rules without importing project code before source
  attestation.
- Live evidence files now reject hardlinks as well as symlinks and mutation.
  PC-01 checkpoint compatibility input must also remain tree-disjoint from the
  repository. No fixture, copied ledger, self-authored signature, or shaped
  hash can promote external evidence. Campaign-relative model/evidence payloads
  are opened with no-follow descriptor traversal and completely reauthenticated
  across every role and seed before handoff; the source launcher likewise
  verifies single-link regular files before importing repository code. These
  are non-hostile-operator integrity checks, not a same-UID hostile-tamper
  boundary.
- Executor-local safety and unresolved-parameter rejections now register one
  exact causal `ConcreteAction`/`REJECTED` result in the child without browser
  dispatch, consume exactly one executor step, and are append-logged before a
  registration fault propagates. Rejection messages have a 4,096-character
  bound with an exact SHA-256 commitment for omitted oversized details.
- Child-owned sealed records now have an exact closed schema and strict JSON
  failure semantics, finalization binds episode/task/system/repeat/model-seed,
  and descriptor-anchored verification rejects path, inode, hardlink, lock,
  malformed-JSON, and post-factory lifecycle substitutions. Pilot aggregates
  remain `DRAFT_PILOT_ONLY` until a complete schedule and valid blinded audit
  permit `PILOT_ONLY`; locked-final data cannot use that pilot promotion path.
- The historical WebArena 0--49 registry remains blocked: 47 tasks require the
  unsupported ANSWER/STOP interface. The non-mutating page-state replacement
  set in `docs/TABLE2_PILOT_TASK_INTERFACE_DECISION.md` remains
  `AWAITING_USER_APPROVAL`; no task manifest was silently changed and no model
  outcome was observed.
- Final stable verification: 207 focused process/runner/rejection tests passed;
  the complete Table 2 suite passed **1,509/1,509**; and the repository-wide
  suite reached **1,630 passed** with the same four known pre-existing failures
  outside this Table 2 change (historical v2.3/v2.5 notebook stage literals,
  saved output in the historical v2.7 resume notebook, and a legacy model test
  that bypasses initialization and lacks the bbox flags). No live matched
  readiness block, 60 controlled live episodes, 200 ordinary WebArena
  episodes, blinded audit, or paper Table 2 result has been produced.
- Remaining external inputs are the explicit task-interface decision, Kaggle
  authentication/execution and independent P4 provenance, DGX CUDA/model-
  forward and host-remeasurement evidence, the seven-service WebArena
  deployment and exact live child factory contract, evaluator review, the
  immutable locally replayed timeout bundle, request/response hash chain,
  oracle-free value-origin evidence, and the PC-02/PC-03 validation packages.
  An independent lab public key and global replay anchor are later final-
  campaign inputs, not pilot blockers.
  The exact operator checklist is `docs/TABLE2_OPERATOR_INPUTS_REQUIRED.md`.

## 2026-09-04 — Research-locked Table 2 PC-01 pilot preparation

- The active Table 2 profile is now `table2-pc01-pilot-v1`: PC-01 epoch 6,
  seed 42 is provisional engineering evidence only; no PC-01 retraining and no
  seeds 43--44 are registered. The paper Table 2 remains `N/R`.
- The final-profile file is a non-runnable `FINAL_TEMPLATE_ONLY` contract with
  status `AWAITING_MODEL_PROMOTION`. It still requires the three seed-42
  validation packages, but cannot authorize final tasks until PC-02/PC-03,
  validation-only promotion, and task eligibility are complete.
- Final-selection compatibility evidence now uses a source-registered,
  candidate-specific SHA-256 map. The production map contains only the real
  PC-01 report; PC-02 and PC-03 remain deliberately absent until their distinct
  immutable reports exist and are reviewed in a clean commit. Selection-input
  hashes alone cannot authorize final promotion.
- Scope remains separated: Table 1 is the locked Web-Gold component evaluation,
  Table 2 is the paired E0--E3 browser campaign, and Table 3 is related-paper
  comparison/discussion. Gold train data may supply verified P4 memories but
  not the Table 2 browser tasks; related-paper scores are never Table 2 data.
- Authenticated the materialized PC-01 epoch-6 checkpoint at SHA-256
  `9eaab6d24719b7bce8d0dd2ccf9169c3ddf83e0a800714a84531679c0c94895a`.
  Exported its checkpoint-saved canonical resolved config outside the repository
  at SHA-256
  `d014050287ae2142e1c2111cff8b00de214dc3f416fedb49504edde8bd61007f`;
  it was not reconstructed from inherited YAML.
- Quarantined the earlier schema-v2 export as
  `/home/kiyas-mahmud/Thesis/table2-inputs/pc01-epoch6-seed42-full-v2.INVALID-action-value-parity`.
  Its fixture had incorrectly exposed executable action parameters as
  `action_value` processor text even though all 24,107 authenticated PC-01
  training rows omitted that key. The directory now carries an explicit
  invalidation marker and is forbidden as handoff evidence; the checkpoint and
  base-model bytes were not implicated.
- Produced the corrected full PC-01 schema-v3 export outside Git at
  `/home/kiyas-mahmud/Thesis/table2-inputs/pc01-epoch6-seed42-full-v3`
  without changing training or model weights. Its export-manifest SHA-256 is
  `63c01942cc653732c9e9e18639cb49bded09a82235fd4ea37fef3fad14c9fa2d`.
  Full export authenticates and embeds the canonical checked-in
  training environment, validates five preprocessing sources against commit
  `2fadf0f508cec42ce6f89b8961db7cfd2adef1df`, requires Transformers 4.57.6
  with the concrete Qwen2VL fast processor, and records all facts in the
  processor identity. It emits an authenticated manifest for all 14 pinned base
  snapshot files (including both weight shards, without copying them) with
  directory payload SHA-256
  `e002f8290faa3e9f44bf3099eac85a2445e17de738c5bb0cc10d342da837c46c`.
  The fifth source, `recovery_transitions.py`, binds how the historical
  recovery action was selected. The canonical train-only action-value evidence
  SHA-256 is
  `c32691ef921bb5716ea9bba99ef64db53bc697d5f98ab9c06d99049f5a3b821c`.
  A deterministic processor-only receipt independently replays the historical
  training factory and production runtime preprocessing for pre/post/recovery
  and every one of the six action classes. The real pinned snapshot passed the
  export and a separate standalone replay with byte-identical receipt SHA-256
  `210fd36449b643c60df7a9517478001981654b6b15872f40ae6b257a4f73f4ec`.
  This proves processor parity, not CUDA/model/browser runtime readiness.
- Materialized the exact Hugging Face base snapshot outside Git at revision
  `895c3a49bc3fa70a340399125c650a463535e71c`: 14 regular files,
  4,429,622,901 bytes, no symlinks, with both weight shards and aggregate
  directory-payload SHA-256
  `e002f8290faa3e9f44bf3099eac85a2445e17de738c5bb0cc10d342da837c46c`.
- Added the source-attested PC-01 model bridge: E0 loads the pinned unadapted
  base only; E1--E3 load the same frozen epoch-6 checkpoint; the bridge exposes
  causal pre-action prediction, post-action diagnosis, recovery assessment,
  strict six-class E0 parsing, shared parameter fallback, and the exact
  768-dimensional post-action P4 representation. Live operational callbacks
  remain mandatory and fail closed when absent.
- Added an immutable Gold-train P4 preparation/review pipeline. It runs on
  Kaggle where the 22 GB Gold corpus already lives; the local/DGX campaign
  plane receives only the compact seven-file frozen store and registered
  manifests/evidence. Gold labels may screen candidates but cannot manufacture
  independent verification; the strict memory builder alone admits records
  after causal provenance, successful-recovery/final-success, split,
  duplicate, and joint-WebArena audit evidence is complete. Validation/test
  reads, Gold-image transfer, and WebArena threshold tuning remain forbidden.
- Downloaded P4 preparation receipts now undergo exact semantic replay, not
  only self-hash verification. The validator closes canonical invocation paths
  and UTC ordering, CPU/no-model semantics, registered dataset identities and
  mount layouts, clean source/transport identity, and the dataset/input hashes,
  sizes, and record counts against the inner read ledger and source authority.
  These remain wrapper attestations, not independent Kaggle-platform proof.
- Added a read-only P4 provenance attachment validator. It requires every
  preparation-queue candidate to be represented and binds admitted independent
  verification to the exact dataset/version/record and pre-action/action/
  post-action causal hashes. It explicitly does not author success evidence,
  establish reviewer independence, authenticate the dataset artifact, or run
  the still-missing joint Gold/WebArena duplicate audit. The two public Kaggle
  datasets and retry-supplement path were located, but no authenticated Kaggle
  job or real memory build was launched from this host.
- Added pinned public WebArena task export, task/action-interface audit,
  seven-service host preflight, split local-browser/DGX preflight, and a typed
  full start-state contract retaining sites, start URL, login requirement,
  storage-state reference, geolocation, and reset requirement. The five task
  URL substitutions and seven deployed `WA_*` origins are separate authorities
  whose shared sites must agree. The complete start state is hash-bound while
  credentials and evaluator truth remain outside the runtime policy path.
- The exact pinned 0--49 audit found **47 assistant-answer/`string_match`
  tasks incompatible** with PC-01's fixed six browser actions, and only **3
  compatible URL tasks** (indices 44--46). **13 of the 47** require the
  model-based fuzzy judge. Handoff now fails closed on that evidence. It is
  forbidden to silently drop tasks, remap evaluators, or invent STOP/ANSWER.
  Before the pilot can continue, the user must approve and preregister either
  a 50-task page-state-compatible public development registry or a justified
  answer/termination interface as a material P3/protocol change.
- An outcome-blind replacement candidate has been source-screened but not
  frozen: 50 page-state-scored public tasks selected to avoid persistent
  mutations, with zero `string_match`/reference-answer evaluators. The earlier
  five mutating Reddit
  candidates were withdrawn because the pinned task records provide no
  task-level reset; their five slots were redistributed before outcomes to Map
  (+2), Shopping (+1), and Shopping Admin (+2). Approving this revised option
  would permanently exclude both the historical 0--49 set and the replacement
  50 from final evaluation. Its exact indices and approval consequences are
  preserved in `docs/TABLE2_PILOT_TASK_INTERFACE_DECISION.md`. Live deployment
  safety classification and identical reset-fingerprint evidence are still
  required before registration; that document is proposal evidence only and
  is not a campaign input.
- Added a strict live-deployment evidence contract for seven operational
  capabilities, the validation-disabled BrowserGym execution boundary, and a
  typed same-process sealed-page broker fixture. Runtime scoring must identify
  `libwebarena==0.0.4` as a reviewed compatibility port rather than as the
  byte-identical official evaluator. It requires separate official-upstream
  and runtime hashes, compatibility delta/review/configuration evidence, and a
  successful availability/schema receipt for the pinned judge before any
  judge-dependent task can run. The exact external evidence package is now
  staged and hash-bound through handoff, campaign freeze, artifact manifests,
  campaign validation, production-runner construction, and every ordinary
  browser launch. These are validators for real deployment evidence; they do
  not claim that the external services or evidence are ready.
- Installed the pinned browser stack only in an isolated local x86 diagnostic
  environment. BrowserGym core/WebArena 0.14.3, `libwebarena==0.0.4`,
  Playwright 1.44.0, and Chromium 125.0.6422.26 passed package and 1280x720
  browser checks. The seven required WebArena services were absent, so the
  measured preflight failed, live reset was not run, and the host is not
  campaign-eligible.
- Added the dependency-lazy, source-attested BrowserGym/WebArena production
  wrapper. It applies all six frozen start-state fields, exposes only causal
  visible controls and SELECT options, maps only the six registered P3 browser
  actions, runs `pre_step -> execute_python_code -> post_step(validate=False)`,
  publishes pages through the typed same-process broker fixture, and records
  cleanup receipts on success and abort paths. This is message-flow behavior,
  not an isolation claim. No external BrowserGym/WebArena run has been
  performed on this host.
- Added an exact evaluation-handoff consumption boundary. Campaign and handoff
  roots must be disjoint; every staged argument is authenticated before,
  during, and after copy; the selected evidence manifest must occupy its
  canonical destination; source-to-campaign bindings are frozen in
  `frozen/handoff_consumption.json`; and authority is replayed again after
  provenance/ledger construction. Extra bytes, empty directories, symlinks,
  hard links, source mutation, selection substitution, or unconsumed freeze
  arguments fail closed.
- Added the separate, non-scored live matched E0--E3 readiness gate. Before the
  target pilot can dispatch any block, an isolated campaign must execute its
  first normal WebArena block and seal a portable target-local package with
  exactly `probe_evidence/`, the readiness receipt, and its SHA sidecar. The
  recursive block schema retains any authorized prior infrastructure rerun,
  requires unlaunched system directories to stay exactly empty, and rejects
  hidden files/directories/symlinks. This gate has not run; no live receipt or
  browser result is claimed.
- Added exact PC-01 provider bootstrap and post-installation evidence. The
  factory receives only a typed, deep-frozen oracle-free context after clean
  source, campaign, locked-mount, deployment, and source-plane checks. The
  credential capability is tree-disjoint from campaign/source and rejects
  symlink components. A typed receipt binds the actual and expected provider
  hashes and is appended to the hash-chained access ledger before runner
  construction; direct unreceipted registration, late/missing/tampered ledger
  evidence, and runtime/evaluator/broker source sharing fail closed. This is a
  reviewed-code dataflow attestation and explicitly not a kernel sandbox.
- A subsequent causal-boundary audit found that the original tracked live-page
  broker is same-process: runtime and sealed-evaluator accessors are importable
  in one interpreter. That typed path remains explicitly engineering evidence,
  not an isolation claim, and is never production eligible. Its original
  `BLOCKED_EXTERNAL_PROCESS_ISOLATION_REQUIRED` authority has now been
  superseded for new handoffs by the source-architecture record below; old
  records remain blocked rather than being silently promoted.
- Added a distinct-process broker architecture for the future live deployment.
  The sealed worker owns raw browser/evaluator state; runtime receives only five
  authenticated operations (`reset`, `observe`, `execute`, `terminal`, and
  `close`) over an AF_UNIX channel. HMAC,
  monotonic sequence/nonces, peer PID/UID checks, separate control credentials,
  source-bound launch receipts, and authenticated cleanup receipts are covered
  by adversarial local tests. These receipts are explicitly local architecture
  evidence, not campaign-host authority. All nine registered request/result
  schema paths, sensitive-key rejection, reset request/receipt,
  `ConcreteAction`, BrowserGym causal `Observation`, action-bound
  `AdapterExecution`, verifier-receipt binding, opaque terminal signal, and
  root-confined content-addressed screenshot channel are source-tested and
  receipt-bound. The isolated worker fixes one episode/task identity, binds
  post states to the pending normal/recovery action, prevents execution or
  clean close until each causal verifier receipt is present, and rejects
  repository-local imports outside its authenticated source closure.
  Runtime-visible scalar value provenance is
  not externally attested. Local receipts are unpromotable; new handoffs record
  `BLOCKED_VALUE_PROVENANCE_AND_EXTERNAL_RECEIPT_REQUIRED`. Split
  dispatch also records
  `BLOCKED_DGX_REMEASUREMENT_RECEIPT_AND_EXTERNAL_TRUST_ANCHOR_REQUIRED`. No live
  campaign is claimed.
- Replaced opaque dependency-lock acceptance with a versioned semantic lock.
  Handoff, campaign freeze, package validation, pre-import bootstrap, and
  per-block guards now compare its Python/platform, pinned packages, Chromium,
  Playwright, BrowserGym/WebArena, controller, adapter, and benchmark identity
  against the frozen measured preflight/environment. The real host lock remains
  external and has not been generated by repository fixtures.
- External evaluator review/parity receipts now also require a joint trust
  digest pinned in reviewed source. Their internal self-hashes cannot establish
  independent authorship. This commit's allowlist is intentionally empty, so
  even a fully re-hashed caller-authored `PASS` remains unpromotable.
- Action-parameter and controller evidence now records every deterministic and
  frozen-base fallback attempt, stage and total latency, the exact native
  command digest, safety binding, execution timestamps/status, and interrupted
  requests. Invalid E0 parser output still consumes exactly one rejected
  executor request without fabricating an action or reaching the browser.
- Headline recovery metrics are now explicitly restricted to verified failure
  incidents in the 200 ordinary WebArena episodes. The 60 controlled recovery
  episodes remain separately reported mechanism diagnostics and are not pooled
  into headline WebArena rates.
- Added source-attested P1 diagnosis/recovery, P2 causal-modality, P3 action/
  grounding/parameter, and P4 retrieval/intervention companion diagnostics with
  PC-01 adapters. All require authoritative source-replayed input provenance
  (and P4 checkpoint-backed embedding evidence), remain unpromotable/`N/R`, and
  report no DGX score.
- Retrieval diagnostics and headline continuous metrics now carry registered
  task-cluster bootstrap confidence intervals with numerator, denominator,
  estimate, inference unit, cluster count, method, and explicit undefined
  reasons. E0/E1 recovery remains `N/A` by design.
- Added the outcome-label-hidden, system-condition-visible 20-case audit package/
  codebook validator and the versioned paper-claim registry. Reviewer labels
  remain independent of sealed truth; agreement/discrepancy is recomputed.
  Pilot claims remain `N/R`, and `READY_FOR_TABLE2` cannot imply
  `READY_FOR_PAPER_CLAIMS`.
- Current integrated verification is **1,276/1,276 Table 2 tests passing**.
  This includes the revised broker/bootstrap, strict downloaded Kaggle-output
  closure, handoff input closure, and non-authorizing live-evidence replay. The three
  deterministic artifact-producing smokes also pass: six-action E0--E3 success
  chain, P1/P4 failure-memory intervention, and all 15 recovery scenarios x
  E0--E3 (60 diagnostic episodes). The authenticated WebArena export/audit was
  replayed from the pinned wheel and again reported 50 tasks, 47 incompatible,
  3 compatible, and 13 fuzzy-judge tasks. Python compilation and all current
  user-facing Table 2 CLI help paths pass in the registered project runtime.
  The registered Kaggle bootstrap
  rejects all arguments by contract, and the shared companion bootstrap is
  import-only.
- The full repository run reports **1,397 passing, 4 failing, 2 warnings**. The
  four failures are the same pre-existing, out-of-scope checks: historical
  v2.3/v2.5 notebook stage literals, saved output in the historical v2.7 resume
  notebook, and a legacy model unit test that bypasses initialization and lacks
  the existing bbox flags. No training notebook or training configuration was
  changed to conceal them. These verification counts and fixture episodes are
  engineering evidence, not live-pilot results.
- Remaining launch prerequisites include deployment-coupled repository work:
  register the real WebArena broker backend's complete transitive source
  closure, freeze its IPC timeout from measured live reset/settle behavior,
  register a narrow browser-error observation mapping with a cross-layer test,
  and add an externally reviewable runtime-value provenance authority. The
  remaining external evidence includes checkpoint-backed CUDA/model-forward
  parity and live callbacks; authenticated Kaggle train/supplement
  reads, independent recovery/final-success provenance, the frozen P4 store and
  joint duplicate audit; a user-approved compatible 50-task snapshot; passing
  live WebArena services/reset/evaluator/mapper/credentials; externally attested
  runtime-value provenance and an externally trusted
  campaign-host process-isolation receipt for every topology; and, for split
  deployment, externally trusted DGX startup/model-load/per-block receipts. A
  matched first-normal E0--E3 readiness probe and target-local receipt must then
  pass before pilot dispatch. The two-reviewer/adjudicated audit follows
  execution. No live 200+60 result is claimed; Table 2 remains `N/R`.

## 2026-08-04 — three-PC DGX backbone comparison implementation

- Read and reconciled the project specification, architecture, training plan,
  implementation plan, existing Gold v2.8 data/training modules, selection
  gates, resume implementation, and both DGX notebooks before extending the
  VLM path.
- Added registered 10-epoch 4-bit QLoRA candidates for
  `Qwen/Qwen2.5-VL-7B-Instruct` and
  `OpenGVLab/InternVL3_5-8B-HF`, while retaining Qwen2-VL-2B as the reference.
- Generalized the VLM processor, collation, encoder inputs, hidden-size checks,
  and spatial-coordinate construction through explicit Qwen/InternVL runtime
  contracts. The four thesis heads, causal routing, loss masks, and selection
  rule remain shared.
- Disabled InternVL dynamic image tiling by contract. One source screenshot now
  maps to one fixed 448x448 patch and one normalized bbox coordinate plane; the
  loader fails if `crop_to_patches=false` is removed.
- Added `notebooks/dgx_three_model_comparison.ipynb`, one isolated launch cell
  per PC, automatic compatibility and new-backbone mini gates, exact-batch full
  resume, source-separated validation, and a fail-closed validation-only
  comparison exporter.
- Added `docs/DGX_THREE_MODEL_COMPARISON.md` with the run, recovery, artifact
  transfer, ranking, fixed-seed promotion, and locked-test protocol.
- Local verification covers configuration contracts, static notebook parsing,
  Python parsing, formatting checks, and CPU-available unit tests. Actual 7B/8B
  model loading, CUDA backward, mini acceptance, runtime, and full metrics must
  still be established on the 128 GB lab machines; no result is claimed yet.

## Workflow (how work flows)
- Author code in IDE (`e:/University/thesis/code`) → push to GitHub `Code`.
- Kaggle notebook `git clone`s the package + `sys.path` import (NOT `pip install -e .`
  — PEP 660 editable finder shadows sub-packages).
- Train/verify on **Kaggle T4** (free). Pull results back to IDE.
- Hybrid layout (plan C): stable core in `src/web_agent/`, the training loop + analysis
  live in the notebook so progress is visible.
- Commits: plain messages, **no Claude/AI mention**.

## Historical training decisions (superseded where the current-authority note says so)
- **Historical PC-01 choice = Qwen2-VL-2B-Instruct** (4-bit QLoRA); this is now
  the provisional pilot candidate, not the final promoted Table 2 backbone. The
  spec's "Qwen2.5-VL-0.5B" does
  NOT exist (text-only Qwen2.5-0.5B, can't see images); 2B is the real smallest VLM
  (hidden D=1536). QLoRA for all VLM models for consistency.
- **VLM adapter path** (no cross-attention): VLM(image+text) → mean-pool → Adapter
  Linear(1536→768)+LN+Dropout → 5 heads. Backbone-agnostic (heads + loss never change).
- **Compute**: free Kaggle T4. Full 38,875-row QLoRA is too slow on T4 (~24h/epoch),
  so train on an 8k subsample now; full-data/headline number later on paid A100 (~$20).
  Whole-suite cost estimate: ~$60-160 smart-split (free small models, paid VLMs).
- T4 has **no bf16** → fp16 everywhere.

## Status by phase

| Phase | Status | Notes |
|-------|--------|-------|
| 0 Setup | ✅ done | package scaffold, YAML config (deep-merge), labels.py, seed, checkpoint, logging |
| 1 Dataset verification | ✅ done + PASSED on Kaggle | all checks pass; 71.9% FAILURE, bbox 67,160, 0 leakage |
| 2 DataLoader | ✅ done + verified | WebAgentDataset, 5 mode filters, stratified subsample, VLM joint-processing branch + vlm_collate |
| 3 Model core (smoke+mini) | ✅ done + PASSED | adapter+heads learn; loss drops; checkpoint round-trips |
| 5 Full QLoRA training | 🟡 BUILT, running on Kaggle | 5 heads, 10-term loss, Trainer, eval, memory index — see below |
| 6 Memory index (Pillar 4) | ✅ built (cosine top-3) | retrieval used at eval |
| 7 Ablations | ⬜ not started | A1-A5 on chosen primary |
| 8 Other backbones | ⬜ not started | SigLIP/CLIP/Florence (free T4); InternVL2/Qwen2.5-VL-3B (paid) |
| 9 Baselines | ⬜ not started | B1 random, B2 MindAct, B3 CLIP+MLP, B4 LayoutLMv3 |
| 10 Evaluation/paper | ⬜ not started | 3-split tables, significance |

## Phase 5 — what's built (full QLoRA training)
- Config `configs/backbones/qwen2vl_2b.yaml`: 4-bit nf4, LoRA r8 q/v_proj, 10-term
  loss weights, 2 LR groups (lora 1e-4 / heads 1e-3), early-stop on val Failure-F1.
- `models/encoders/vlm.py`: peft LoRA via `prepare_model_for_kbit_training` +
  `get_peft_model`; grad checkpointing `use_reentrant=False`; mean-pool embedding.
- `models/adapter.py`: Linear(1536→768)+LayerNorm+Dropout(0.1).
- `models/heads.py`: 5 heads — Failure, Action, Memory, **RecoveryOutcome**; BCE heads
  emit LOGITS (BCE-with-logits, autocast-safe). `model.py` returns `fused` (contrastive).
- `data/dataset.py`: multi-step context (last 3 trajectory steps, grouped by
  original_task_id+pass); emits recovery_success + original_task_id; passes
  `mm_token_type_ids` (newer Qwen2-VL M-RoPE requirement).
- `data/dataloader.py`: `TaskPairBatchSampler` (co-batches a task's passes so
  contrastive pairs form); vlm_collate carries task_id + recovery_success + mm_token_type_ids.
- `models/loss.py`: 10-term loss — label smoothing 0.1, sklearn balanced weights,
  conf clip [0.05,0.95], differentiable soft-bin calibration surrogate, margin-0.5
  contrastive, recovery_outcome BCE.
- `train/trainer.py`: 2 param groups, cosine+warmup, fp16 GradScaler, grad accum,
  grad clip, **per-step loss+ETA logging**, early stop patience 3 on val Failure-F1,
  top-3 ckpts by F1, resume `last.ckpt` every 500 steps, metrics CSV.
- `eval/metrics.py`: Failure-F1 (primary), accuracies, true ECE, bbox MAE.
- `eval/evaluate.py`: per-split (test_task/website/domain) eval.
- `memory/index.py`: cosine top-3 retrieval.
- Notebook cells 1-9: install → verify → batch → visual → build → smoke → mini →
  checkpoint → full train (8k subsample, ~5-6h/epoch).

## First full run (8k subsample, Qwen2-VL-2B) — RAN CLEAN, but majority collapse
- Infra perfect: 4 epochs ~78min each, per-step ETA, early stop, top-3 ckpts, round-trip,
  full 3-split eval, CSV. ~5.21GB VRAM.
- **Failure-F1 0.837 = the FAILURE-majority baseline** (71.9% FAILURE → predict-all-FAILURE
  F1 = 0.836). F1 flat across epochs/splits → model collapsed to always-FAILURE. NOT real
  failure detection.
- failtype_acc ~0.28-0.39 (≈majority), recovery_acc ~0.30 (≈majority): also collapsed.
- action_acc ~1.00 (genuinely learned / strongly text-cued). ECE ~0.095 (ok). bbox_mae ~0.20 (weak).
- ROOT CAUSE: outcome loss was NOT class-weighted (only action+failtype were). 
- FIX APPLIED (commit pending): balanced weight on the OUTCOME loss too
  (`balanced_class_weights` now returns outcome weights; `CombinedLoss` takes
  `outcome_class_weights`). Added honest metrics: failure_macro_f1, outcome_bal_acc,
  outcome_mcc, success_recall — so collapse can't hide behind F1. Notebook cells 5/6 pass ow.
  - Re-run cell 9: watch `success_recall` and `outcome_mcc` > 0. If still ~0, bump LoRA
    rank 8→16 / more epochs / more rows.

## Second run (outcome class-weighted) — collapse FLIPPED, not fixed
- After outcome balancing: `success_recall=0.96, failure_f1=0.07, outcome_mcc≈0, bal_acc≈0.50`.
  Model now predicts SUCCESS (minority) for ~everything. **MCC stayed ≈0** the whole time →
  weighting only moved the decision bias and flipped WHICH class collapses. Diagnostic proof:
  the problem is the **representation/inputs the outcome head sees, not loss weighting**.

## Representation-level fixes (this round) — code-ready, validate on Kaggle smoke
Root analysis in `~/.claude/plans/you-are-proffesional-phd-gentle-dewdrop.md`.
- **Pooling (P0-A, primary):** `encoders/vlm.py` now config-selectable `backbone.pooling`
  = `last` (default) | `mean` | `attention`. Was uniform masked-MEAN over the full
  decoder sequence — dominated by hundreds of vision-patch tokens, blurring the causal
  summary where the outcome signal lives. `last` = last non-pad token; `attention` = tiny
  learned pool. (mean kept for the ablation.)
- **state_after (P0-B):** `data.use_state_after` (default false). When true, feed
  before+after screenshots (two images) — failure is often only visible post-action.
  `dataset._vlm_inputs` takes an image list; `image_grid_thw` now `[n_img,3]`; collate
  CATs it (single-image path byte-identical).
- **Contrastive (P1-A):** `loss.contrastive_mode` = `supervised` (default, SupCon on the
  outcome label — works in any batch with both classes) | `task_pair` (old, sparse). The
  old term was ~dead (needed same-task SUCCESS+FAILURE in one micro-batch).
- **Outcome weighting (P1-B):** outcome CE label_smoothing forced to 0; outcome weights
  now `capped` (ratio ≤1.5: SUCCESS 1.5 / FAILURE 1.0) via
  `class_weights.balanced_class_weights(outcome_scheme=...)`, not raw `balanced` (2.56× over-swing).
  `sqrt` scheme also available.
- **recovery_outcome (P2-B):** BCE now uses `pos_weight` (`binary_pos_weight`, ≈2.56);
  loss weight 0.02→0.05.
- **Capacity (P2-A):** LoRA targets q/v → q,k,v,o,gate,up,down; rank 8→16 (2B), alpha 32.
- **Config completeness:** `qwen25vl_3b.yaml` got the full 10-term loss + lr_lora/heads +
  train block (it inherited base's 7-term and would have KeyError'd if run).
- **Notebook:** cell 5 computes capped outcome weights + recovery pos_weight + a
  `DIAG_OUTCOME_ONLY` toggle (zeros the other 9 terms) for the D1/D2/D3 ceiling probe.

## BREAKTHROUGH — input was the wall; before+after fixed it
- Diagnostic (outcome-only, last-pool, before-only): **MCC frozen 0.0000** across 3 epochs →
  proved the before-only screenshot can't predict outcome. Not loss/pooling.
- Audited all 23 JSON fields: only legit missing inputs were **state_after image** +
  **visual_diff_score** (spec Pillar-2 input). All other non-input fields are prediction
  targets (outcome/failure_type/action/recovery/confidence/bbox/memory) or leaks
  (reflection_text, injection_type). Verified `FinalData.zip` has NO extra text (DOM/HTML) —
  dataset is screenshot-only.
- Fed before+after images (`use_state_after`) + `visual_change` text → **outcome MCC 0 → ~0.95
  on ALL 3 test splits** (task 0.954 / website 0.96 / domain 0.95). bal_acc 0.97, success_recall 0.93.
- **CAVEAT (must resolve before claiming):** this run still fed `visual_diff_score` as text, and
  it ~= the label (0.32 vs 0.07). `loss→0.000`, ece~0.30, converged epoch 0 = likely a SCALAR
  SHORTCUT, not screenshot understanding. Gated it behind `data.use_visual_diff_text` (default
  OFF) so the honest run learns from IMAGES only.
- (This run was DIAG_OUTCOME_ONLY=True, so action/failtype/recovery heads are ~0 by design.)

## NEXT
- **Honest ablation (decisive):** rerun outcome-only with `use_visual_diff_text=false`
  (before+after images, NO scalar). MCC stays ~0.95 → vision works, publishable. MCC →0 →
  it was the scalar shortcut; revise the claim.
- Then `use_visual_diff_text=true` as the "+diff feature" ablation row (paper table).
- Then DIAG_OUTCOME_ONLY=False → full 10-term multitask; confirm the other heads recover.
- Then: pooling/input ablations, baselines (majority/random), other backbones, eval tables.
- NOTE: notebook cells do NOT update via cell-1 git pull (pull updates the package+configs only).
  Config flags (use_state_after, use_visual_diff_text) DO take effect after re-running cell 3/5.

## Gotchas learned (don't re-hit)
- JSON is UTF-8 (Windows cp1252 fails). bbox keys are `width`/`height` (not w/h).
- `.gitignore data/` once swallowed `src/web_agent/data/` — anchor ignores with `/`.
- Kaggle stale-kernel: after a package fix, re-run cell 1 (purges sys.modules) AND every
  cell that built a reused object (loader, model, loss). Or Restart & Run All.
- `pip install -e .` editable finder shadows subpackages → use sys.path.
- `F.binary_cross_entropy` unsafe under fp16 autocast → use `_with_logits` (heads emit logits).
- Qwen2-VL (newer transformers) needs `mm_token_type_ids` passed through.

## GOLD DATASET — real, leak-safe (the pivot)
- Honest images-only run on synthetic confirmed: outcome MCC=0 from images; the 0.95 was the
  `visual_diff_score` scalar shortcut. Synthetic 70k = leaked + non-visual → demoted to
  synthetic-pretrain/debug only (kept frozen per supervisor).
- Team collected a GOLD dataset: `code/data/web_agent_gold_v8_approved_2032_real_browser/`
  — 2032 rows, real Playwright-observed (url-oracle), human-reviewed, leak fields stripped,
  balanced (FAILURE 1058 / SUCCESS 974), disjoint splits 1219/406/407. Gitignored (not in repo).
- Built a SEPARATE gold path (synthetic code byte-unchanged): `data/gold_dataset.py`,
  `data/gold_dataloader.py`, `configs/backbones/qwen2vl_2b_gold.yaml` (disables
  confidence/memory/recovery_outcome — no gold labels), `scripts/run_gold.py`.
  Honest input = state_before+state_after+task only. Reuses model/loss/Trainer/metrics.
- Gold label values map cleanly to existing enums (verified 0 unmapped on 1219 train rows).

## NEXT
- Upload the gold folder as a Kaggle Dataset; `python scripts/run_gold.py --stage smoke` then
  `--stage train --data-root <kaggle path>`. Headline = `outcome_mcc` on gold TEST split.
  Ignore memory_acc/recovery_outcome_acc/ece (heads disabled on gold).
- Optional: fine-tune from a synthetic-pretrained ckpt via `--checkpoint`.

## Latest commit
`683c0e3` — separate gold training path (4 new files; synthetic pipeline untouched).

## 2026-07-17 — full repository and Q1-readiness audit
- Scope inspected: all 71 tracked files, all Markdown/spec/config/source/test/result files,
  both notebooks and their saved outputs, the v8/v12/v14 local gold artifacts, and all
  11,864 images referenced by the v14 splits (all open successfully at 1280x720 PNG).
- **Publication stop:** v14 does not satisfy `docs/GOLD_40K_SPEC.md` yet. All 32 domains
  and all 15 task templates occur in train/val/test; task text predicts action type with
  100% accuracy; 67.9% of test rows have the exact same complete model input in train.
  The 11,864 referenced image paths reduce to only 2,113 distinct SHA-256 images; 81.9%
  of test before-images and 80.3% of test after-images already occur in train.
- Exact-input memorization baseline on v14 test (no neural model): outcome MCC 0.764,
  balanced accuracy 0.869, macro-F1 0.871. Existing pilot metrics therefore cannot be
  treated as generalization evidence. There are also 84 identical-input groups (855
  rows) with conflicting outcome/failure/action labels.
- **Temporal design issue:** the shared representation sees `state_after`, then predicts
  pre-action action/bbox and `agent_confidence_before`. Those heads receive future
  information. Split the system into a pre-action policy path (before+goal -> action,
  bbox, confidence) and post-action verifier/recovery path (before+after+executed action
  -> outcome, failure, recovery, memory), or enforce equivalent causal masking.
- **Implementation completeness:** only the Qwen VLM path is implemented. Dual encoders,
  cross-attention, generic smoke/mini/full CLI stages, and B1-B4 baselines are stubs.
  `pytest` currently fails because labels define 6 actions while the sole test expects 5;
  the notebook's MINI block is stored as Markdown and its checkpoint cell has a saved
  `NameError` output.
- **Metric/reproducibility issues:** recovery-outcome accuracy includes null sentinel
  labels in the shared metric function; ECE compares predicted pre-action confidence to
  model correctness despite a different training target; checkpoint files omit optimizer,
  scheduler and scaler state; precision/checkpoint settings are partly hard-coded; package
  dependencies remain unpinned.
- No implementation code was changed by this audit. Next safe order: freeze headline
  training -> build automated gold leak validator -> regenerate goal-only tasks and
  group/domain/image-disjoint splits -> resolve causal architecture -> repair tests and
  resumable training -> run cheap non-neural/text/image-retrieval baselines -> only then
  launch multi-seed model experiments.
- Commit audited: `191b554` on branch `Code`.

## 2026-07-17 — 39k candidate dataset handoff report received
- External handoff report: `C:\Users\kiyas\Downloads\DATASET_REPORT.md`; large dataset is
  stored outside Git and intended for Kaggle, which is appropriate for the image volume.
- Reported candidate: 39,215 rows, 29,978 trajectories, 509 domains, 23,499/7,861/7,855
  train/val/test rows, six balanced action classes, and 9,237 recovery attempts
  (3,153 success / 6,084 failure). Export claims task-disjoint and domain-disjoint splits.
- This is a different and much stronger candidate than local v14, but the claims have not
  yet been independently verified against the uploaded Kaggle files. Do not transfer the
  old v14 leakage verdict to it, and do not mark it publishable solely from the report.
- Remaining data gates explicitly reported: all rows still `review_status=pending`; 71
  probable blank/browser-error rows in 62 trajectories; 1,354 rows from 16 adult domains
  need a protocol decision; success share is 43.70% rather than the planned >=45%.
- Required verification after the Kaggle slug/path is available: checksums/version manifest,
  zero domain/task/trajectory overlap, zero exact/near image-hash overlap, exact full-input
  duplicate/conflict audit, quantitative task-text-only action baseline, schema/image scan,
  and approved-only review gates.
- Dataset improvement does not resolve the temporal model issue: `state_after` must not feed
  the pre-action action/bbox or `agent_confidence_before` heads. Resolve causal head inputs
  before training the 39k candidate for headline results.

## 2026-07-17 — Kaggle access path confirmed (no local dataset transfer)
- Kaggle handle supplied: `kiyasmahmud/web-gold-40k`.
- Do not call `kagglehub.dataset_load` or `dataset_download` from this local workspace:
  outside Kaggle, KaggleHub downloads the selected resource into a local cache, and this
  machine does not have enough free space.
- The supplied example also needs a concrete tabular `file_path`; an empty path cannot be
  used to load the mixed/large dataset as one Pandas DataFrame. `load_dataset` is deprecated
  in current KaggleHub in favor of `dataset_load`.
- Safe execution route: create a Kaggle Notebook, attach `web-gold-40k` as an Input, and run
  validation/training there. KaggleHub is already authenticated in Kaggle Notebooks and
  serves attached resources from Kaggle's shared resource cache rather than the VM disk.
- No API token was stored, echoed, committed, or used during this check; no dataset file was
  downloaded. If a token was pasted into any chat/plaintext location, revoke and regenerate it.

## 2026-07-17 — separate Kaggle 40k data-validation notebook
- Added `notebooks/kaggle_gold_data_validation.ipynb`; it is CPU-only, auto-detects the
  attached `kiyasmahmud/web-gold-40k` split directory, and never calls KaggleHub/download.
- Added reusable `scripts/validate_kaggle_gold.py`. It checks the 39,215-row handoff
  manifest, exact nested input allow-list, required labels, approved-only status, label
  logic/distributions, unique IDs, domain/task separation, exact-input duplicates and
  conflicts, every image reference, sampled image decodes, and text/confidence shortcut
  baselines. It also blocks publication readiness until the reported adult-domain inclusion
  or quarantine decision is confirmed. It writes only a small JSON report under
  `/kaggle/working`.
- Optional `--full-image-hash` performs streaming SHA-256 plus 64-bit difference hashes over
  unique referenced images. It blocks exact content overlap and cross-split perceptual pairs
  within dHash Hamming distance <=3. It is off in the quick notebook run and must be enabled
  for the final publication audit.
- Local smoke validation ran end-to-end on the older v14 fixture without modifying it. The
  validator correctly reproduced v14's known task-text leak (action accuracy 1.0000) and
  domain overlap, while passing schema, image-reference, sampled-decode, and confidence
  shortcut checks. Python compilation and all notebook code-cell compilation pass.
- The validation commit does not edit `notebooks/kaggle_gold.ipynb`. After rebasing onto
  the two newer training-notebook commits already on `origin/Code`, the local file matches
  the remote version exactly (SHA-256
  `340FEF1FC9A5703B4D0D0D8BA64080114FB89BCACA826B7E58D4A137A15EBE1E`).

## 2026-07-17 — Kaggle ZIP-in-place validation support
- The uploaded 40k dataset is a ZIP inside the attached Kaggle Dataset, not an extracted
  directory. Updated the separate validator and notebook to auto-detect either layout.
- ZIP mode locates the common folder containing `split_train.json`, `split_val.json`, and
  `split_test.json`, loads the JSON members directly, resolves image references against the
  same archive prefix, and streams image decode/SHA-256/dHash reads from the archive.
- No `extract`, `extractall`, KaggleHub download, or image copy is used. Only the small JSON
  validation report is written to `/kaggle/working`.
- End-to-end ZIP fixture test passed: nested split discovery, unique/safe member gate, six
  image-reference resolutions, six image decodes, exact SHA-256 audit, and dHash audit all
  completed directly from the archive. Directory-mode regression smoke also still passes.
- `notebooks/kaggle_gold.ipynb` remains outside the validation diff and unchanged at SHA-256
  `340FEF1FC9A5703B4D0D0D8BA64080114FB89BCACA826B7E58D4A137A15EBE1E`.

## 2026-07-18 — pulled Kaggle output and fixed deep dataset mount discovery
- Fast-forwarded three Kaggle commits (`03f56d7`, `3b7b453`, `f36b0e5`) containing the
  executed `kaggle_gold_data_validation.ipynb` output.
- Saved traceback: cell 2 raised `AssertionError: Dataset not found` even though Kaggle
  metadata showed dataset source ID `18087168` attached. Root cause was the notebook and
  validator searching ZIPs only to a fixed shallow depth; Kaggle can mount versioned inputs
  under a deeper `/kaggle/input/datasets/<owner>/<slug>/versions/<n>/...` hierarchy.
- ZIP and split discovery now falls back to recursive filename search at arbitrary mount
  depth. The notebook no longer fails in preflight: if it cannot choose a candidate itself,
  it passes `/kaggle/input` to the validator and prints candidate paths for diagnosis.
- Cleared the stale saved traceback/output and reset code-cell execution counts. A synthetic
  deep Kaggle-mount fixture passed nested ZIP discovery, direct split JSON reads, six image
  reference resolutions, and six direct archive image decodes without extraction.
- `notebooks/kaggle_gold.ipynb` was not edited and remains SHA-256
  `340FEF1FC9A5703B4D0D0D8BA64080114FB89BCACA826B7E58D4A137A15EBE1E`.

## 2026-07-18 — confirmed Kaggle dataset root
- User-confirmed attached root: `/kaggle/input/datasets/kiyasmahmud/web-gold-40k`.
- The validator and separate validation notebook now prefer this exact directory, then
  recursively locate the versioned ZIP beneath it. Generic auto-discovery remains as a
  fallback if Kaggle changes the mount layout in a future dataset version.
- No extraction/download behavior changed; the main `kaggle_gold.ipynb` remains untouched.

## 2026-07-18 — fixed Kaggle version-link traversal
- The pinned root still raised `No sibling split JSON files or compatible ZIP archive found`.
  Discovery reached the correct directory but used `Path.rglob()`, which does not descend
  through Kaggle's linked version directories.
- Replaced recursive discovery with a loop-safe `os.walk(..., followlinks=True)` traversal.
  It now finds ZIP archives and nested extracted split folders behind version links while
  continuing to stream ZIP contents without downloading, copying, or extracting them.
- Failed discovery now reports rejected ZIP reasons and the first files actually visible
  below the supplied root, so a future Kaggle layout difference can be diagnosed from one
  saved notebook traceback rather than another generic error.
- A Windows directory-junction fixture (the local equivalent of the linked Kaggle mount)
  passed nested ZIP discovery. A separate nested extracted-split fixture also passed.
- Simplified the separate validation notebook preflight to pass the confirmed root directly
  to the validator and display whether root entries are links. `notebooks/kaggle_gold.ipynb`
  remains outside the change.

## 2026-07-18 — first successful Kaggle 39k validation result
- Pulled Kaggle output commit `7eb78e8`. The validator found the attached dataset at
  `/kaggle/input/datasets/kiyasmahmud/web-gold-40k/final_data_set_40k` and completed the
  quick audit in about 2 minutes 13 seconds without downloading or extracting it.
- Result: 31 PASS, 1 FAIL, 1 WARN, 3 SKIP; `publication_ready=false`.
- Strong verified properties: 39,215 expected rows; valid schema and label logic; unique
  sample IDs; zero domain overlap; zero task/trajectory overlap; zero exact full-input
  overlap or conflicts; all 78,430 image references exist; zero image-path overlap; and
  600/600 sampled images decode successfully.
- Shortcut checks passed their registered gates: task-text-only action accuracy 0.3537
  versus 0.1901 majority accuracy (macro-F1 0.2374), and confidence-only outcome
  MCC 0.1132 / ROC-AUC 0.5609. The task wording still contains moderate action signal and
  must remain a reported baseline/ablation even though it is below the blocker threshold.
- Publication blockers: all 39,215 rows remain `review_status=pending`; exact SHA-256 and
  near-image dHash split-overlap audits were not run; and the protocol decision for 1,354
  rows (3.45%) from 16 adult domains remains unresolved.
- Non-blocking balance warning: SUCCESS is 43.70%, 1.30 percentage points below the stated
  45% lower target. Action classes are well balanced (largest 18.98%).
- Do not start headline Q1 training yet. First complete/record human review, resolve or
  quarantine the adult-domain rows, rerun split construction if rows change, then enable
  the full image-hash audit and rerun every validation gate.

## 2026-07-18 — 39,215-row retention and training boundary
- User will retain the current 39,215-row corpus rather than add filler to reach an exact
  40,000 rows, and a teammate will perform the manual review. Report the exact 39,215 count
  consistently; the rounded dataset name does not require synthetic padding.
- The 1,354 adult-domain rows may remain only with a written inclusion, ethics, and safety
  protocol. Keeping rows means no split rebuild is needed unless manual review rejects or
  modifies records; any removal or label correction requires rerunning all split gates.
- Pipeline smoke testing on 16 rows may start while review and full image hashing run in
  parallel. Do not launch headline/full training until those publication gates pass.
- Before mini multitask training, fix two methodology issues in the current gold runner:
  `state_after` presently reaches the shared action/bbox/confidence heads (future-information
  leakage), and the `train` stage automatically evaluates the test split. Use causal pre/post
  head routing and reserve test evaluation for the final frozen model selection protocol.

## 2026-07-18 — modular causal smoke/mini notebook
- Reworked `notebooks/kaggle_gold.ipynb` as the explicitly authorized smoke/mini driver for
  the 39,215-row dataset. It has a single `STAGE = "smoke" | "mini"` control, asserts the
  new 23,499/7,861 train/validation counts, clears stale outputs, records package and commit
  versions, and never loads test records during development stages.
- Added causal gold routing while preserving the Gold 40K input allow-list. The same shared
  VLM+adapter encodes two views: `pre_*` contains state-before plus task/domain and feeds
  action, bbox, and confidence-before; `post_*` contains before+after plus task/domain and
  feeds outcome, failure type, recovery, memory, and recovery outcome. No label is inserted
  into either prompt.
- Added `train/gold_stages.py` so the notebook orchestrates rather than duplicates model
  construction. Smoke selects 16 label-covering rows and checks stream shapes, finite loss,
  finite backward gradients, and a real parameter update. Mini uses a deterministic,
  failure-stratified 5,000-row train subset plus 500 validation rows, requires decreasing
  loss and positive validation MCC, and perturbs/reloads a checkpoint to prove identical
  predictions return.
- Gold checkpoint selection now honors `train.early_stop_metric=outcome_mcc`; checkpoint
  files include LoRA, adapter, all heads, optimizer, scheduler, scaler, epoch, and step.
  Gradient accumulation now flushes the final partial group instead of silently dropping it.
- Corrected evaluation semantics: recovery-outcome accuracy/MCC mask null (not-attempted)
  labels; agent-confidence is reported as MAE against its pre-action target; outcome ECE is
  computed from outcome softmax confidence; failure/action macro-F1 are logged. The
  confidence calibration loss now targets observed action success rather than whether the
  separate outcome head happened to classify the sample correctly.
- Corrected the stale five-action test/documentation to the six Gold 40K actions, including
  PRESS_KEY. Local verification: all edited Python files and all notebook code cells compile,
  notebook JSON is valid/output-free, merged config checks pass, and pytest reports 1 passed
  with GPU/torch-dependent tests skipped because this local Python environment has no PyTorch.
  The required real forward/backward smoke remains the first Kaggle execution gate.

## 2026-07-18 — five-epoch mini result export
- Changed the Gold mini-training default from 3 to 5 epochs in the Kaggle notebook,
  reusable stage function, and command-line runner. Mini training raises early-stop patience
  to the requested epoch count so this fixed development gate produces all five results.
- Added a dependency-free CSV exporter. A successful mini run writes one row per completed
  epoch, all training/validation metrics, the selection metric, best-epoch flag, dataset
  sizes, and checkpoint status to `/kaggle/working/gold_mini_result.csv`.
- The notebook now asserts that exactly five epoch records exist and that the final CSV was
  created before declaring the mini stage passed.
- Local verification passed: CSV export regression plus the existing dependency-free guard
  report 2 passed / 4 PyTorch-dependent skipped; changed Python files and every output-free
  notebook code cell compile, notebook JSON is valid, and `git diff --check` passes.

## 2026-07-18 — two-reviewer manual dataset guide
- Added `docs/DATASET_MANUAL_REVIEW_GUIDE.md` as a beginner-friendly handoff for the two
  human reviewers. It explains the 39,215-row dataset, nested schema, current distributions,
  label meanings, trajectory-level image/action/outcome/failure/recovery checks, and the
  distinction between the 7,559-row sample package and full approved-only review.
- Defined a two-person protocol: shared calibration, 10% independent overlap, trajectory-level
  work allocation, second review for every correction/rejection, disagreement adjudication,
  immutable review logs, and agreement/kappa reporting.
- Documented evidence-based change rules, prohibited edits, known blank/error and adult-domain
  queues, review-log columns/reason codes, safe correction/versioning workflow, final full-image
  hash audit, and the exact deliverables required before claiming publication readiness.

## 2026-07-18 — recovery-controlled mini v1 implementation
- Pulled and audited `kiyasmahmud/kaggle-gold-v14`: the five-epoch engineering run passed,
  but outcome MCC plateaued at 0.5217, recovery accuracy stayed at the ~0.75 NONE-class
  prior, selected-checkpoint recovery-outcome MCC was 0.1864, and bbox/calibration degraded.
- Added deterministic joint-proportional selection for the 5,000 training rows across failure,
  action, recovery attempt/strategy/outcome, memory, and bbox availability. Added a recovery-aware
  physical-batch schedule that uses every selected row exactly once and spreads attempted
  recoveries without validation oversampling or train-row duplication.
- Recovery strategy now uses normalized sqrt-inverse-frequency weights (cap 3.0) on both the
  failure and memory recovery logits. Action/failure/outcome/recovery and recovery-outcome BCE
  weights are derived from the exact selected training rows; validation labels never affect loss
  weights. Loss coefficients, architecture, learning rates, seed, and primary outcome-MCC
  selection remain unchanged.
- Preserved the exact legacy v14 failure-stratified 500-row validation selector for the controlled
  comparison. The new run uses the unique `recovery_v1` experiment tag and retains all five epoch
  checkpoints. A validation-only historical-checkpoint re-evaluation stage can compute the newly
  added metrics for v14 without opening the test split.
- Expanded honest evaluation: macro-F1/balanced accuracy/MCC and majority baselines for every
  categorical head; Brier scores; recovery denominators and predicted-class count; bbox mean/median
  IoU and Recall@0.5; per-class precision/recall/F1, distributions, confusion matrices; raw and
  weighted loss terms; independent best epochs; and explicit offline-recovery terminology. Scalar
  history stays in CSV and non-tabular evidence is exported to `gold_mini_diagnostics.json`.
- Added predeclared quality gates at the outcome-selected checkpoint: outcome retention, recovery
  lift/diversity/outcome MCC, and non-regression bounds for action, bbox, and calibration. Engineering
  PASS and quality PASS/FAIL are deliberately separate so a completed weak experiment is reported
  honestly instead of crashing or being hidden.
- Separate `notebooks/kaggle_gold_recovery_v1.ipynb` integration is output-free and asserts five
  checkpoints, zero duplicated scheduled rows, fixed validation comparability, CSV/diagnostics
  creation, and test-split isolation. The teammate's executed `kaggle_gold.ipynb` v14 result is
  preserved unchanged. Downloaded Kaggle artifacts are ignored by Git and pytest is constrained
  to the authoritative `tests/` tree.
- Local verification: Ruff clean; `10 passed / 5 skipped` (GPU/PyTorch-dependent checks require
  Kaggle); all Python files and notebook code cells compile; notebook JSON is valid with zero saved
  outputs/execution counts; merged Gold config assertions and `git diff --check` pass. Next required
  runtime gate is the Kaggle 16-row GPU smoke, followed by the controlled five-epoch mini. Headline
  training remains blocked by manual review/adult-domain protocol and full SHA-256/dHash audit.

## 2026-07-19 — recovery-controlled mini v1 Kaggle result analysis
- Downloaded the latest `kiyasmahmud/kaggle-gold-v14` output to the ignored local folder
  `kaggle_outputs/kaggle-gold-v14-latest/`. Verified all five epoch checkpoints plus `last.ckpt`
  are complete (~234 MB each), and the CSV, diagnostics, environment manifest, and mini report are
  present. The run used commit `be30558715e1876bbd58a1c11c4bb8987ff82982`.
- Engineering status is PASS: five epochs completed, train loss decreased 0.9686 -> 0.5264,
  checkpoint round-trip passed, exactly 5,000 unique train rows were scheduled with zero duplicates,
  and no test rows were read. The predeclared quality status is FAIL.
- At the outcome-selected epoch 4: outcome MCC 0.5080 / balanced accuracy 0.7527, failure macro-F1
  0.7538, fail-type macro-F1 0.4874, action accuracy 0.4140 / macro-F1 0.3793, recovery macro-F1
  0.3403 / MCC 0.1994, recovery-outcome MCC 0.1452, memory macro-F1 0.6677, outcome ECE 0.2104,
  bbox mean IoU 0.0108, median IoU 0, and Recall@IoU50 0.
- Versus the original v14 outcome-selected checkpoint, outcome MCC changed 0.5217 -> 0.5080,
  action accuracy 0.396 -> 0.414, recovery-outcome MCC 0.1864 -> 0.1452, and ECE
  0.1853 -> 0.2104. Sampling/weighting successfully broke the recovery NONE-only collapse
  (four predicted classes; macro-F1 beats the 0.2143 majority macro-F1), but it did not produce a
  better unified checkpoint.
- Class diagnostics expose structural blockers: LOOP_DETECTED F1 is 0 despite 15 validation rows;
  BACKTRACK F1 is 0; validation has no RETRY or ABORT rows and the 5k training subset also has none,
  so a six-way recovery claim cannot be learned or evaluated from this experiment. Action predictions
  overproduce NAVIGATE/PRESS_KEY and underproduce CLICK/SELECT/SCROLL. Bbox MAE looks superficially
  acceptable while IoU proves localization is effectively nonfunctional.
- Loss-scale audit: at epoch 4 the nominally 0.10-weighted bbox term contributes only ~0.0024 of
  total loss 0.5264 (~0.5%); fail-type/action/recovery terms dominate. More epochs alone are not the
  remedy: recovery-outcome MCC peaks at epoch 0 (0.2074) then degrades while training loss continues
  downward, showing overfitting/negative multitask transfer.
- Causal audit found a deeper recovery issue. Dataset review rules state `recovery_success` is verified
  from later trajectory steps, but `GoldDataset` feeds the recovery-outcome head only the current row's
  before/after action screenshots plus goal/domain. The target therefore depends on evidence absent
  from the model input. Fix by re-exporting existing replay trajectories as recovery transitions
  `(failure state, executed recovery, post-recovery state, success)` or remove recovery-success as a
  prediction head and retain it only as a memory-index filter. This should use existing replays rather
  than recollecting the whole dataset.
- Recommended next controlled order: (1) finish human review and full hash gate; (2) build the causal
  recovery-transition export; (3) factor recovery into `needs_recovery` plus an attempted-row-only
  strategy classifier over supported classes; (4) condition post-action diagnosis on the causally
  observed executed action; (5) replace pooled-vector bbox MSE with a spatial grounding head and
  SmoothL1+GIoU/IoU supervision; (6) normalize or dynamically balance multitask gradients and use a
  predeclared composite/Pareto checkpoint rule; (7) rerun 5k smoke/mini before any full-data run.

## 2026-07-19 — supplied v12 metrics and leakage re-audit
- Inspected `C:\Users\kiyas\Downloads\gold_v12_metrics.csv` and the supplied terminal screenshot.
  The reported v12 gold-test scores are outcome MCC 0.8372, balanced accuracy 0.9254, failure
  macro-F1 0.9114, action accuracy 0.9612, recovery accuracy 0.8760, memory accuracy 0.9018,
  ECE 0.2175, and bbox MAE 0.0688. The screenshot itself correctly says to ignore
  recovery-outcome accuracy because that head was disabled/sparse.
- Re-audited the local v12 corpus (1,970 rows; 1,185/398/387 train/val/test) with the current
  validator, including full SHA-256 and dHash checks. Saved the ignored report at
  `kaggle_outputs/v12_reaudit_2026-07-19.json`.
- v12 is not comparable to the current 39k domain-held-out experiment: all 26 v12 domains occur in
  all three splits; 163 exact image-content hashes cross splits; and 304,471 cross-split image pairs
  have dHash distance <=3. Task IDs are disjoint, but domain and visual-template generalization are
  not tested.
- The v12 task-text-only action baseline reaches 0.8682 accuracy / 0.8819 macro-F1 on test versus
  the neural model's 0.9612 action accuracy. Much of the apparent 96% action result is therefore
  available from task wording alone. By comparison, the verified 39k task-text baseline is 0.3537
  and the recovery-v1 model reaches 0.4140: the absolute number is lower because the shortcut was
  deliberately removed, while the incremental multimodal lift is of similar order.
- v12 training predates causal routing. Its single shared VLM input contains both `state_before` and
  `state_after`, then feeds action, bbox, and pre-action confidence heads. Those pre-action outputs
  therefore receive future information. The 39k causal runner intentionally restricts them to
  `state_before`; the score drop is expected and methodologically necessary.
- v12 has only six successful recoveries versus 464 failed recoveries; recovery-outcome was not a
  meaningful trained result. Its high recovery-strategy accuracy cannot substitute for recovery
  success evidence. All 1,970 rows also remain `review_status=pending`.
- The original 39k v14 controlled checkpoint is not far better than recovery-v1: outcome MCC
  0.5217 vs 0.5080, while action accuracy is 0.396 vs 0.414. Its ~0.75 recovery accuracy was the
  NONE-class prior; recovery-v1 lowers raw accuracy while increasing class diversity and honest
  recovery macro-F1. Preserve the old scores as pilot/easy-split evidence, not Q1 headline claims.
- Improvement must target honest generalization rather than recreate v12 leakage: add executed action
  only to the post-action verifier; construct temporal context for LOOP_DETECTED; re-export proper
  recovery transitions from existing replays; use hierarchical conditional recovery heads; replace
  global pooled bbox regression with spatial grounding; increase/tiling image resolution for small UI
  text; and control multitask gradient/loss scale before another 5k mini run.

## 2026-07-19 — causal recovery-v2 implementation complete; Kaggle runtime pending
- Added a reference-only recovery transition builder and CLI. It joins rows within a task by
  `step_index` as `failure state -> next executed action -> post-recovery state -> success`, copies
  no images, rejects invalid/ambiguous/missing transition supervision, and reports coverage plus
  integrity violations. The full audit reports split-wise counts for RETRY, ABORT, BACKTRACK, and
  LOOP_DETECTED so any additional collection can be narrowly targeted.
- Gold v2 now supplies the executed current action only to the post-action verifier prompt. The
  pre-action stream remains action-free and continues to own action type, bbox, and confidence.
  Recovery-success uses a separate sparse VLM stream containing only proper transition rows, so
  future recovery state cannot leak into the ordinary outcome/action heads.
- Replaced flat all-row recovery supervision in the v2 config with a binary `needs_recovery` loss
  on all rows and strategy CE only on attempted-recovery rows. Added composed inference plus honest
  needs-recovery and attempted-strategy accuracy/macro-F1/balanced-accuracy/MCC, majority baselines,
  per-class diagnostics, and transition-only recovery-outcome metrics.
- V2 preserves Qwen image-token hidden states for an attention grounding bbox head. Predictions are
  bounded normalized xywh boxes; training uses masked SmoothL1 + GIoU. Mean IoU and Recall@IoU50
  are explicit quality gates, with MAE retained only as a supporting metric.
- Added separate residual adapters for policy, diagnosis, memory, and recovery plus learned
  uncertainty weighting for active multitask losses. Loss parameters are in the optimizer and both
  task-adapter and loss states are saved/restored in checkpoints. Inactive sparse terms do not push
  their uncertainty parameters.
- Added `configs/backbones/qwen2vl_2b_gold_v2.yaml`, the registered protocol
  `docs/RECOVERY_V2_EXPERIMENT.md`, recovery-v2 additions to the two-reviewer guide, and the isolated
  output-free `notebooks/kaggle_gold_recovery_v2.ipynb`. Both earlier Kaggle notebooks remain
  untouched. The new notebook performs the dataset audit/manifest export, enforces a 16-row smoke,
  then runs exactly 5,000 train / 500 validation rows for five epochs and saves CSV, diagnostics,
  environment, reports, manifests, and all checkpoints.
- Controlled-report metadata no longer falsely lists architecture/loss coefficients as fixed for
  v2. Predeclared v2 gates evaluate the outcome-MCC-selected epoch and separate engineering PASS
  from outcome/action retention, hierarchical recovery lift, transition-outcome MCC, bbox IoU/
  Recall@IoU50, and calibration quality.
- Local schema validation on the small v12 corpus found 285/285 proper train transitions and 98/98
  proper validation transitions with no missing, ambiguous, nonconsecutive, or invalid joins. This
  validates the join contract only; it is not evidence about the current 39k counts or model quality.
- Local verification passed: Ruff clean; `13 passed / 5 skipped` (PyTorch/GPU checks require Kaggle);
  Python compileall passed; merged v2 config assertions passed; notebook JSON and every code cell
  compile with no saved outputs/execution counts; and `git diff --check` passed. Required next gate:
  run recovery-v2 smoke on Kaggle, restart the kernel, run the five-epoch mini, then inspect the
  generated full class audit and quality gates before authorizing any headline/full-data training.

## 2026-07-20 — recovery-v2 epoch audit and evidence-driven v2.1 correction
- Audited the supplied recovery-v2 epoch 0/1 logs. The causal transition head is validated as a
  useful change: recovery-outcome MCC improved 0.4970 -> 0.7268 and macro-F1 0.7415 -> 0.8566.
  Outcome MCC reached 0.5514 (above the v14 0.5217 reference), memory MCC reached 0.6635, and
  outcome ECE fell to 0.0625. Action accuracy remained within the registered non-regression band.
- Confirmed two code defects rather than assuming the data was bad. First, attempted-strategy
  metrics consumed the composed recovery prediction, so an all-negative needs-recovery gate forced
  every attempted strategy prediction to `NONE` and produced a false zero. Second, the binary
  needs-recovery BCE was unweighted even though the exact 5k subset has 1,191 positive versus 3,809
  negative rows; the printed 1.93 weight applied only to success/failure within attempted recovery.
- Corrected evaluation to retain raw conditional-strategy predictions separately from the composed
  end-to-end recovery decision. Attempted-only accuracy/macro-F1/class diversity and diagnostics now
  use raw strategy logits; overall recovery metrics still honestly include the binary gate.
- Added exact selected-training-row needs-recovery `pos_weight = negative / positive` (cap 5.0),
  recorded its counts/scheme in the class-weight report, and never uses validation labels. For the
  observed v2 subset this resolves to approximately 3.20.
- Did not guess a new bbox loss or arbitrary coefficient. The unchanged v2 localization metrics
  (MAE 0.6106, mean IoU 0.0079, Recall@IoU50 0 across epochs 0/1) instead triggered direct
  instrumentation: first-step gradient norms, epoch parameter-update norms, bbox coordinate
  prediction/target distributions, spatial-token counts, and learned uncertainty multipliers.
- Added a bbox-specific residual grounding adapter so localization no longer shares the policy
  adapter with action classification. Strengthened smoke to require real bbox supervision plus
  finite nonzero gradients and optimizer updates for bbox, grounding adapter, needs recovery,
  strategy, and recovery outcome. Checkpoint round-trip now verifies every affected output/module.
- Separated the nominal weighted loss from the uncertainty objective. The latter may legitimately
  become negative because of learned log-variance terms, so the loss-decrease gate now uses the
  interpretable nominal weighted loss and CSV logs both log-variances and effective multipliers.
- Added registered config `qwen2vl_2b_gold_v2_1.yaml`, protocol
  `docs/RECOVERY_V2_1_EXPERIMENT.md`, and isolated output-free notebook
  `notebooks/kaggle_gold_recovery_v2_1.ipynb`. Required order is smoke -> one-epoch 5k diagnostic
  -> five-epoch mini only after diagnostics are healthy; v2 artifacts remain preserved.
- Local verification passed: Ruff clean; `13 passed / 8 skipped` (the added tensor/head tests and
  all GPU paths require the Kaggle PyTorch runtime); Python compileall passed; v2.1 merged-config and
  notebook-cell assertions passed; all older Kaggle notebooks have zero diff; and
  `git diff --check` passed. The next evidence must come from the v2.1 Kaggle smoke, not another
  assumption-driven training run.

## 2026-07-20 — bbox v2.2 correction implemented after diagnostic collapse
- Audited the supplied v2.1 one-epoch diagnostic before changing code. Its bbox prediction is a
  near-constant full-image box (`x=0.00014`, `y≈0`, `width=0.99986`, `height=0.999998`) with mean
  IoU 0.0079 and Recall@IoU50 0. The bbox output and grounding adapter both had nonzero gradients and
  substantial optimizer updates, while uncertainty slightly upweighted bbox. This rules out frozen
  parameters or a starved generic task coefficient and supports a geometry/objective correction.
- Added config-gated centre-format bbox prediction. V2.2 predicts normalized `cxcywh` internally,
  keeps the existing public/metric output as bounded top-left `xywh`, and replaces equal
  mean-SmoothL1/GIoU with separately logged DETR-style `5*L1(cxcywh) + 2*GIoU(xyxy)`. Older v2/v2.1
  configs and outputs retain their original path.
- Added a read-only full train/validation bbox audit against each actual `state_before` image plus
  strict v2.2 dataset enforcement. It reports exact IDs/reasons and never clips bad thesis labels.
  Reviewers must reconstruct the box from image/replay evidence or set only the unrecoverable bbox
  to `null`; the row remains available for every non-localization task.
- Running the audit on the local structured v14 reference copy found real coordinate-space defects:
  85/1,796 non-null train boxes and 23/621 validation boxes are invalid, dominated by vertical
  coordinates such as `y=1223.5` for a 1280x720 image. This local copy is smaller than the current
  Kaggle 39k corpus, so its counts are not substituted for the required Kaggle full audit. The
  supplied v2.1 validation distribution independently showed normalized target `y` reaching 1 with
  positive height, consistent with the same issue in the current run.
- Added a bbox-only 32-row/100-step micro-overfit gate that freezes the VLM and unrelated heads,
  runs only the pre-action stream, and trains the projection/grounding/bbox path. It requires loss
  decrease, IoU gain >=0.10, final training mean IoU >=0.20, full-screen fraction <=0.10,
  nonconstant predictions, and nonzero bbox/grounding gradient and update before another 5k epoch.
- Added registered config `qwen2vl_2b_gold_v2_2.yaml`, protocol
  `docs/RECOVERY_V2_2_EXPERIMENT.md`, reviewer guidance for mismatched coordinate spaces, and the
  isolated output-free `notebooks/kaggle_gold_recovery_v2_2.ipynb`. Required order is
  `audit -> smoke -> bbox_overfit -> diagnostic -> mini`; `kaggle_gold.ipynb` and all v2/v2.1
  notebooks remain untouched.
- Local verification passed: Ruff clean; `17 passed / 10 skipped` (PyTorch/GPU paths require
  Kaggle); Python compileall passed; v2.2 merged-config assertions passed; notebook JSON and every
  code cell compile with no outputs/execution counts; `git diff --check` passed. The first Kaggle
  action is `STAGE='audit'`; do not bypass its reported data corrections.

## 2026-07-20 — full Kaggle bbox audit resolved with target-level masking
- Analyzed the user-supplied full Kaggle audit rather than inferring from the earlier local subset.
  Train has 23,499 records, 8,761 non-null boxes, 6,719 valid boxes, and 2,042 invalid boxes;
  validation has 7,861 records, 2,841 non-null boxes, 2,349 valid boxes, and 492 invalid boxes.
  Combined, 2,534/11,602 non-null boxes are invalid (`21.84%`), while 9,068 remain valid.
- The dominant errors are bottom-boundary overflow and y-origin outside 1280x720 viewport images,
  including document-space y values in the thousands. This is a systematic coordinate-space
  mismatch, so clipping or manually guessing all 2,534 replacements would create label noise.
- V2.2 now retains every record and every non-bbox label while setting `bbox_mask=0` only for an
  invalid localization target. The original split JSON is neither edited nor silently clipped.
  The audit separately counts bbox-only maskable defects and fatal missing/unreadable image errors;
  only the former can pass as `PASS_WITH_INVALID_BBOX_MASKED`.
- The smoke stage guarantees at least one verified valid bbox target. The 32-row micro-overfit stage
  now samples only boxes verified against their actual images, eliminating random audit failures.
  Mini reports include the raw train/validation bbox geometry for the selected 5k/500 rows so paper
  denominators remain explicit.
- Updated the isolated output-free `notebooks/kaggle_gold_recovery_v2_2.ipynb`, v2.2 experiment
  protocol, reviewer guide, config, and regression tests. `kaggle_gold.ipynb` and older recovery
  notebooks remain untouched. Local verification: Ruff and compileall pass; `18 passed / 12 skipped`
  (tensor/GPU paths require Kaggle); notebook JSON/cell compilation and `git diff --check` pass.
- Next Kaggle action: connect `notebooks/kaggle_gold_recovery_v2_2.ipynb`, run `STAGE='audit'`, and
  require `training_disposition='PASS_WITH_INVALID_BBOX_MASKED'`, `masked_bbox_rows=2534`,
  `bbox_supervision_rows=9068`, and `fatal_invalid_bbox_rows=0` before moving to `STAGE='smoke'`.

## 2026-07-20 — v2.2 smoke result accepted; report-contract fix
- Pulled Kaggle result commit `2fa4a40`. It executed the intended code commit `667ed69` on a T4.
  The full audit passed its training disposition with 31,360 records retained, 9,068 valid bbox
  targets, 2,534 invalid bbox targets masked, zero fatal image errors, and zero test rows read.
- The core 16-row smoke returned `status=PASS`: all 16 rows were processed, loss was finite
  (`1.6658`), four valid bbox targets were supervised, all required bbox/recovery/grounding probes
  had positive gradients and optimizer updates, every sampled row retained 252 spatial tokens, and
  peak allocated GPU memory was 4.16 GB.
- The notebook's final policy cell stopped only because the smoke report omitted the observational
  field `test_rows_read`; this was a report-schema `KeyError`, not a model, loss, data, or GPU
  failure. Added the explicit constant `test_rows_read: 0` to `run_gold_smoke` plus an AST-based
  regression test. No learning behavior or registered experiment factor changed.
- Cleared the stale executed/error output from `notebooks/kaggle_gold_recovery_v2_2.ipynb` while
  retaining `STAGE='smoke'`. Rerun this cheap stage once to produce a completely green publication
  artifact; only then change the stage to `bbox_overfit`.

## 2026-07-20 — bbox micro-overfit gate authorized
- No additional Kaggle commit followed the smoke-report fix. Reassessed whether repeating the GPU
  smoke would add evidence: the original `run_gold_smoke` had already returned `status=PASS` only
  after processing all 16 rows, checking finite loss/backward, verifying every required gradient and
  parameter update, confirming valid bbox supervision/spatial tokens, and avoiding the test split.
  The later `KeyError` was outside that function and the fix added only the constant report field
  `test_rows_read: 0`; it did not affect data selection, forward/backward, loss, or optimization.
- Accepted that existing smoke as the engineering gate rather than spending another Kaggle GPU run
  solely to reproduce an observational field. Advanced the clean isolated notebook to
  `STAGE='bbox_overfit'`. The registered next gate remains 32 verified valid bbox rows for 100
  steps; diagnostic training stays blocked until every micro-overfit check passes.

## 2026-07-20 — recovery-v2.3 coordinate grounding implemented
- Analyzed the completed v2.2 32-row/100-step micro-overfit report before changing code. Bbox MAE
  improved from 0.31535 to 0.11328 and both bbox/grounding parameters updated, but mean IoU improved
  only 0.00406 -> 0.02465 (+0.02059 versus the registered +0.10 gate), final mean IoU missed the
  registered 0.20 gate, and predicted y collapsed near the top edge (mean 0.03018, std 0.00391).
  The first reported bbox and grounding gradients were non-finite under scaled FP16. This evidence
  supports a coordinate-representation and numerical-stability correction, not a lower threshold,
  generic loss-weight increase, or wholesale data recollection.
- Added explicit normalized Qwen patch centres derived from `image_grid_thw` after spatial merging,
  with a strict token-count alignment check. Recovery-v2.3 adds these coordinates to the spatial
  attention tokens, obtains the bbox centre through differentiable attention soft-argmax, predicts
  width/height through the bbox MLP, and preserves the external normalized top-left `xywh` contract.
  All legacy/content-attention configs remain on their previous code path.
- The frozen/quantized VLM remains in FP16 while the v2.3 trainable grounding adapter, coordinate
  projection, attention, bbox trunk/output, and DETR bbox loss run in FP32. The overfit probe disables
  dropout, records the first accepted finite gradients, counts attempted/rejected non-finite steps,
  and requires zero rejected steps. The original 32 rows, seed 42, 100 accepted updates, L1:GIoU
  ratio 5:2, IoU thresholds, and full-screen threshold remain unchanged.
- Added a deterministic visual montage of the exact 32 overfit records with their original bbox
  targets drawn in green. The isolated v2.3 notebook starts at `STAGE='smoke'` because the bbox
  architecture changed and refuses `bbox_overfit` until a reviewer explicitly sets
  `BBOX_MONTAGE_REVIEWED=True` after inspecting all targets.
- Added `configs/backbones/qwen2vl_2b_gold_v2_3.yaml`,
  `docs/RECOVERY_V2_3_EXPERIMENT.md`, output-free
  `notebooks/kaggle_gold_recovery_v2_3.ipynb`, spatial utilities, and config/notebook/gradient-path
  regression tests. V2.2 and `notebooks/kaggle_gold.ipynb` were not modified.
- Local verification passed: Ruff clean; `21 passed / 15 skipped` (PyTorch/GPU tensor execution
  requires Kaggle); Python compileall passed; merged config and every notebook code cell compile;
  notebook outputs/execution counts are empty; and `git diff --check` passed. This does not guarantee
  the empirical IoU gate. The next evidence must be the v2.3 Kaggle `smoke`, followed by manual
  montage review and only then the unchanged `bbox_overfit` gate.

## 2026-07-20 — v2.3 bbox overfit failure isolated to zero-size saturation
- Analyzed the user-supplied v2.3 audit and complete 32-row/100-step overfit report. The audit is an
  accepted PASS: 31,360 records retained, 9,068 valid bbox targets, 2,534 invalid targets masked
  only from localization, zero fatal image errors, and zero test rows read. The exact overfit sample
  contains 32/32 valid boxes, so invalid dataset geometry did not cause this failure.
- V2.3 fixed the earlier numerical and centre-grounding defects. All 100 optimizer steps had finite
  gradients; bbox/grounding first-gradient norms were 6.315/2.205 and update norms were 0.150/3.646.
  Attention entropy sharpened from 5.519 to 1.007 and the final x/y predictions became nonconstant
  (std 0.155/0.065). The loss decreased from a 7.188 first-window mean to 5.324, with the last
  pre-update step at 3.686.
- The remaining failure is the width/height decoder: public predicted width and height both became
  exactly zero with zero variance, versus target means 0.1559 and 0.0502. Consequently final mean
  IoU and Recall@IoU50 were both zero, and IoU gain was -0.00539. The current coordinate head uses
  `sigmoid(size_logits)` while the inherited head LR is 1e-3. It starts near width/height 0.54/0.53,
  far above these small targets; once logits overshoot deeply negative, sigmoid underflow produces
  zero size and its derivative cannot recover reliably. This mechanism matches both the code and
  the observed exact zero-size output; it is not a speculative data diagnosis.
- Do not run the 5k diagnostic and do not lower the IoU gates. The registered next correction should
  preserve v2.3 centre attention, FP32 grounding, rows, seed, steps, 5:2 outer loss ratio, and gates,
  while replacing only the size branch with train-only-prior initialization plus direct log-width/
  log-height supervision. Log internal centre/size/logit distributions at fixed step intervals so
  saturation or final-step overshoot is visible. Implement this as isolated v2.4 artifacts only
  after explicit approval; v2.3 remains the failed controlled result.

## 2026-07-20 — recovery-v2.4 log-size correction implemented
- Implemented the approved correction as an isolated v2.4 experiment; v2.3 and
  `notebooks/kaggle_gold.ipynb` remain unchanged. The coordinate-softargmax centre, FP32 grounding,
  deterministic 32 rows, seed 42, 100 steps, optimizer settings, 5:2 bbox ratios, and registered
  IoU/full-screen gates are inherited without relaxation.
- Added config-gated log-space width/height prediction. Public/internal sizes use a bounded
  exponential decode, while SmoothL1 reads the **unclamped** predicted log-width/log-height. This
  leaves a direct nonzero recovery gradient even when the decoded size reaches its numerical floor,
  removing the exact saturated-sigmoid mechanism demonstrated by v2.3.
- The size head now starts from the geometric mean width/height calculated only from valid bbox rows
  in the exact selected training records. Invalid localization targets are excluded consistently
  with their bbox mask; validation and test records never contribute to this prior. The prior and
  its source counts are saved in smoke/mini or overfit reports.
- Expanded the micro-overfit evidence with public coordinate minima/maxima, internal cxcywh size
  ranges, raw log-size distributions, centre/log-size/GIoU sublosses, and a named pre-update trace at
  optimizer steps 10,20,...,100. V2.4 additionally fails if any final public/internal width or
  height returns below `1e-6`; the original mean-IoU gain and final-IoU thresholds are unchanged.
- Added `configs/backbones/qwen2vl_2b_gold_v2_4.yaml`,
  `docs/RECOVERY_V2_4_EXPERIMENT.md`, output-free
  `notebooks/kaggle_gold_recovery_v2_4.ipynb`, and regression tests for training-only prior
  provenance, saturated-logit gradients, head initialization/decoding, combined-loss routing,
  inherited controls, and notebook compilation. The notebook deliberately starts at `smoke`
  because the size parameterization and loss changed.
- Local verification passed: Ruff clean; Python compileall passed; full local suite `24 passed / 18
  skipped` (PyTorch/GPU execution is unavailable in this Windows runtime and remains a Kaggle gate);
  merged v2.4 config proves optimizer equality with v2.3; notebook JSON and every code cell compile
  with empty outputs/execution counts; and `git diff --check` passed. The next permitted action is
  v2.4 `smoke`, manual confirmation of the unchanged montage, then `bbox_overfit`. Diagnostic/mini
  training remains blocked until every saved overfit check is true.
- During push, remote commit `916a698` arrived with the completed v2.3 Kaggle notebook evidence
  (`STAGE='bbox_overfit'`, montage reviewed, six executed cells with outputs). It was preserved by a
  clean rebase and not edited. Consequently the old source-hygiene test that requires the protected
  v2.3 notebook to remain at `STAGE='smoke'` and output-free now reports one expected failure; the
  post-rebase v2.4/v2.2 targeted suite remains green (`9 passed / 7 skipped`), Ruff remains clean,
  and compileall passes. Do not "fix" that failure by deleting the user's v2.3 evidence inside this
  v2.4 task; archive/clean the executed notebook only under a separately approved artifact policy.

## 2026-07-20 — v2.4 overfit result fixes size collapse; centre attention remains gated
- Analyzed the supplied full Kaggle v2.4 audit and 32-row/100-step overfit report. The full audit
  remains accepted with 31,360 records retained, 9,068 valid bbox targets, 2,534 invalid targets
  masked only from localization, zero fatal rows, and zero test rows read. The fixed probe itself is
  32/32 geometry-valid, so raw full-corpus geometry status `FAIL` is not the overfit cause.
- V2.4 solved the exact v2.3 saturation defect: final public widths/heights are positive and
  nonconstant, internal size minima are 0.0775/0.0358, log-size outputs are finite, every gradient
  step is finite, loss falls 6.772 -> 4.804, bbox MAE improves 0.1588 -> 0.0746, mean-IoU gain is
  0.1291 (passing the registered +0.10 gate), and Recall@IoU50 rises 0 -> 0.125.
- Only the unchanged final mean-IoU gate fails (`0.1291 < 0.20`). Size means are now close to target,
  and horizontal location is reasonable. The remaining error is vertical localization: internal
  predicted centre-y averages 0.0925 versus target centre-y about 0.1962, with much less spread.
  Attention entropy collapses 5.519 -> 1.104, showing a sharp but usually wrong patch selection.
- Verified against Hugging Face's Qwen2-VL implementation that merged vision positions are flattened
  temporal-height-width/raster order, matching the repository coordinate construction. Do not spend
  another run merely swapping coordinates or lower the IoU threshold.
- Next registered experiment should remain isolated: preserve v2.4 size/prior and all 100-step
  controls; first add a feasibility audit for duplicate pre-action inputs with conflicting bbox
  targets, then add direct target-distribution supervision to the existing attention map and log
  per-row/step localization. Do not simultaneously extend steps or tune the threshold. Diagnostic,
  mini, and full training remain blocked until the unchanged 0.20 micro-overfit gate passes.

## 2026-07-20 — recovery-v2.5 supervised patch attention implemented
- Implemented the evidence-selected v2.5 correction without changing v2.4, earlier recovery
  notebooks, or `notebooks/kaggle_gold.ipynb`. The fixed 32 rows, seed 42, 100 optimizer updates,
  optimizer settings, centre/log-size ratio 5.0, GIoU ratio 2.0, minimum +0.10 IoU gain, minimum
  0.20 final mean IoU, full-screen limit, FP32 grounding, size prior/decoder, recovery design, and
  every non-bbox objective remain inherited unchanged.
- Added a normalized `KL(target patch distribution || grounding attention)` auxiliary term on valid
  bbox rows. The masked target distribution is centred on the target bbox, scales with half its
  width/height, and assigns zero mass to padding. Only grounding-attention dropout is registered as
  zero so the supervised probabilities are stable; the inherited trunk/head dropout is unchanged.
- Added a pre-GPU feasibility gate for the exact fixed probe. It hashes decoded RGB pixels plus
  dimensions and combines them with the exact pre-action task/domain text. Identical deterministic
  inputs with conflicting normalized bbox targets now return a structured FAIL instead of being
  misdiagnosed as an optimization defect. The audit is read-only and reports zero test rows read.
- Expanded the overfit evidence to complete fixed-set evaluations at steps 0, 25, 50, 75, and 100.
  Every checkpoint records attention KL/entropy, bbox metrics and distributions, and all 32 rows'
  IDs, predictions, targets, IoUs, centre errors, attention peaks, and raw log sizes, plus the ten
  worst rows. V2.5 additionally requires attention KL to decrease; no empirical gate was weakened.
- Added `configs/backbones/qwen2vl_2b_gold_v2_5.yaml`,
  `docs/RECOVERY_V2_5_EXPERIMENT.md`, output-free
  `notebooks/kaggle_gold_recovery_v2_5.ipynb`, and focused regression tests for conflict detection,
  target distribution/masking, differentiability, head output contracts, combined-loss routing,
  inherited controls, and notebook isolation/compilation. The notebook starts at `STAGE='smoke'`.
- Local verification: Ruff clean; Python compileall passed; v2.5 non-PyTorch tests `4 passed` and
  PyTorch-dependent tests `4 skipped` because no local Python runtime has PyTorch; notebook JSON and
  every code cell compile with empty outputs/execution counts; and `git diff --check` passed. The
  wider bbox suite is otherwise green but retains the single known v2.3 notebook-hygiene failure
  caused by preserved executed Kaggle evidence. Actual tensor/GPU behavior remains intentionally
  gated by v2.5 Kaggle `smoke`, followed by manual montage review and then `bbox_overfit`; diagnostic
  and mini remain blocked until the unchanged bbox overfit checks all pass.

## 2026-07-21 — recovery-v2.7 checkpoint selection correction
- Preserved the completed v2.6 training evidence and model weights. V2.7 changes no data,
  architecture, loss, optimizer, seed, thresholds, or validation rows; it changes only how a
  completed epoch is permitted to represent the controlled experiment.
- Registered `all_gates_then_outcome_mcc`: evaluate all eight quality gates independently for every
  epoch, keep only all-gate-eligible epochs, then maximize the primary outcome MCC with an
  earlier-epoch tie break. If no epoch is eligible, the run remains quality `FAIL` and the
  unconstrained outcome epoch is retained only for diagnosis.
- Replaying the exact five-epoch v2.6 report produces eligible epochs `[3, 4]` and selects epoch 4
  (`outcome_mcc=0.5480665`). Epoch 1 remains recorded separately as the unconstrained maximum
  (`0.5542802`) and is not misreported as the selected quality checkpoint. All eight epoch-4 gates
  pass and zero test rows were read.
- Synchronized the selected epoch, checkpoint path, selected metric, quality report, CSV flags, and
  prediction round-trip load path. A fresh v2.7 mini now loads and round-trip checks the selected
  epoch checkpoint, rather than always loading the trainer's unconstrained first checkpoint.
- Replaced omission-prone hard-coded v2 metadata sets with numeric version comparison, so v2.6 and
  v2.7 reports retain every inherited recovery/bbox control. Added a selection-only config, pure
  replay utility, output-free Kaggle notebook, and regression tests covering the v2.6 epoch history,
  no-eligible failure, deterministic ties, missing checkpoint rejection, config invariance, report
  synchronization, CSV selection markers, and notebook compilation.
- Local verification: exact v2.6 replay `PASS`; selected epoch 4 and eligible epochs `[3, 4]`; Ruff
  clean; Python compilation passed; focused suite `13 passed`; full suite `37 passed / 22 skipped / 2
  known failures`. The two failures are pre-existing hygiene assertions against preserved executed
  v2.3/v2.5 Kaggle evidence and are unrelated to v2.7. The fast v2.7 notebook does not retrain or
  claim a new checkpoint prediction round-trip; future fresh training through the v2.7 config does.

## 2026-07-21 - recovery-v2.7 full workflow and replay evidence split
- Preserved the completed no-GPU Kaggle selection replay, including its PASS transcript, as
  `notebooks/kaggle_gold_recovery_v2_7_selection.ipynb`. It records eligible epochs `[3, 4]`,
  selected epoch 4, outcome MCC `0.5480665242205773`, zero test rows, and the honest
  `NOT_MOUNTED` status for the old physical checkpoint.
- Replaced `notebooks/kaggle_gold_recovery_v2_7.ipynb` with the full output-free controlled
  workflow. It retains audit, smoke, 32-row bbox overfit, one-epoch diagnostic, and five-epoch mini
  stages; uses only the v2.7 config; exports versioned environment/report/CSV/diagnostic artifacts;
  and never opens the test split.
- The full mini contract now proves all-gate eligibility before ranking, derives the expected
  selected epoch from the fresh history, synchronizes the selected checkpoint and metric, requires
  the explicit selected-checkpoint prediction round-trip, retains the unconstrained best metric for
  diagnosis, and confirms exactly one selected row in the CSV.
- Corrected stale bbox-overfit notebook assumptions: v2.6/v2.7 register 200 optimizer steps, while
  the old notebook asserted a 100-step trace. V2.7 derives trace length and full-set evaluation
  steps directly from configuration. The core trajectory description also reports its actual final
  step instead of always claiming step 100.
- Local verification: both notebook JSON documents and all code cells compile; the full notebook has
  zero outputs/execution counts; the exact v2.6 selection replay passes and selects epoch 4; Ruff and
  `git diff --check` pass; focused selection/export tests are `14 passed`; the full suite is `38
  passed / 22 skipped / 2 known failures`. The two unchanged failures are the preserved executed
  v2.3/v2.5 notebook-hygiene checks and do not involve v2.7.

## 2026-07-22 - time-safe v2.7 epoch-4 continuation

- Inspected the complete failed-run archive instead of inferring from the screenshot. The log ends
  without a traceback at about 11 h 47 min after epoch-4 step 150/157, so the absent epoch-4 row is
  a finalization/session-time failure rather than evidence of a model-quality failure.
- Verified the retained epoch-3 checkpoint metadata: `epoch=3`, `step=628`,
  `epoch_complete=true`, selection metric `outcome_mcc`, value `0.5615662253`, and SHA-256
  `2f4a7e415c6382f0983d2c705d2cd6526d5e766c42319ff40f2adcc71240f9ba`. The four-row CSV and
  current quality gates select epoch 3 and pass all eight checks. `last.ckpt` is an incomplete
  rolling checkpoint from epoch 3 step 500 and is explicitly forbidden for this continuation.
- Added an output-free `kaggle_gold_recovery_v2_7_resume.ipynb` and modular resume runner. It accepts
  only the same v2.7 lineage, validates environment/config/epoch/step/metric/checkpoint mappings
  before GPU training, restores weights plus optimizer/scheduler/scaler, trains only epoch 4, then
  applies the registered selector to the complete 0–4 history.
- The selected physical artifact is copied to Kaggle working output, prediction-roundtrip tested,
  re-evaluated on the unchanged locked 500-row validation subset, and compared with its historical
  gate metrics before report/CSV/diagnostic export. Independent run rows and test rows are rejected.
- Recorded the only unavoidable limitation honestly: the historical checkpoint did not save RNG
  states, so the continued epoch uses registered seed 42 but is not a bitwise replay of the aborted
  in-memory epoch-4 stream. Trainer checkpoints now preserve Python, NumPy, CPU Torch, and CUDA RNG
  states for exact future interruption recovery.
- Added `docs/RECOVERY_V2_7_RESUME_RUNBOOK.md` plus pure provenance/history/checkpoint discovery and
  notebook-contract tests. The actual extracted epoch-3 metadata passes the new signature validator
  with expected step 628 and a `0.00000377` CSV-rounding difference.

## 2026-07-27 - existing-data bbox and weak-class improvement workflow

- Added a separate, CPU-only Kaggle workflow for improving the existing Web-Gold-40K export without
  touching `notebooks/kaggle_gold.ipynb`, extracting the attached ZIP, modifying source records, or
  reading the locked test split. The workflow streams only train/validation and records
  `test_rows_read=0`.
- Implemented a complete invalid-bbox review ledger and mask manifest. Every box is checked against
  its native `state_before` dimensions; invalid rows remain usable for every non-localization head
  while bbox loss stays masked. Because the exported input/label/meta schema has no verified
  document-to-viewport scroll offset, the system performs zero automatic bbox corrections and
  leaves replacement fields blank pending direct replay/screenshot evidence.
- Implemented deterministic trajectory-level review queues for `SCROLL`, `SELECT`, `NAVIGATE`,
  `LOOP_DETECTED`, `BACKTRACK`, `RETRY`, and `ABORT`. Complete trajectories stay together; 10% are
  assigned to both reviewers for agreement; recovery rows include failure state, executed recovery
  action/value, post-recovery state, and observed outcome.
- Added class-coverage evidence that audits existing nonzero classes first and requests targeted real
  collection only for zero-support recovery strategies that remain inside the registered thesis
  claim. In the current train/validation export, this applies to `RETRY` and `ABORT`; the workflow
  never duplicates or relabels data to fill them.
- Added reviewer montages, CSV/JSON outputs, a small downloadable review-package ZIP, an exact
  runbook, and synchronization with the existing manual-review guide. The raw 39,215-row dataset
  remains unchanged.
- Verification: focused audit/recovery suite `11 passed`; synthetic end-to-end nested-ZIP test
  confirms streaming, output creation, zero test rows, and no extraction. After rebasing onto the
  latest remote Kaggle evidence, the full repository suite is
  `57 passed / 22 skipped / 3 known failures`; the unchanged failures are preserved executed
  v2.3/v2.5/resume notebook-hygiene assertions and do not involve this workflow.
- Kaggle kernel `kiyasmahmud/web-gold-existing-data-improvement` version 3 completed on CPU.
  The accepted package has SHA-256
  `48534e7e815135b5530514887835be2b046da1efc1416c2d3d7124dc425e1770`; all 11 ZIP
  members pass integrity reading. The real output reconciles 2,534 unique invalid bbox rows
  (2,042 train + 492 validation) between the review CSV and mask manifest, with zero test rows,
  zero source mutation, and zero automatic correction.
- The bbox evidence is systematic: 2,132 rows have both bottom overflow and y-origin-outside,
  only 289 distinct invalid bbox values are repeated across 2,534 rows, and all affected
  `action_coordinates` are null. `SELECT` contributes 1,618 invalid rows, `TYPE` 552, and `CLICK`
  364. No exported scroll-offset evidence exists, so masking remains the only defensible automatic
  action.
- Existing validation support is SCROLL 1,293, SELECT 1,292, NAVIGATE 1,499, LOOP_DETECTED 240,
  and BACKTRACK 200. RETRY and ABORT remain zero-support classes requiring real targeted
  collection only if retained in the learned-strategy claim. The package contains 2,534 bbox rows
  and 1,977 trajectory-preserving weak-class rows; all human decision/correction fields remain
  intentionally blank.
- Added the separate interactive `kaggle_gold_manual_review.ipynb` workspace for the two human
  reviewers. It reads train/validation only, restores queue-specific immutable logs, skips already
  reviewed targets, validates native-image bbox proposals, requires correction evidence, shows
  causal recovery transitions, and leaves the source export untouched.
- Added review reconciliation that preserves both reviewers' events, measures raw agreement and
  Cohen's kappa, blocks unresolved/disagreeing decisions, and automatically creates a secondary
  task for the other reviewer whenever a singly assigned correction, rejection, quarantine, or
  ambiguity occurs. A reconciliation `PASS` permits only the controlled 5k improvement mini; it
  explicitly does not claim that all 39,215 rows are publication-ready.
- Current verification: the focused review/audit/overlay suite passes `28/28`; Ruff and
  `git diff --check` pass. The repository suite is
  `77 passed / 22 skipped / 3 known failures`. The same three
  pre-existing failures remain in executed v2.3, v2.5, and v2.7-resume notebook-hygiene checks and
  are outside this manual-review change.
- Added an evidence-checked runtime review overlay for the post-reconciliation controlled mini.
  It refuses incomplete/tampered reconciliation artifacts, verifies each original field before
  applying a correction, excludes confirmed reject/quarantine rows, validates corrected recovery
  tuples and bbox geometry, applies only to train/validation, reads zero test rows, and never
  rewrites the 39,215-row source. A separate CPU Kaggle notebook validates the overlay against the
  real mounted dataset before GPU work.
- Corrected the comparison contract for reviewed validation labels: historical v2.7 metrics are
  not directly comparable after corrections/exclusions. The selected v2.7 checkpoint must first
  be re-evaluated on the exact same checksummed overlay; the subsequent mini report records this
  requirement and provenance, and the CLI forbids a development overlay during locked-test eval.

## 2026-08-01 - DGX full-training workflow prepared
- Accepted the time-limited v2.8 mini only with an explicit protocol deviation: epochs 0-3
  completed and epoch 3 passed all eight registered gates; interrupted epoch 4 is not reported as
  a formal five-epoch completion. The first full seed remains Qwen2-VL-2B, seed 42.
- Added a real reviewed-Gold `full` stage. It trains all 24,107 combined train rows, selects only
  on all 7,861 original-Gold validation rows, reports all 194 RETRY/ABORT validation rows
  separately, retains every completed epoch checkpoint, exports CSV/JSON evidence and reads zero
  locked-test rows.
- Strengthened `Trainer` recovery for lab interruptions. `last.ckpt` now records the exact next
  physical batch, partial epoch accumulators, all model/loss/optimizer/scheduler/scaler states,
  Python/NumPy/Torch RNG, completed history, early-stopping state and checkpoint lineage. Resume
  no longer restarts an incomplete epoch from batch zero.
- Added `notebooks/dgx_gold_full_training.ipynb` and
  `docs/DGX_FULL_TRAINING_RUNBOOK.md`. They use immutable Hugging Face dataset revisions,
  persistent DGX storage, automatic same-run resume, per-epoch and cross-model CSVs, source-aware
  validation and optional explicit artifact upload.
- Added a causal Gold v2.8 candidate config for Qwen2.5-VL-3B. Its full run remains blocked until
  that backbone completes its own smoke and controlled mini. Dual-encoder, InternVL, ablation and
  baseline entries remain honestly blocked because their implementations are incomplete.

## 2026-08-03 - AIUB local-Kaggle full-run source added
- Extended the DGX full-training notebook with an explicit `local` data-source mode for the
  existing AIUB checkout and Kaggle-downloaded original/supplement folders. Local mode no longer
  requires Hugging Face dataset placeholders or `HF_TOKEN`, while immutable Hugging Face mode
  remains available.
- The notebook recursively resolves exactly one extracted original and supplement root, reports
  ZIP archives when extraction is incomplete, records the resolved local source in the immutable
  run contract, and reports but never opens a locally present locked-test JSON.
- The AIUB defaults use `/home/aiub/kiyas/webagent` for code and
  `/home/aiub/kiyas/webagent_full` for persistent data, checkpoints, CSVs and reports.

## 2026-08-03 - DGX Spark (GB10) runtime installed and smoke-verified

- Hardware confirmed on the AIUB box: NVIDIA **GB10, sm_121, 130.7 GB unified memory, bf16
  supported**, driver 580.159.03 / CUDA 13.0, aarch64 Ubuntu 24.04, 20 cores, 121 GB RAM,
  3.4 TB free on `/`. This is NOT the T4 the configs were tuned for.
- Local data verified in place: `/home/aiub/kiyas/webagent_full/data/original/final_data_set_40k`
  (24 GB, 29,992 image dirs) and `.../supplement/web_gold_40k_retry_abort_supplement_v2_kaggle`
  (408 MB). Raw row counts read directly: 23,499 + 608 train, 7,861 val, 194 supplement val.
- Ran the notebook's own cell-5 gates as standalone scripts. Both `PASS`:
  `validate_retry_abort_supplement.py` (1,604 unique images, zero train/val overlap on
  task/trajectory/session/site/exact-image-pair) and `audit_retry_abort_multisource.py`
  (`primary_training_rows=24107`, `primary_validation_rows=7861`,
  `supplement_validation_rows_available_separately=194`, `test_rows_read=0`).
  Reports written to `/home/aiub/kiyas/webagent_full/preflight/`.

### Installed runtime (venv `/home/aiub/kiyas/webagent/.venv`, Python 3.12.3)
- torch 2.13.0+cu130, torchvision 0.28.0+cu130 (from `https://download.pytorch.org/whl/cu130`,
  aarch64 wheels). **Default PyPI has no CUDA-13 aarch64 torch — the `--index-url` is required.**
- bitsandbytes 0.50.0, transformers 4.57.6, peft 0.20.0, accelerate 1.14.0,
  scikit-learn 1.9.0, pandas 2.3.3, numpy 2.4.4, scipy 1.18.0, pillow 12.2.0, PyYAML 6.0.3.
- GPU-tested, not just imported: bf16 + fp16 matmul; bnb NF4 quantize/dequantize round-trip
  (rel-err 0.091) and `Linear4bit` forward on sm_121. `torch.cuda.get_arch_list()` ends at
  sm_120 but sm_121 runs fine (same family).

### GOTCHA - `python3.12-dev` is required on a fresh DGX box
- torch 2.13 routes Qwen2-VL's RoPE through `torch._native.ops.bmm_outer_product.triton_impl`.
  Triton JIT-compiles a CUDA shim with gcc; without Python headers this dies with
  `fatal error: Python.h: No such file or directory`. There is **no eager fallback** -
  `eager_router` calls `_dispatch(..., swallow_cond_exceptions=False)` and re-raises.
- Fix: `sudo apt-get install -y python3.12-dev`. Verified afterwards by JIT-compiling and
  running a real Triton kernel (triton 3.7.1, correct result).
- Triton `@jit` functions must live in a real `.py` file; `python -c` fails with
  "@jit functions should be defined in a Python file". Test from a file, not a heredoc.

### Smoke result (`run_gold.py --stage smoke`, config v2.8) - PASS
- Exit 0, top-level `"status": "PASS"`, `test_rows_read: 0`, 16 rows, forward batch 4,
  594 spatial tokens/row, **peak GPU 5.95 GB of 130.7 GB**.
- All 11 loss terms active and finite (total 1.623). All probe gradient norms nonzero,
  including grounding_attention 0.540 and bbox 0.499.
- The nested `"bbox_geometry": {"status": "FAIL"}` is **expected and not a regression**:
  `audit_bbox_geometry` (`src/web_agent/data/bbox_audit.py:167`) returns FAIL if ANY invalid
  box exists. Probe had 6 bbox rows / 4 valid / 2 invalid / 2 maskable / **0 fatal**. Only
  `fatal_invalid_bbox_rows` blocks (raises at `bbox_audit.py:201`). Same masking behavior
  already accepted on 2026-07-20 and 2026-07-27. Do not re-investigate this.

### Notebook review findings (NOT changed - they alter the registered v2.8 protocol)
- **Bootstrap gap:** cell 2 does `import torch` but cell 3 is what installs deps, so the
  notebook cannot bootstrap a bare machine. Cell 3's `requirements` list also omits
  torch/torchvision entirely. Moot now that the venv is pre-built; cell 3's pip is a
  verified no-op that does not touch torch (dry-run checked).
- **Still T4-sized:** `backbone.dtype: float16`, `optim.mixed_precision: fp16`,
  `batch_size: 4`, `grad_accum: 8`, `max_pixels: 448^2`, `NUM_WORKERS: 8` of 20 cores.
  GB10 supports bf16 and the run uses 4.5% of VRAM. Left untouched because the v2.8 gate
  thresholds were measured under exactly these settings; changing them invalidates
  comparison with the accepted epoch-3 evidence. This is a scientific decision for the owner.
- Only one Jupyter kernel is registered and it is the venv. `split_test.json` is present
  locally; the notebook correctly reports it and never opens it.

### NEXT
- Owner runs `notebooks/dgx_gold_full_training.ipynb` themselves with no config-cell edits.
  Model is already cached (4.2 GB) under `/home/aiub/kiyas/webagent_full/hf_cache`.
- Smoke emits no per-step timing; epoch ETA will appear in the trainer's per-step log.

## 2026-08-04 - DGX full-run runtime correction prepared

- The first lab full-run attempt correctly resolved all 24,107 training rows and started
  Qwen2-VL-2B, but epoch 0 step 50/754 took 74.4 minutes and reported 1,047.9 minutes
  remaining. At that observed rate, one epoch would take about 18.7 hours before the
  additional validation pass.
- Static merged-config inspection corrected an earlier progress-note mistake: generic Gold
  v2.8 inherits the v2.6 bbox-diagnostic override (`min_pixels: 100352`,
  `max_pixels: 501760`), not the accepted mini's 448-square maximum. The full notebook did
  not override those inherited values, so the first attempt was both unnecessarily slow and
  not pixel-profile-equivalent to the accepted v2.8 mini.
- Added `configs/backbones/qwen2vl_2b_gold_v2_8_dgx.yaml`. It restores the accepted mini
  pixel bounds (50,176-200,704), uses physical batch 16 with accumulation 2 to preserve
  effective batch 32, caps the run at 10 epochs with the existing early-stopping rule, and
  saves `last.ckpt` every 50 optimizer steps.
- Updated `notebooks/dgx_gold_full_training.ipynb` to use a new
  `qwen2vl_2b_gold_v2_8_dgx` run directory, freeze the complete execution profile in the run
  contract, repeat the pixel bounds on the CLI, and run a fail-closed 16-row profile smoke
  before full training. The earlier high-resolution run and its artifacts are not modified
  or eligible for automatic resume into this profile.
- Local verification is configuration/static only because this Windows environment has no
  CUDA runtime: 24 focused tests pass, the merged DGX profile is exactly
  50,176-200,704 / batch 16 / accumulation 2 / checkpoint 50, the notebook has zero saved
  outputs, and every code cell parses. The DGX smoke remains the required hardware proof
  before the long run begins.

## 2026-09-01 - DGX full run (qwen2vl_2b_gold_v2_8_dgx, seed 42) completed - PASSED

- The full 10-epoch run on the AIUB DGX (24,107 train rows, 7,861 val rows, 0 test rows read)
  finished and passed: `FULL CANDIDATE PASSED`
  (`webagent_comparison/outputs/model_comparison/qwen2vl_2b_gold_v2_8_dgx/seed_42/full/report.json`).
- Selected epoch 6 by `outcome_mcc` (all-gates-then-outcome_mcc rule): outcome_mcc 0.6242,
  failure_macro_f1 0.8094. failtype_macro_f1 peaks at epoch 7 (0.5713).
- Copied the lightweight evidence (diagnostics.json, report.json, source_validation.csv,
  epoch_metrics.csv — ~526 KB total) into
  `results/qwen2vl_2b_gold_v2_8_dgx/seed_42/full/` and pushed to `origin/Code`, following the
  existing results/ convention (small CSV/JSON evidence tracked in git; checkpoints are not —
  see `.gitignore`).
- Checkpoints (11 files, ~278 MB each, ~3 GB total) live only on the DGX box at
  `/home/aiub/kiyas/webagent_comparison/outputs/model_comparison/qwen2vl_2b_gold_v2_8_dgx/seed_42/full/checkpoints/`.
  They are gitignored (`*.ckpt`) and exceed GitHub's 100 MB per-file push limit anyway — they
  are NOT in this push. Pull them to another machine via `scp`/`rsync` or an external store
  (Kaggle/HF dataset, cloud drive) if needed, not git.
- `webagent_comparison/` and `webagent_full/` (the DGX data/checkpoint working directories,
  7.2 GB and 28 GB respectively, including `hf_cache/`) are plain directories, not git repos,
  and are not intended to be pushed as-is.
- Wrote `docs/QWEN2VL_2B_GOLD_V2_8_DGX_SEED42_FULL_RESULTS.md`: full analysis of this run —
  per-head metrics vs majority baselines, all 8 quality gates (PASS), per-epoch trend table,
  vs-v14 comparison, the 194-row retry/abort supplement held-out check, and honest caveats
  (21.8% invalid bbox rows masked from bbox loss/eval, weak bbox IoU/action macro-F1, rising
  outcome_ece with training, recovery-strategy head degrading after epoch 1). Headline:
  outcome_mcc 0.6242 at epoch 6, clear improvement over v14 on every gated metric, but no
  locked-test number yet and only one seed/backbone so far.
## 2026-08-31 - Table 2 engineering runtime implemented and hardened

- Implemented the additive E0-E3 runtime/evaluation architecture, strict causal
  records, frozen feature switches, bounded recovery, train-only immutable memory,
  paired-block scheduling, sealed verification, artifact validation, statistics,
  and deterministic browser/recovery fixtures. Training configurations,
  checkpoints, and DGX notebooks remain outside this implementation change.
- Removed an ambiguous legacy-document presentation: the old “12.1” and “12.2”
  Decision Combiner subheadings are now Workflow A (normal step) and Workflow B
  (recovery trigger). They were never paper tables. The only headline table in
  scope is paper Table 2, comparing E0-E3.
- Final adversarial hardening binds recovery targets to the exact current
  observation/task/goal, validates normal and recovery `SELECT` candidates against
  observable controls, freezes `SCROLL` parameters, validates probability
  contracts, and redacts direct/nested URL credentials and session tokens.
- Historical verification snapshot (superseded by the 2026-09-04 entry): the
  then-current Table 2 suite passed `394/394`. Fresh deterministic
  `success-chain`, `failure-memory`, and 15-scenario × E0-E3 `recovery-60` smokes
  all pass and remain labelled `ENGINEERING_SMOKE_ONLY`; paper Table 2 remains
  `N/R`. The whole repository reports `515 passed / 4 known pre-existing failures`
  plus two warnings. The unchanged failures are two legacy notebook literal checks,
  one preserved executed-notebook hygiene check, and one legacy manually-constructed
  model-fixture attribute check.
- The live 200-episode WebArena development pilot and its 60 recovery episodes have
  not run. They remain gated on the completed validation-only model handoff,
  unadapted E0 backbone, train-only memory/calibration evidence, genuine duplicate
  audit, version-pinned WebArena/services/evaluator/reset callbacks, live
  observation mapper, credentials, resolved 50-task export, and blinded-audit
  inputs. No optional browser dependencies were installed into the active DGX
  training environment.

### Final integrated verification update

- The final Table 2 source state adds immutable causal-history receipts; exact
  execution-result foreign-key replay; frozen RNG and recovery-trigger contracts;
  source-attested page-settle and action-safety bindings; hard episode/cleanup
  deadlines; durable hash-chained ledgers; independent aggregate recomputation;
  task-level E2-to-E3 harm statistics; draft/final export separation; and exact
  train-only memory-selection, calibration, quarantine, and provenance checks.
- `manual_rescue: forbidden` is now executable rather than only declarative.
  Production requires a frozen, source-attested exclusive-controller input audit.
  Hash-chained receipts cover reset, both sides of every adapter-level browser
  request, and terminal verification. Missing exclusivity, non-agent input,
  mismatched action/observation/step counts, mutation, missing coverage, or receipt
  tampering fails fatally and cannot authorize an infrastructure rerun.
- Historical verification snapshot (superseded by the 2026-09-04 entry):
  **461/461 Table 2 tests passed** in that earlier tree.
  Fresh `success-chain`, `failure-memory`, and `recovery-60` smokes all pass; the
  recovery smoke contains exactly **15 scenarios x E0-E3 = 60 episodes**. Every
  smoke remains `ENGINEERING_SMOKE_ONLY`, and the paper Table 2 remains `N/R`.
- That earlier tree reported **582 passed / 4 known pre-existing failures / 2
  warnings**. The unchanged failures are the v2.3 and v2.5 legacy Kaggle notebook
  literal checks, the preserved executed v2.7-resume notebook hygiene check, and a
  legacy test that bypasses `WebAgentModel.__init__` and therefore omits two
  required bbox flags. Normal initialized model behavior is unaffected. Existing
  training notebooks/tests were not rewritten to mask these baseline issues.
- Repository hygiene now ignores `.env.*` (except explicit example/template
  files), private inputs, raw capture trees, browser profiles, credentials, traces,
  videos, screenshots, locked mounts, indexes, embeddings, artifacts, and generated
  Table 2 results. No Table 2 secret, locked task, campaign artifact, or generated
  result is present. Pre-existing training-notebook image outputs remain legacy
  training evidence and must be reviewed/redacted separately before a public
  repository release; they are not Table 2/WebArena evidence.
- The live 260-episode engineering pilot still cannot be run from this workspace:
  the selected-checkpoint handoff, unadapted E0 backbone, verified train-only memory
  and duplicate audit, resolved WebArena tasks, version/source-attested live
  environment and evaluator callbacks, services/credentials, and blinded-audit
  inputs are external prerequisites. The working tree must also be reviewed and
  committed before the production freeze guard can attest a clean source state.

## 2026-09-02 - Checkpoints now pushed to origin/Code via Git LFS (reverses the 2026-09-01 decision)

- **This reverses the "checkpoints are NOT pushed" decision recorded in the 2026-09-01 entry
  above.** On explicit instruction, the `webagent_comparison/` run directory was committed to
  the repo and pushed to `origin/Code` (commit `12b6c3e`). The 2026-09-01 notes stating the
  checkpoints "are NOT in this push" and that `webagent_comparison/` is "not intended to be
  pushed as-is" are superseded for this run.
- Scope pushed: all 21 non-cache files (3.0 GB) — 11 checkpoints (~278 MB each, epochs 0-9 +
  `last.ckpt`), the four lightweight `full/` evidence files, `run_contract.json(.bak)`,
  `model_compatibility_report.json`, both `preflight/` audits, and `environment.json`. They
  live at `webagent_comparison/` in the repo, mirroring the DGX directory layout.
- `hf_cache/` (4.2 GB, the Qwen2-VL-2B HuggingFace download cache) is deliberately NOT pushed —
  it is re-downloadable from HuggingFace and would have tripled the LFS footprint for no
  reproducibility gain.
- Mechanics: the 100 MB per-file GitHub limit is cleared by Git LFS. `.gitattributes` tracks
  `webagent_comparison/**/*.ckpt`; `.gitignore` gained a trailing `!/webagent_comparison/**/*.ckpt`
  negation (it must stay *after* the repo-wide `*.ckpt` rule to take effect). The repo-wide
  convention is otherwise unchanged: checkpoints elsewhere remain gitignored, and `results/`
  still carries only the small CSV/JSON evidence.
- Uploaded 3.2 GB of LFS objects. **This exceeds GitHub's 1 GB free LFS tier** — the account
  needs a paid LFS data pack, or future pushes and clones will fail on quota. Anyone cloning
  needs `git lfs` installed, or the `.ckpt` files arrive as pointer stubs; `git lfs pull`
  fetches the real weights.
- `git-lfs` was not installed on the DGX box and there is no passwordless sudo, so the v3.5.1
  linux-arm64 standalone binary was installed to `~/.local/bin/git-lfs` (note: the box is
  aarch64, not x86-64).
