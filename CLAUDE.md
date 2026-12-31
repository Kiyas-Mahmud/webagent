# CLAUDE.md

**ALWAYS read `project_progress.md` (repo root) FIRST — before planning or writing any code.** It is the live build log: what's done, decisions, current state, gotchas. Update it after every task.

Then read `docs/AGENT.md` — the entry point with all context and operating rules. Follow it.

For Table 2 runtime, post-training handoff, recovery budgets, memory timing,
and browser evaluation, read
`docs/TABLE2_END_TO_END_RUNTIME_AND_POST_TRAINING_PLAN.md` next. It is the
canonical authority for that workstream and supersedes conflicting legacy
runtime statements in the general architecture/progress documents. Those
older documents remain authoritative only for unaffected offline training
history and architecture context.

All design docs live in `docs/`: `AGENT.md`, `PROJECT_SPECIFICATION.md`, `ARCHITECTURE_DESIGN.md`, `MODEL_TRAINING_PLAN.md`, `IMPLEMENTATION_PLAN.md`.

**SeeAct PC** (folder `/home/student/kiyas/webagent-webfarm-v4`): a teammate says only "pull", "run", "push", "status" or "stop"; follow `docs/SEEACT_PC_GUIDE.md` (`scripts/seeact_pc.sh`) and nothing else.

In the folder `webagent-webfarm-v4` (branch `table2/webfarm-v4`): requests to test, start, check, stop or report v4 follow `docs/V4_TEST_GUIDE.md` (`scripts/v4_dev.sh`). In `webagent-lab-handoff`: a live comparison is running on the lab PC. When someone asks to start, continue, stop or check the run, or to push the daily report, follow `docs/DAILY_RUN_GUIDE.md` (`scripts/lab.sh start|stop|status|report`) and nothing else; do not edit the frozen source files.

**IMPORTANT, "push koro" rule:** when Kiyas or a teammate asks to push (the report, the logs or just "push koro"), follow `docs/PUSH_RULE.md` completely: report, note, full logs, code. Kiyas solves problems from another place and sees only what is on GitHub.
