> Latest interface corrections and four-task development check: [TABLE2_CAUSAL_RECOVERY_INTERFACE_REPORT.md](TABLE2_CAUSAL_RECOVERY_INTERFACE_REPORT.md). E0: 1/4, E1: 0/4, E2: 2/4, E3: 2/4; development results, not replacement final Table 2 evidence.

> Latest implementation audit: [TABLE2_MEMORY_ADMISSION_CORRECTION_REPORT.md](TABLE2_MEMORY_ADMISSION_CORRECTION_REPORT.md). E3 now completes the button development task after memory abstention; E1 forward parity passes but E1 and text entry still fail.

> Latest no-retraining interface fix and live E2 success: [TABLE2_NAMED_TARGET_INTERFACE_REPORT.md](TABLE2_NAMED_TARGET_INTERFACE_REPORT.md). E3 memory benefit and text-entry success remain unresolved; these are development results.

> Subsequent interface corrections and development results: [TABLE2_INTERFACE_CORRECTION_REPORT.md](TABLE2_INTERFACE_CORRECTION_REPORT.md). The original 24-episode results below are preserved.

# Table 2 session completed — 2026-09-10

The requested work is complete: saved P4 verified, full matched development
checked, and all 24 revised BrowserGym + MiniWoB evaluation episodes executed
and audited. All four systems scored 0/6; both paired differences are zero.

Read [TABLE2_MINIWOB_EVALUATION_RESULTS.md](TABLE2_MINIWOB_EVALUATION_RESULTS.md)
for results, failure causes and evidence. No evaluation is queued or running.
Do not restart the historical coordinator or repeat the completed evaluation.

The historical instructions below are retained for provenance, not as a pending todo list.

---

# Table 2: resume next lab session

The user requested finishing P4 memory only before closing the lab on 2026-09-09.
BrowserGym + MiniWoB remains the chosen benchmark. No WebArena deployment or
another dataset review is required. Preserve the existing notebook edits.

## Before starting browser work

Read `TABLE2_MINIWOB_ACTIVE_PLAN.md` and the active section of
`TABLE2_REMAINING_EXECUTION_CHECKLIST.md`. Verify the P4 completion receipt at
`/home/aiub/kiyas/table2-evidence/p4-local-embeddings-v1/verification.json`
and store manifest; do not rebuild completed embeddings.

Inspect current processes and the existing run directories before resuming.
The coordinator was deliberately stopped while waiting for embeddings, not
because the model job failed. Its status is in
`/home/aiub/kiyas/table2-evidence/miniwob-revised-evaluation-v1/execution-status.json`.
Do not rely on its hard-coded old embedding PID after a restart.

## Next task: matched development

Use the existing `miniwob_campaign.py` and `miniwob_campaign_browser.py` in
`/home/aiub/kiyas/table2-evidence/miniwob-feasibility/`, the existing model/browser
environments, checkpoint and frozen memory store. Run E0–E3 on the development
allocation before touching the six prospective evaluation task families.

Verify matched reset screenshots and E1/E2/E3 initial policy outputs; inspect
actual execution, diagnosis, recovery attempts and assessments, E3 retrieval and
intervention, causal input bindings, and browser outcome logs. Preserve invalid
predictions and failed recoveries without manual action corrections. A retrieval
query alone does not prove executed recovery or memory intervention.

Inspect the E3 transition binding for repeated failed recovery: the adapter
currently captures normal transition assessments; any subsequent memory query
must refer to the exact latest failed action and observations, never stale input.
Resolve any implementation defect during development, preserving failed runs.

The coordinator now pauses after its initial development checks for a separate
`development/completion-audit.json` with `ready_for_evaluation: true`.
Write that receipt only after inspecting evidence against the full requirements;
do not fabricate it simply to unblock execution.

## Following task: revised evaluation

Freeze the final task/seed/budget/model/prompt/store/source bindings and analysis
before evaluation. The prospective allocation is in
`/home/aiub/kiyas/table2-evidence/miniwob-revised-evaluation-v1/prospective-plan.json`:
six unseen task families, four systems, 24 planned episodes. Overlap blocks are
excluded without substitution. Treat the small task count as a reporting limit.

Report paired E1→E2 and E2→E3 completion differences, all failures and actual
executed-recovery/memory counts. Training-label memory is not independently
verified recovery success. Paper Table 2 remains N/R until valid revised
execution and its completion audit exist.
