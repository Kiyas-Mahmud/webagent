> **Ready for revised replication; not yet executed.** See [TABLE2_FULL_PATH_AUDIT_AND_READINESS.md](TABLE2_FULL_PATH_AUDIT_AND_READINESS.md). The original results below remain unchanged.

> Latest interface corrections and four-task development check: [TABLE2_CAUSAL_RECOVERY_INTERFACE_REPORT.md](TABLE2_CAUSAL_RECOVERY_INTERFACE_REPORT.md). E0: 1/4, E1: 0/4, E2: 2/4, E3: 2/4; development results, not replacement final Table 2 evidence.

> Latest implementation audit: [TABLE2_MEMORY_ADMISSION_CORRECTION_REPORT.md](TABLE2_MEMORY_ADMISSION_CORRECTION_REPORT.md). E3 now completes the button development task after memory abstention; E1 forward parity passes but E1 and text entry still fail.

> Latest no-retraining interface fix and live E2 success: [TABLE2_NAMED_TARGET_INTERFACE_REPORT.md](TABLE2_NAMED_TARGET_INTERFACE_REPORT.md). E3 memory benefit and text-entry success remain unresolved; these are development results.

> Subsequent interface corrections and development results: [TABLE2_INTERFACE_CORRECTION_REPORT.md](TABLE2_INTERFACE_CORRECTION_REPORT.md). The original 24-episode results below are preserved.

# Revised Table 2: BrowserGym + MiniWoB results

Completed 2026-09-10. All 24 planned episodes completed with valid runtime summaries and no infrastructure/runtime errors. No overlap exclusions or replacement tasks. All systems completed 0/6 tasks; neither recovery nor memory increased completion in this run.

| System | Tasks completed | Rate | Executed normal actions | Executed recovery actions | Memory queries | Memory interventions |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 0/6 | 0.0% | 0 | 0 | 0 | 0 |
| E1 | 0/6 | 0.0% | 0 | 0 | 0 | 0 |
| E2 | 0/6 | 0.0% | 0 | 0 | 0 | 0 |
| E3 | 0/6 | 0.0% | 0 | 6 | 12 | 12 |

## Paired comparisons

| Comparison | Paired tasks | Completion difference | Improved / worsened | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|
| E2 minus E1 | 6 | 0.0 percentage points | 0 / 0 | 1.0 | 1.0 |
| E3 minus E2 | 6 | 0.0 percentage points | 0 / 0 | 1.0 | 1.0 |

No discordant completion pairs were observed. These small-sample null results do not demonstrate equivalence or prove recovery/memory ineffective in general.

## What happened

- E0 ended on parser rejection in all six tasks.
- E1 reached its 30-request budget with rejected parameter resolution; no normal action executed.
- E2 diagnosed failures and attempted recovery, but target-validation or parser failures rejected all recovery plans before browser execution.
- E3 changed recovery strategy through frozen memory, executed six recovery actions and received six post-recovery assessments; none led to task completion.
- The dominant limitation is action generation/parameter/target validation. This run does not establish the effectiveness of successfully grounded E2 recovery. No model output or coordinate was manually corrected.

## Frozen protocol

- Six held-out development-excluded families: click-link, click-option, click-checkboxes, enter-password, login-user, focus-text.
- One paired reset per family, four systems, PC-01 epoch 6 / model seed 42. Exact derived reset seeds are saved in `evaluation/plan.json` and each `task-binding.json`.
- Existing Qwen snapshot/checkpoint, BrowserGym core/miniwob 0.14.3, Playwright 1.44.0; no retraining, package changes or generation-setting changes.
- 30 executor requests; two recovery attempts per incident, four per episode; 102 model calls; 600-second monotonic runtime budget.
- Success requires positive environment reward with task termination. Rejection and budget exhaustion count as noncompletion.
- P4 uses 1,974 frozen train-label entries, 768-dimensional PC-01 embeddings, cosine top-3 and threshold 0.7371385097503662. Label agreement is the calibration proxy; it is not independently verified final-task success.
- Overlap checking compares evaluation task IDs and normalized/trigram goals against prepared training-memory entries. No overlapping block was found. This is not a claim of exhaustive semantic deduplication against all base-model pretraining.
- Exact discordant-pair test and Holm correction across E1→E2 and E2→E3, specified before evaluation. Six task instances are a small revised study, not a broad benchmark estimate.

## Validation and preserved evidence

- Matched development: 16 episodes across the four previously designated families; four executed recovery actions/assessments and eight E3 queries/interventions; audit PASS.
- Final audit: matched reset screenshots, matched E1/E2/E3 first policy outputs, event-log hash chains, outcome reconciliation, replayed memory retrieval, causal action/observation bindings, seed/budget/source/store hashes: PASS.
- Event logs redact page text. Causal input canonical validation ran inside EpisodeRunner; no claim of reproducing raw model tensors from redacted logs.
- Focused runtime/contract/recovery/memory tests: 45 passed; separate recovery-memory contract regression: 1 passed.
- Wider regression: 1,413 passed and 65 broker-startup failures. A reproduced failure rejects repository-local `.venv` module `_distutils_hack` as outside the legacy broker source closure. Full initial collection also lacked `cryptography` for `test_deployment_authority.py`; that module was omitted in the wider executable run. These checks are not reported as a fully passing suite.
- A browser-only positive-reward plumbing test passed separately and contributes no model-evaluation episodes.
- Earlier development implementation failures remain in their original directories. Fixed policy identity mismatch, repeated-memory decision identity reuse, and missing canonical recovery-memory transition records before freezing this final run.
- Existing notebook changes and notebook kernel were preserved; no training jobs were stopped.

## Files

- Frozen plan: `/home/aiub/kiyas/table2-evidence/miniwob-revised-evaluation-v1/evaluation/plan.json`
- Paired analysis: `/home/aiub/kiyas/table2-evidence/miniwob-revised-evaluation-v1/evaluation/analysis.json`
- CSV: `/home/aiub/kiyas/table2-evidence/miniwob-revised-evaluation-v1/evaluation/table2.csv`
- Episode evidence audit: `/home/aiub/kiyas/table2-evidence/miniwob-revised-evaluation-v1/evaluation/evidence-audit.json`
- Completion receipt: `/home/aiub/kiyas/table2-evidence/miniwob-revised-evaluation-v1/evaluation/completion-audit.json`
- Test logs: `/home/aiub/kiyas/table2-evidence/miniwob-revised-evaluation-v1/runtime-tests.log`, `table2-available-regression.log`, `broker-child-stderr.log`.

The revised MiniWoB evaluation is complete. Historical WebArena paper registration/Table 2 claims remain N/R; these results must be presented with the revised benchmark and training-label memory description.
