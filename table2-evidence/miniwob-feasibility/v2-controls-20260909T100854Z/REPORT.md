# Final bounded E1/E2 development diagnostic

PC-01 epoch6 seed42, same registered budgets and stage-derived reset for E1/E2, frozen recovery prompt v2. The live adapter now uses the existing visible-control extractor and registered recovery-target evidence builder. First pre-action outputs and initial screenshots match between systems. No model, decoding or parser settings changed.

| System | Normal requests rejected | Recovery attempts | Recovery browser actions | Stop |
|---|---:|---:|---:|---|
| E1 | 30 | 0 | 0 | action budget |
| E2 | 1 | 2 | 0 | recovery budget |

E2 reaches real post-action PC-01 diagnosis and selects REPLAN. The frozen base planner produces valid CLICK JSON targeting Next button with bbox [0.18,0.45,0.26,0.51]. Both attempts are rejected by existing recovery-target validation: recovery action target is not visibly present in the current observation. This means the predicted semantic target fingerprint does not match the registered visible-control evidence; it does not mean the page has no button. No action is snapped to a DOM target, and the guard is not relaxed. No browser action, measured task reward or post-recovery assessment occurred.

Earlier engineering attempts are preserved: missing planner, invalid output schema, then missing adapter target evidence. They are not independent test trials and must not be pooled into a completion statistic. The current run ends this bounded probe; no further outcome-driven prompt tuning is planned.

Limitation: observation-specific target evidence participates in the current generic page-state loop fingerprint, so E1 stops at its action budget rather than the earlier screenshot-only loop stop. This adapter needs an outcome-blind loop/state audit before campaign use. All artifacts remain development diagnostics. The generic runner valid_for_primary field does not establish eligibility; this package explicitly sets eligible_for_pilot_or_paper=false. No registered sealed-evaluator/calibration assurance or E3 memory. Reused RNG namespace/episode IDs are intentional across separate development directories and must not be merged into a campaign.

What is complete: a real full-runner E1/E2 attempt with unchanged PC-01, causal diagnosis, actual planner calls, parameter resolution and target validation. What is not: executed recovery assessment, evidence of completion improvement, P4, a complete matched E0–E3 campaign, or final Table 2. Paper status N/R.

Runnable source copies, frozen prompt and hashes are in sources/. Canonical runtime logs and screenshots are in E1/ and E2/. P4 external-input audit is ../../p4-current-readiness.json; completion tracker is ../../TABLE2_COMPLETION_STATUS.md.
