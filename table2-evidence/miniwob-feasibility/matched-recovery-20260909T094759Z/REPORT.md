# Live EpisodeRunner diagnosis/recovery diagnostic

Actual live MiniWoB sessions, frozen PC-01 and registered hybrid parameter provider, same task/reset and budgets for E1/E2. First pre-action probabilities, action, bbox, confidence, and hints match exactly; initial screenshots match exactly. Matched model seed42 uses the runtime stage-derived reset seed, converted modulo 2**32 for MiniWoB. This differs from the earlier direct seed42 screenshot probe; it was fixed before these episodes. Goal: Click on the "next" button.

E1: three rejected normal requests, then loop termination. E2: one rejected normal request, one failure incident, real PC-01 post-action diagnosis, and two rejected recovery plans, then recovery-budget exhaustion. No browser action executed in either system, and no task reward was measured.

PC-01 failure probability 0.99997568; predicted failure type PERCEPTION_ERROR; needs-recovery probability 0.52230489; chosen recovery strategy REPLAN (0.64172465). These are model outputs, not verified ground-truth diagnosis. Both recovery plans were rejected with: REPLAN requires a frozen-provider planned action. No recovery transition or post-recovery assessment occurred because no recovery action executed.

The diagnostic used the existing EpisodeRunner, Executor, causal history, ObservationBuilder, DecisionCombiner and RecoveryController. It deliberately exposes the missing concrete REPLAN/ALTERNATIVE_TARGET planner instead of synthesizing a successful action. The adapter runs browser operations in a separate process to preserve the existing model/browser environments. Its basic terminal bit separation is not the registered source-attested/sealed WebArena deployment.

Scope: LIVE_EPISODE_RUNNER_DIAGNOSTIC_INCOMPLETE_PLANNER. The default non-campaign runner summaries contain valid_for_primary=true; that internal accounting field DOES NOT establish campaign/paper eligibility. This package is explicitly ineligible for pilot/paper scoring. No E3, no frozen memory, no calibrated benchmark revision. Table 2 N/R.

Next: specify and bind the frozen recovery-action planner that converts REPLAN/ALTERNATIVE_TARGET into a validated concrete action using causal inputs, then rerun this bounded diagnostic. Do not change PC-01, substitute a scripted target, or claim recovery benefit from the current result. This is a missing runtime component, not a failed learned recovery action.
