# Hybrid-agent TODO — execute in order

Date: 2026-09-13. **6/7 tasks complete; final protocol amendment approved and frozen.**
The [final selective-memory protocol](TABLE2_HYBRID_FINAL_PROTOCOL_V1.md) accepts
verified memory abstention as an outcome. The existing agent, prompts and memory
are unchanged. Thirty new reset blocks / 120 planned episodes are specified,
subject to the existing overlap exclusions. **Protocol scope is ready; execution
launch is pending:** next bind and check the thin H final launcher and run plan.
The current H launchers remain development-only. No evaluation is running.

Latest live v2 remains H0/H1/H2/H3 each 2/6, with six H3 queries and zero admitted
examples. The [eight-call diagnosis](TABLE2_HYBRID_PLANNER_PROBE_V1.md) established
no planning solution; neither probe prompt is adopted. Historical full-path
coverage/readiness receipts remain unchanged. Better performance is not assumed.
See [v2 live results and readiness](TABLE2_HYBRID_DEVELOPMENT_V2.md).
See [v2 corrections and run command](TABLE2_HYBRID_INTERFACE_V2.md).
See [Task 6 results and readiness](TABLE2_HYBRID_DEVELOPMENT_V1.md).
Follow [the implementation specification](TABLE2_HYBRID_AGENT_IMPLEMENTATION_PLAN.md).
Use H0–H3 identities. Preserve E0–E3 and all completed studies.

## 1. Establish the baseline and freeze the development scope

- [x] Inspect current branch/worktree and active CPU/GPU/browser jobs.
- [x] Record source baseline and notebook hash; preserve unrelated edits.
- [x] Verify existing checkpoint, pinned base, processor and memory manifests.
- [x] Read v6 execution code and regression evidence; reuse the hit-test fix.
- [x] Record H0–H3 definitions and primary/secondary contrasts.
- [x] Confirm the six proposed development families and existing overlap rules;
      freeze eligibility and reset IDs before any model outcomes.

Completed evidence: [Task 1 preflight report](TABLE2_HYBRID_PREFLIGHT.md).
All six families eligible; 24 episodes planned. Twelve reset-only probes passed;
zero model calls, executor actions or memory writes.

Done when: the candidate has a concrete identity, input manifest and protected baseline.

## 2. Build the hybrid normal-action adapter

- [x] Add the versioned, detached trained-advice projection.
- [x] Preserve exact six-class probabilities, argmax, box and confidence.
- [x] Use one shared base-generator interface and normal-action prompt.
- [x] Give H0 no trained advice; supply it only in H1/H2/H3.
- [x] Include current observation/controls, completed actions and last rejection.
- [x] Preserve one four-field response and exact model-issued values.
- [x] Reuse current-control resolution and v6 execution-time validation.
- [x] Log trained advice, raw proposal, resolved target and executed action separately.
- [x] Charge every inference/generation/fallback to the model-call budget.

Completed evidence: [Task 2 adapter report](TABLE2_HYBRID_ACTION_ADAPTER.md).
152 focused tests passed; all six actions executed in a real-browser fixture
with scripted callbacks and zero actual model inference. The adapter/context API
and separate execution receipts are verified; H-runner wiring was completed in Task 5.

Done when: a model-selected current control executes without action substitution,
and trained advice is available through a real, auditable decision path.

## 3. Complete bounded recovery and continuation

- [x] Keep learned diagnosis, strategy and post-recovery assessment in H2/H3.
- [x] Implement the specification's continuation table behind a default-off flag.
- [x] Record executed action, learned assessment and continuation reason separately.
- [x] Preserve exhausted/unresolved incidents; never label them resolved.
- [x] Prevent observation-ID changes or repeated failures from resetting budgets.
- [x] Allow normal acting after incident exhaustion when other stop rules permit.
- [x] Preserve ABORT, terminal/truncation, loop, timeout and total-budget stops.
- [x] Keep observable effects as evidence without inventing click-progress credit.

Completed evidence: [Task 3 continuation report](TABLE2_HYBRID_CONTINUATION.md).
20 controller tests and 108 compatibility checks passed. Scripted text and click
sequences exercised continuation after negative assessment. No model inference
or live evaluation ran; H system registration was subsequently completed in Task 5.

Done when: scripted text-entry and click-only sequences can continue under negative
assessment while all incident and episode limits remain enforced.

## 4. Connect H3 memory and verify H-system isolation

- [x] Preserve the complete H2 decision before H3 retrieval.
- [x] Reuse unchanged vectors, top three, threshold, material and applicability filter.
- [x] Leave missing corrective values/reflections null.
- [x] Verify empty admission preserves the complete H2 decision.
- [x] Verify H0/H1/H2 never query memory and every system performs zero memory writes.
- [x] Distinguish candidate retrieval, generation exposure, action change and benefit.

Completed evidence: [Task 4 memory report](TABLE2_HYBRID_MEMORY.md).
93 focused tests passed. Three saved-vector probes matched independent top-three
retrieval; all bound memory files remained unchanged. No model inference, new
embeddings or live evaluation ran. Full H-runner wiring was subsequently verified in Task 5.

Done when: frozen retrieval is reproducible and the only H2/H3 difference is the
specified memory intervention.

Historical v1 qualification: the store and fixture checks above remained valid, but live
generation also received differing bookkeeping fields before memory. Full
model-visible H2/H3 isolation was not established in v1. V2 corrected this:
all 44 actual H2/H3 proposal pairs match; all six memory queries abstained.

## 5. Add the thin runner and meaningful regression checks

- [x] Add H-profile configuration and launcher using existing environments/loaders.
- [x] Make system identities and analysis contrasts explicit in logs and reports.
- [x] Preserve old E-profile behavior and historical evidence replay.
- [x] Test trained-output parity and causal context boundaries.
- [x] Test all six actions, exact values, stale/occluded/overlapping targets.
- [x] Test negative assessment, click continuation, incident exhaustion and exact budgets.
- [x] Test advice/recovery/memory isolation, no writes and raw-reward scoring.
- [x] Run real-browser engineering fixtures; label them as zero-model-call fixtures.
- [x] Freeze a new engineering receipt for the exact tested source version.

Completed evidence: [Task 5 runner and engineering report](TABLE2_HYBRID_RUNNER.md).
330 selected tests passed. Real Chromium fixtures exercised all six actions and
32 controller requests with negative assessments; zero actual model inference.
Historical 120-episode replay passed with identical analysis. The H development
plan is prepared at `/home/aiub/kiyas/table2-evidence/miniwob-hybrid-dev-v1/plan.json`.

Done when: focused checks pass and remaining suite failures, if any, have explicit
causes and relevance assessed. Do not call the entire suite green if it is not.

## 6. Run one matched live development check

- [x] Freeze source, prompts, assets, installed dependencies, budgets and task/reset manifest.
- [x] Recheck active jobs before loading models.
- [x] Run H0–H3 on six families: 24 planned episodes, less whole-block exclusions.
- [x] Persist every episode/raw proposal immediately; preserve interruptions and failures.
- [x] Audit all identities, counters, advice, continuation and retrieval evidence.
- [x] Report H0/H1/H2/H3 completions, per-family failures and resource costs.
- [x] State whether model-chosen typing and click-only continuation actually occurred.
- [x] State whether H3 added completions; retain null or negative findings.
- [x] Stop this development cycle with an explicit readiness/limitation record.

Completed evidence: [Task 6 live results](TABLE2_HYBRID_DEVELOPMENT_V1.md).
Zero exclusions or infrastructure failures. Six executed clicks from 562 requests;
zero typing, recovery, continuation or memory queries. The saved PASS audit has
`live_path_verified: false`. A separate readiness record identifies the input
isolation defect; H3's lost completion cannot be attributed to memory.

Done when: the complete matched check and audit are saved, regardless of whether
the candidate improves performance. Do not launch repeated prompt trials to find a win.

## 7. Final evaluation and thesis delivery — after the development decision

- [x] Remove system IDs and latency-dependent provenance from model-visible
      context while preserving full audit bindings; test paired pre-memory equality.
- [x] Assess saved format failures under the declared v2 development contract;
      preserve exact actions/values and reject ambiguous or invalid proposals.
- [x] Pass v2 engineering checks and freeze a separate matched development plan.
- [x] Run and audit all 24 frozen v2 development episodes; retain every outcome.
- [x] Verify live recovery execution, assessment, bounded continuation and H3
      retrieval/fallback; report zero typing and zero memory-generation exposures.
- [x] Run the bounded eight-call planner diagnosis; preserve every response and
      report schema changes separately from useful actions or completions.
- [x] Amend the protocol to accept verified abstention; preserve historical
      full-path coverage=false and record the new scope decision separately.
- [x] Retain the audited v2 agent and its prompts; record the planner limitations.
- [x] Freeze 30 task/reset blocks, 120 planned episodes and scoring/analysis;
      retain all six previously specified evaluation families and overlap rules.
- [x] Check reset-seed collisions against archived study manifests and label
      previously observed families honestly; development families remain separate.
- [ ] Bind a thin H final launcher and execution plan to the amended protocol;
      test accepted abstention and rejection of broken retrieval/isolation,
      preserve old E/H development gates, and freeze producing-source evidence.
- [ ] Run the frozen final study once; preserve all outcomes and exclusions.
- [ ] Report primary H2−H1 and H3−H2 paired effects with uncertainty and Holm correction.
- [ ] Report secondary H1−H0 separately; do not equate advice exposure with benefit.
- [ ] Include valid-action rate, recoveries, memory exposure, calls and latency.
- [ ] Keep E-profile and H-profile results distinct in the manuscript.
- [ ] Support any external-superiority claim with a matched external baseline;
      otherwise limit claims to the systems actually compared.
- [ ] Archive code/evidence and update the handoff/checklist with actual results.

No retraining, package upgrade, new model or embedding regeneration is on this list.
