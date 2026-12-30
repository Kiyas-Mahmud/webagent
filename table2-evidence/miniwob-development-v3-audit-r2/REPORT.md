# MiniWoB development — PASS

Prespecified resets within 4 previously observed families; seed-42 checkpoint; train-label memory

| System | Completed / eligible | Executed normal | Executed recovery | Memory queries | Context exposure |
|---|---:|---:|---:|---:|---:|
| E0 | 1/4 | 2 | 0 | 0 | 0 |
| E1 | 0/4 | 0 | 0 | 0 | 0 |
| E2 | 2/4 | 0 | 3 | 0 | 0 |
| E3 | 2/4 | 0 | 3 | 5 | 5 |

Paired contrasts (right minus left):

- E2 minus E1: difference 0.5; 95% interval [0.5, 0.5]; improved/worsened 2/0; exact p=0.5, Holm p=1.0. IMPROVEMENT_NOT_DEMONSTRATED.
- E3 minus E2: difference 0.0; 95% interval [0.0, 0.0]; improved/worsened 0/0; exact p=1.0, Holm p=1.0. IMPROVEMENT_NOT_DEMONSTRATED.

Failure stages: {'parameter_resolution': 4}.
Memory material is training-label-backed; missing corrective values/reflections remain null.
These six evaluation families were previously observed. One checkpoint does not estimate training-seed uncertainty.
Engineering/context audit PASS does not establish a completion benefit. E0 and E1 use different action-generation interfaces.
P2/P3 remain shared capabilities; the paired contrasts do not independently estimate all four pillar effects.
Stratified paired bootstrap for the fixed families; small or constant samples can produce degenerate intervals.
