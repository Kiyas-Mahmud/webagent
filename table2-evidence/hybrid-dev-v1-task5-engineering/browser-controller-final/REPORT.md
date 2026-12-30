# MiniWoB development — PASS

SCRIPTED ENGINEERING ONLY; zero model inference

| System | Completed / eligible | Executed normal | Executed recovery | Memory queries | Context exposure |
|---|---:|---:|---:|---:|---:|
| H0 | 2/2 | 8 | 0 | 0 | 0 |
| H1 | 2/2 | 8 | 0 | 0 | 0 |
| H2 | 2/2 | 4 | 4 | 0 | 0 |
| H3 | 2/2 | 4 | 4 | 4 | 4 |

Paired contrasts (right minus left):

- H2 minus H1: difference 0.0; 95% interval [0.0, 0.0]; improved/worsened 0/0; exact p=1.0, Holm p=1.0. IMPROVEMENT_NOT_DEMONSTRATED.
- H3 minus H2: difference 0.0; 95% interval [0.0, 0.0]; improved/worsened 0/0; exact p=1.0, Holm p=1.0. IMPROVEMENT_NOT_DEMONSTRATED.
- Secondary H1 minus H0: difference 0.0; 95% interval [0.0, 0.0]; exact p=1.0 (outside primary Holm family).

Failure stages: {}.
Memory material is training-label-backed; missing corrective values/reflections remain null.
These six evaluation families were previously observed. One checkpoint does not estimate training-seed uncertainty.
Engineering/context audit PASS does not establish a completion benefit. H0–H3 share the frozen generator; H1–H3 add trained advice.
P2/P3 remain shared capabilities; the paired contrasts do not independently estimate all four pillar effects.
Stratified paired bootstrap for the fixed families; small or constant samples can produce degenerate intervals.
