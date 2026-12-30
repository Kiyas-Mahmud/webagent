# Task 1 mini comparison results

Status: **complete**. These are validation-pilot results.
No full-validation scores are substituted. Metrics use the displayed valid denominator.

## Table A — interaction assessment

| System | MCC | Balanced accuracy | Macro-F1 | Failure macro-F1 | All-case accuracy | Valid / eligible |
|---|---:|---:|---:|---:|---:|---:|
| browser_use | 0.0000 | 0.5000 | 0.2056 | 0.1248 | 0.2458 | 228 / 240 |
| agent_s2 | 0.0000 | 0.5000 | 0.1987 | 0.0993 | 0.2458 | 238 / 240 |
| webvoyager | 0.0000 | 0.5000 | 0.2000 | 0.1111 | 0.2292 | 220 / 240 |
| pc03 | 0.5583 | 0.8083 | 0.7678 | 0.5287 | 0.8042 | 240 / 240 |

## Table B — recovery assessment

| System | MCC | Balanced accuracy | Macro-F1 | Failure macro-F1 | All-case accuracy | Valid / eligible |
|---|---:|---:|---:|---:|---:|---:|
| browser_use | 0.0000 | 0.5000 | 0.3293 | N/R | 0.4583 | 112 / 120 |
| agent_s2 | 0.0000 | 0.5000 | 0.3333 | N/R | 0.5000 | 120 / 120 |
| webvoyager | 0.0000 | 0.5000 | 0.3354 | N/R | 0.4583 | 109 / 120 |
| pc03 | 0.8844 | 0.9417 | 0.9416 | N/R | 0.9417 | 120 / 120 |

Detailed JSON includes statuses, confusion matrices, calls, latency and paired task-group 95% intervals.
No confirmatory significance claim or live browser-completion claim is made.
