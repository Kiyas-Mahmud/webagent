# Three-task PC-01 feasibility result

The predeclared test ran unchanged PC-01 epoch 6, model seed 42, on click-button, enter-text, and click-button-sequence at environment seed 42, with three attempts each. Scope is REACTIVE_SCREENSHOT_FEASIBILITY_ONLY. No retraining, parameter changes, recovery, memory, or locked-test access.

| Task | Attempts | Predicted action | Browser actions | Completion observed |
|---|---:|---|---:|---|
| click-button | 3 | NAVIGATE every time | 0 | No |
| enter-text | 3 | NAVIGATE every time | 0 | No |
| click-button-sequence | 3 | NAVIGATE every time | 0 | No |

All nine requests were rejected by both registered parameter-provider stages: missing URL hint, then explicit frozen unadapted-base rejection. All tasks stopped at the three-attempt budget. No browser reward was measured; null reward is not an evaluator-issued zero. Repeats within each unchanged task are correlated, not nine independent episodes. No action was repaired, substituted, or executed. The three first-step action distributions differ, but NAVIGATE is the maximum in each (31.15%, 30.63%, 32.93%).

Assessment: these MiniWoB tasks have not established usable PC-01 action execution, meaningful executed recovery, or train-only corrective-memory relevance. Do not expand to the paired evaluation on this evidence. Browser CLICK plumbing passed separately using a scripted target, so the immediate observed failure is action selection followed by parameter rejection, rather than an execution exception. The cause of the model choices remains undiagnosed; this small probe cannot establish a general model failure or attribute it to domain mismatch.

Next bounded task: inspect runtime input/label alignment with the training contract and screenshot preprocessing, without changing model settings or reading locked examples. Then decide whether further MiniWoB feasibility is justified. Benchmark revision and paired E0–E3 testing remain pending; all four pillars remain required. Table 2 remains N/R.

The scripts run a current-screenshot policy probe, not the complete EpisodeRunner/history/recovery protocol. No calibrated timing claims. The plan was written before running; all task attempts, predictions, request screenshots, reasons, and the model log are retained alongside this report. No task swaps or selective omission.
