# PC-01 epoch-6 saved validation review

The report hash matches the v3 export. Selected-epoch metrics match history epoch 6 exactly. These are existing Gold validation results (7,861 rows), not live browser completion metrics. No new dataset rows were read.

| Metric | Recorded value |
|---|---:|
| Action accuracy | 42.17% |
| Majority-label accuracy | 19.07% |
| Action macro-F1 | 0.3267 |
| Action balanced accuracy | 40.94% |
| Action MCC | 0.3412 |
| Bounding-box mean IoU | 0.1010 |
| Bounding-box median IoU | 0.0000 |
| Bounding-box recall at IoU 0.5 | 8.09% |
| Valid evaluated bbox rows | 2,349 |

All six action classes have reported training and validation support. NAVIGATE has 4,770 training and 1,499 validation examples. The source comment that NAVIGATE has no data is stale; it must not be used to explain MiniWoB behavior. No source changes were made because the compatibility receipt binds the current source commit.

Epoch 6 was selected by highest outcome MCC among quality-gate-eligible epochs, not by maximum action accuracy or browser completion. Grounding gates are minimum functionality gates. The saved metrics support a conclusion of limited action/grounding performance; they do not prove the cause of MiniWoB NAVIGATE predictions or measure recovery/memory benefit. Aggregate class counts do not provide per-class prediction recall or a confusion matrix.

Recommendation: stop expanding the current MiniWoB run. We have an operational browser path but no successful PC-01 execution on the three tested tasks. A useful next small comparison is the frozen unadapted E0 policy on the same fixed tasks/budget to distinguish whether the task setup is usable by that baseline. That comparison is feasibility only; do not switch the E1–E3 policy to E0 or replace the benchmark without protocol approval. Keep PC-01 epoch6 seed42 unchanged and Table 2 N/R.
