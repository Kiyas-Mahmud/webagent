# Task 1 mini comparison results

Status: **complete**. These are validation-pilot results.
No full-validation scores are substituted. Metrics use the displayed valid denominator.

## Table A — interaction assessment

| System | MCC | Balanced accuracy | Macro-F1 | Failure macro-F1 | All-case accuracy | Valid / eligible |
|---|---:|---:|---:|---:|---:|---:|
| browser_use_base | 0.0000 | 0.5000 | 0.2368 | 0.1184 | 0.1125 | 87 / 240 |
| agent_s2_base | 0.0000 | 0.5000 | 0.1827 | 0.0918 | 0.1583 | 170 / 240 |
| webvoyager_base | N/R | N/R | N/R | N/R | 0.0000 | 0 / 240 |
| browser_use_trained | 0.1511 | 0.5342 | 0.3141 | 0.1623 | 0.1625 | 107 / 240 |
| agent_s2_trained | 0.0000 | 0.5000 | 0.2381 | 0.1190 | 0.1250 | 96 / 240 |
| webvoyager_trained | -0.2757 | 0.4464 | 0.2193 | 0.1096 | 0.1042 | 89 / 240 |
| qwen25_heads | 0.6487 | 0.8472 | 0.8196 | 0.5564 | 0.8542 | 240 / 240 |

## Table B — recovery assessment

| System | MCC | Balanced accuracy | Macro-F1 | Failure macro-F1 | All-case accuracy | Valid / eligible |
|---|---:|---:|---:|---:|---:|---:|
| browser_use_base | -0.1216 | 0.4762 | 0.4000 | N/R | 0.1667 | 30 / 120 |
| agent_s2_base | -0.1043 | 0.4891 | 0.3309 | N/R | 0.3750 | 91 / 120 |
| webvoyager_base | N/R | N/R | N/R | N/R | 0.0000 | 0 / 120 |
| browser_use_trained | -0.0616 | 0.4839 | 0.4615 | N/R | 0.2500 | 35 / 120 |
| agent_s2_trained | -0.0756 | 0.4833 | 0.4462 | N/R | 0.2417 | 36 / 120 |
| webvoyager_trained | 0.0000 | 0.5000 | 0.4412 | N/R | 0.1250 | 19 / 120 |
| qwen25_heads | 0.8408 | 0.9167 | 0.9163 | N/R | 0.9167 | 120 / 120 |

Detailed JSON includes statuses, confusion matrices, calls, latency and paired task-group 95% intervals.
No confirmatory significance claim or live browser-completion claim is made.


This is a follow-up on previously observed validation cases, not a new locked test. The six prompted configurations are adapted component instructions, not native browser agents. Base-versus-trained decoder contrasts hold prompts and generation settings fixed; head-versus-decoder contrasts also differ in assessment interface. The checkpoint was selected from the completed validation comparison before this follow-up. No live task completion, executed recovery, memory gain or confirmatory significance claim is established.
