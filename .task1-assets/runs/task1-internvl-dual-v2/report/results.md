# Task 1 mini comparison results

Status: **complete**. These are validation-pilot results.
No full-validation scores are substituted. Metrics use the displayed valid denominator.

## Table A — interaction assessment

| System | MCC | Balanced accuracy | Macro-F1 | Failure macro-F1 | All-case accuracy | Valid / eligible |
|---|---:|---:|---:|---:|---:|---:|
| browser_use_base | 0.0000 | 1.0000 | 0.5000 | 0.1667 | 0.0083 | 2 / 240 |
| agent_s2_base | 0.2530 | 0.5500 | 0.4812 | 0.2067 | 0.0708 | 26 / 240 |
| webvoyager_base | 0.0000 | 0.5000 | 0.4923 | 0.1874 | 0.0667 | 27 / 240 |
| browser_use_trained | 0.2704 | 0.6448 | 0.5462 | 0.2037 | 0.1167 | 51 / 240 |
| agent_s2_trained | -0.0934 | 0.4542 | 0.4500 | 0.2097 | 0.0667 | 35 / 240 |
| webvoyager_trained | -0.0273 | 0.4921 | 0.2184 | 0.1083 | 0.0667 | 68 / 240 |
| internvl_heads | 0.5583 | 0.8083 | 0.7678 | 0.5287 | 0.8042 | 240 / 240 |

## Table B — recovery assessment

| System | MCC | Balanced accuracy | Macro-F1 | Failure macro-F1 | All-case accuracy | Valid / eligible |
|---|---:|---:|---:|---:|---:|---:|
| browser_use_base | 0.0000 | 0.5000 | 0.3333 | N/R | 0.0083 | 2 / 120 |
| agent_s2_base | 0.5292 | 0.7000 | 0.6975 | N/R | 0.0750 | 12 / 120 |
| webvoyager_base | 0.0000 | 0.5000 | 0.1818 | N/R | 0.0167 | 9 / 120 |
| browser_use_trained | 0.2236 | 0.6167 | 0.6101 | N/R | 0.1167 | 21 / 120 |
| agent_s2_trained | 0.0913 | 0.5500 | 0.5143 | N/R | 0.0750 | 17 / 120 |
| webvoyager_trained | 0.0000 | 0.5000 | 0.3288 | N/R | 0.2000 | 49 / 120 |
| internvl_heads | 0.8844 | 0.9417 | 0.9416 | N/R | 0.9417 | 120 / 120 |

Detailed JSON includes statuses, confusion matrices, calls, latency and paired task-group 95% intervals.
No confirmatory significance claim or live browser-completion claim is made.


This is a follow-up on previously observed validation cases, not a new locked test. The six prompted configurations are adapted component instructions, not native browser agents. Base-versus-trained decoder contrasts hold the prompt and generation settings fixed; head-versus-decoder contrasts also differ in assessment interface. No live task completion, executed recovery, memory gain or confirmatory significance claim is established.
