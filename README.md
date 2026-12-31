# six-seeact: report 2026-12-31

Written 2026-12-31 13:07.

- **Finished: 65 / 1104 episodes (5.9%)**
- Finished today: 52
- Left: 1039, about 48 hours at the speed so far
- Tasks finished by all 6 configurations: 10 of 184 (task x repeat)
- Episodes interrupted and run again (never counted): 1

**Interim counts, not a result.** Tasks, code and settings must not be changed because of them.

Completed tasks, only where all 6 configurations have finished:

| # | Configuration | All | Development | Held-out |
|---|---|---|---|---|
| 1 | Agent alone | 6/10 | 6/10 | 0/0 |
| 2 | Agent + simple rules | 7/10 | 7/10 | 0/0 |
| 3 | Agent + assessor and guidance | 8/10 | 8/10 | 0/0 |
| 4 | WebFARM without guard | 7/10 | 7/10 | 0/0 |
| 5 | WebFARM without memory | 7/10 | 7/10 | 0/0 |
| 6 | Full WebFARM | 7/10 | 7/10 | 0/0 |

## Logs

`episodes/<repeat>-<task>-<configuration>/`: per step `actor-*` (what the model was asked and answered), `*-choice` (options offered and picked),
`*-finish` (finish check), `action-*`, `score-*`, `assessment-*`, `note-*`, `memory-*`, and `result.json`. Also `plan.json`, `memory/`, `run.log`.
Pictures: left out; they are on the SeeAct PC (`scripts/seeact_pc.sh push --pictures`).

Failed episodes:

- `0-arxiv-list-cs-ai-S`
- `0-creativecommons-cc-licenses-S`
- `0-creativecommons-cc-licenses-S2`
- `0-creativecommons-cc-licenses-S3`
- `0-creativecommons-cc-licenses-S4`
- `0-creativecommons-cc-licenses-S5`
- `0-creativecommons-cc-licenses-T`
- `0-debian-security-S2`
- `0-debian-security-S3`
- `0-debian-security-S4`
- `0-debian-security-S5`
- `0-gov-bank-holidays-S`
- `0-gov-bank-holidays-S2`
- `0-gov-bank-holidays-S4`
- `0-gov-bank-holidays-T`
- `0-gov-renew-adult-passport-S`
- `0-gov-renew-adult-passport-S5`
- `0-gov-renew-adult-passport-T`
