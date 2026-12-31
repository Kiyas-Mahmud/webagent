# v4-fix-dev20: report 2026-12-31

Written 2026-12-31 16:37.

- **Finished: 80 / 80 episodes (100.0%)**
- Finished today: 80
- Left: 0, about 0 hours at the speed so far
- Tasks finished by all 4 configurations: 20 of 20 (task x repeat)
- Episodes interrupted and run again (never counted): 0

**This run is finished.** The tests come from `compare_agents.py report`.

Completed tasks, only where all 4 configurations have finished:

| # | Configuration | All | Development | Held-out |
|---|---|---|---|---|
| 1 | baseline | 10/20 | 10/20 | 0/0 |
| 2 | rules | 15/20 | 15/20 | 0/0 |
| 3 | no_memory | 20/20 | 20/20 | 0/0 |
| 4 | ours | 17/20 | 17/20 | 0/0 |

## Logs

`episodes/<repeat>-<task>-<configuration>/`: per step `actor-*` (what the model was asked and answered), `*-choice` (options offered and picked),
`*-finish` (finish check), `action-*`, `score-*`, `assessment-*`, `note-*`, `memory-*`, and `result.json`. Also `plan.json`, `memory/`, `run.log`.
Pictures: left out; they are on the SeeAct PC (`scripts/seeact_pc.sh push --pictures`).

Failed episodes:

- `0-arxiv-list-cs-ai-A`
- `0-arxiv-list-cs-ai-C`
- `0-arxiv-list-math-recent-A`
- `0-arxiv-list-math-recent-A2`
- `0-arxiv-list-math-recent-C`
- `0-creativecommons-cc-licenses-A`
- `0-debian-news-A`
- `0-debian-news-A2`
- `0-epa-climate-change-A`
- `0-ietf-process-rfcs-A`
- `0-jquery-api-jquery-com-A`
- `0-stanford-admission-stanford-edu-C`
- `0-ted-talks-A`
- `0-wikipedia-wiki-alan-turing-A`
- `0-wikipedia-wiki-alan-turing-A2`
- `0-wikipedia-wiki-eiffel-tower-A2`
- `0-wikipedia-wiki-photosynthesis-A`
- `0-wiktionary-wiki-serendipity-A2`
