# v4-dev: report 2026-12-31

Written 2026-12-31 15:26.

- **Finished: 148 / 148 episodes (100.0%)**
- Finished today: 148
- Left: 0, about 0 hours at the speed so far
- Tasks finished by all 4 configurations: 37 of 37 (task x repeat)
- Episodes interrupted and run again (never counted): 0

**This run is finished.** The tests come from `compare_agents.py report`.

Completed tasks, only where all 4 configurations have finished:

| # | Configuration | All | Development | Held-out |
|---|---|---|---|---|
| 1 | baseline | 13/37 | 13/37 | 0/0 |
| 2 | rules | 27/37 | 27/37 | 0/0 |
| 3 | no_memory | 34/37 | 34/37 | 0/0 |
| 4 | ours | 33/37 | 33/37 | 0/0 |

## Logs

`episodes/<repeat>-<task>-<configuration>/`: per step `actor-*` (what the model was asked and answered), `*-choice` (options offered and picked),
`*-finish` (finish check), `action-*`, `score-*`, `assessment-*`, `note-*`, `memory-*`, and `result.json`. Also `plan.json`, `memory/`, `run.log`.
Pictures: left out; they are on the SeeAct PC (`scripts/seeact_pc.sh push --pictures`).

Failed episodes:

- `0-arxiv-list-math-recent-A`
- `0-arxiv-list-math-recent-A2`
- `0-arxiv-list-math-recent-A5`
- `0-arxiv-list-math-recent-C`
- `0-creativecommons-cc-licenses-A`
- `0-debian-news-A`
- `0-epa-climate-change-A`
- `0-huggingface-peft-docs-A`
- `0-huggingface-peft-docs-A2`
- `0-huggingface-summarization-A`
- `0-huggingface-summarization-A2`
- `0-huggingface-summarization-A5`
- `0-ietf-process-rfcs-A`
- `0-jquery-api-jquery-com-A`
- `0-letsencrypt-challenge-types-A`
- `0-lichess-puzzle-themes-A`
- `0-mdn-http-404-A`
- `0-mdn-justify-content-A`
- `0-nasa-become-an-astronaut-A`
- `0-nist-cyberframework-A`
- `0-php-supported-versions-A`
- `0-php-supported-versions-A2`
- `0-postgresql-licence-A`
- `0-postgresql-licence-A2`
- `0-postgresql-licence-A5`
- `0-postgresql-licence-C`
- `0-python-json-module-A`
- `0-python-json-module-A2`
- `0-python-psf-mission-A`
- `0-python-psf-mission-A2`
- `0-redhat-what-is-kubernetes-A`
- `0-redhat-what-is-linux-A`
- `0-ted-talks-A`
- `0-who-diabetes-fact-sheet-A`
- `0-who-malaria-fact-sheet-A`
- `0-who-malaria-fact-sheet-A2`
- `0-wikipedia-wiki-alan-turing-A`
- `0-wikipedia-wiki-alan-turing-A2`
- `0-wiktionary-wiki-ephemeral-A2`
- `0-wiktionary-wiki-ephemeral-C`
- `0-wiktionary-wiki-serendipity-C`
