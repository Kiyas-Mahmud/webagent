# SeeAct PC: pull, run, push

Kiyas basha ba office theke code likhe GitHub-e push kore. Ei PC-te teammate shudhu tin ta kotha bole. Folder: `/home/student/kiyas/webagent-webfarm-v4`, branch `table2/webfarm-v4`.

## Teammate-er jonno

Claude-ke ei shobdo-gulo bolun, ba command nije chalan:

| Bolun | Command | Ki hoy |
|---|---|---|
| **pull** | `scripts/seeact_pc.sh pull` | Kiyas-er notun code ar instruction ashe, chhoto test chole |
| **run** | `scripts/seeact_pc.sh run` | Kiyas je run dite boleche seta shuru hoy; theme gele oikhan theke cholte thake |
| **push** | `scripts/seeact_pc.sh push` | Shob report ar log GitHub-e jay. Sheshe `DONE` asha chai |
| **status** | `scripts/seeact_pc.sh status` | Koto tuku hoyeche |
| **stop** | `scripts/seeact_pc.sh stop` | Cholonto episode shesh kore thame |

Diner kaj: **pull → run → (shesh hole) push**. Run cholar majhkhaneo push kora jay.

- `NOT PULLED`, `NOT PUSHED` ba `NOT STARTED` lekha ashle kichu thik korar cheshta korben na. Lekha-ta Kiyas-ke pathan.
- Run cholar shomoy PC off, restart ba **log out** korben na. Screen lock kora jabe. Onno GPU kaj chalaben na.
- PC off korar age `stop` din, `Stopped` lekha asha porjonto opekkha korun.

## Kiyas-er jonno (basha ba office)

Report, note ar puro log ashe `results/live-<run>` branch-e; ki bhabe porte hoy: `docs/PUSH_RULE.md`. Nijer repo folder theke, ekta alada folder-e:

```bash
git fetch origin results/live-v4-dev && git worktree add --detach ../logs-v4-dev FETCH_HEAD
```
```bash
cd ../logs-v4-dev/logs && for f in episodes/*.tar.xz latest.tar.xz; do tar -xJf "$f"; done
```

Screenshot ei PC-tei thake (boro, ar repo public). Lagle episode-er naam bole chaiben.

**Notun run dite:** `configs/eval/task2/seeact_pc_run.json`-e notun `name`, `systems`, `tasks`, `repeats`, `off` likhe `table2/webfarm-v4`-e push korun. Teammate `pull` ar `run` bolle setai cholbe.
Purono naam abar byabohar korben na: oi naam-er run shesh thakle kichui shuru hobe na.

## Claude-er jonno (ei PC-te)

- "pull", "run", "push", "status", "stop" bolle **shudhu** uporer command chalan, ar output-er fol chhoto kore Banglish-e bolun. Teammate-er kotha-i jothesto; abar onumoti chawa lagbe na.
- Command `NOT ...` bolle karon-ta bolun ar thamun. Code, task, setting ba kono run folder bodlaben na, conflict nije thik korben na, `git push --force` kokhono na.
- **push:** `docs/PUSH_RULE.md` mano. Age ekta chhoto note likho (repo-r baire temporary file: aj ki holo, ki cholche, error, ki baki), tarpor `scripts/seeact_pc.sh push --note FILE`. Script report, log ar code tin tai pathay.
- `push`-er sheshe `DONE` na thakle push hoy ni: seta spostho bolun.
- Teammate code bodlate ba notun kaj korte bolle age Kiyas-er onumoti lagbe.
- Fol bolar shomoy: development task, chhoto sample, paper-er result na.
