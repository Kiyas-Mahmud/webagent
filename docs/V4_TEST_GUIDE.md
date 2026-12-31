# WebFARM v4: onno PC-te test-er guide

Branch `table2/webfarm-v4`. Ei PC-te age SeeAct cholar kotha chhilo. Browser Use-er purono (v3.4) run onno PC-te cholche, **oita-y haat deben na**.

**Eta development test, paper-er result na.** Ekhonkar 92 task-er log dekhei v4 banano hoyeche. Paper-er jonno pore notun held-out task lagbe.

## Prothom bar

SeeAct run cholle age thaman (jei folder-e SeeAct ache, sekhan theke):

```bash
RUN=six-seeact scripts/lab.sh stop
```

Tarpor oi folder thekei:

```bash
git fetch origin
```
```bash
git worktree add ../webagent-webfarm-v4 table2/webfarm-v4
```
```bash
cd ../webagent-webfarm-v4 && scripts/v4_dev.sh setup
```

Shob line-e `OK` ar sheshe `Everything is there.` asha chai. `MISSING` ashle list-ta kopi kore rakhun. SeeAct-er PC-te `browser-use-env`-o lagbe.
Onno folder-e environment thakle path-ta din: `scripts/v4_dev.sh setup /path/to/old/folder`.

Setup-er por ekbar (GPU lagbe na, 1-2 minute), jate bojha jay sob ongsho oi PC-r browser-e thik kaj kore:

```bash
.task2-assets/browser-use-env/bin/python scripts/check_v4_browser.py .task2-assets/v4-browser-check
```

Sheshe `25/25 checks passed` asha chai. Website slow thakle ekta-duita `FAIL` hote pare; tokhon onno folder-er naam diye abar chalan.

## Kromo

| # | Command | Claude-ke bolleo hobe | Ki hoy |
|---|---|---|---|
| 1 | `scripts/v4_dev.sh finish` | finish check mapo | 80+ shothik ar 10 ta bhul page-e finish check koto bhul kore |
| 2 | `scripts/v4_dev.sh start` | v4 test shuru koro | 37 task x 4 configuration (alone, simple rules, no memory, full) = 148 episode. v3.4-er goti-te 2 ghontar moto; v4-er goti ekhono mapa hoy ni |
| 3 | `scripts/v4_dev.sh status` | obostha dekhao | Koto tuku hoyeche |
| 4 | `scripts/v4_dev.sh report` | v4 report push koro | Hisab, ar GitHub-er `results/live-v4-dev` branch-e push |
| 5 | `scripts/v4_dev.sh off finish_check` | finish check chhara chalao | Shudhu full WebFARM, ekta ongsho bondho kore, 37 episode. Agerta shesh hole tarpor |

Thamate: `scripts/v4_dev.sh stop` (abar `start` dile oikhan thekei). Step 5-er jonno `status`, `stop`, `report`-er pore ongsho-r naam din: `scripts/v4_dev.sh status finish_check`.

## Siddhanto-r niyom (fol dekhar age lekha)

- **Finish check:** shothik page-er 10%-er beshi "na" bolle ongsho-ta bodlate hobe, ba shudhu link-er niyom-ta rakhte hobe.
- **Protita ongsho:** 37 task ar 1 bar-er run chhoto. 1-2 task-er farak kichu proman kore na. Tai score-er shathe log-o dekhun: ongsho-ta koybar kaj koreche, koyta hara task bachiyeche, koyta jeta task nosto koreche.
- Je ongsho kichu bachay na ba beshi nosto kore, ta **bad**.
- Simple rules-ke kokhono durbol kora hobe na. Task bachai kokhono ke jitlo ta dekhe hobe na.

## Claude-er jonno

- Age `project_progress.md`-er prothom entry porun. Setting ar kon configuration ki pay: `src/web_agent/eval/task2/webfarm_v4.py`.
- Eki shomoye ekta-i GPU kaj. Script nijei onno run cholle atkay.
- `start` ekbar freeze korle code bodlale oi run ar cholbe na. Code bodlale notun naam-e notun run lagbe; purono folder muchben na.
- `INFRASTRUCTURE ERROR` result na, nije thekei abar chole.
- Fol janano-r shomoy bolben: development task, 1 bar, chhoto sample.
