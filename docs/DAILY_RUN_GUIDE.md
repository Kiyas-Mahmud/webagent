# Protidiner run: team mate-er guide

> **2026-12-31: v3.4 run (`six-browser-use`) 380/1104-e thamano hoyeche, ar chalano hobe na.** Keu "run shuru koro" bolle ei folder-e
> `start` deben na: porer run v4, folder `webagent-webfarm-v4`. Push-er niyom: `docs/PUSH_RULE.md`.

Ei PC-te Browser Use-er live test cholche: 92 task × 6 configuration × 2 bar = **1,104 episode**.
Kaj jekhane thame, porer bar thik oikhan theke shuru hoy. Shesh howa episode abar chole na.

## Claude-ke ki likhben

Claude app-e `webagent-lab-handoff` folder-er session khulun, tarpor shudhu ei tuku likhun:

| Kokhon | Prompt |
|---|---|
| Lab-e eshe | **run shuru koro** |
| Majhe dekhte | **run er obostha dekhao** |
| Din sheshe | **aajker report GitHub-e push koro** |
| PC bondho korar age | **run thamao** |

## Claude chhara, terminal theke

```bash
cd /home/student/kiyas/webagent-lab-handoff
scripts/lab.sh start     # shuru, ba jekhane themechilo oikhan theke
scripts/lab.sh status    # koto tuku hoyeche
scripts/lab.sh report    # aajker report GitHub-e push
scripts/lab.sh stop      # cholonto episode shesh kore thame (6 minute porjonto lagte pare)
```

Report jay GitHub-er `results/live-six-browser-use` branch-e: `README.md` (shobsheshta), `daily/` (protidiner), `episodes.csv` (protita episode).

## Mone rakhben

- Raate PC on ar login thakle run nijei cholte thake, thamanor dorkar nei. Screen lock kora jabe, **log out kora jabe na**.
- PC bondho korte hole age `stop`. Hothat bondho hole-o shomossha nei, shudhu cholonto episode ta abar cholbe.
- Ei folder-e `git pull`, branch bodlano, ba code/task bodlano **nishedh**. Code bodlale run ar shuru hobe na.
- Run cholar shomoy GPU-te onno kaj chalaben na.
- Majhpother score dekhe kichu bodlaben na. Shesh na howa porjonto eta result na.
- `status`-e `NOT RUNNING` dekhale `start` din. Baar baar theme gele `.task2-assets/six-browser-use.log`-er shesh ta dekhun ar Kiyas-ke janan.

## Claude-er jonno

- Shudhu `scripts/lab.sh` use korben; `compare_agents.py freeze` abar chalaben na, `.task2-assets/comparison/six-browser-use`-er kichu muchben ba bodlaben na.
- `plan.json`-er `sources`-e thaka 17 ta file run shesh na howa porjonto edit kora jabe na.
- "run shuru koro" = `start`, "obostha" = `status`, "report push koro" = `report` (push korar onumoti Kiyas diye rekheche, shudhu ei report-er jonno), "thamao" = `stop`.
- `stop` 6 minute porjonto nite pare: background-e chalan.
- `report`-er output-e "Pushed to GitHub" na thakle push hoyni; seta-i janaben.
