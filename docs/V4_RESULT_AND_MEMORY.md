# WebFARM v4: fol ar memory-r bishleshon (2026-12-31)

**Shob development test, 1 bar kore. Paper-er result na.** Ei task-gulor log dekhei v4 banano.

## Fol

| Configuration | `v4-dev`, purono code, 37 task | `v4-fix-dev20`, timing fix shoho, 20 task | Oi 20 task purono code-e |
|---|---|---|---|
| 1 Agent alone | 13 | 10 | 12 |
| 2 Simple rules | 27 | 15 | 17 |
| 5 WebFARM, no memory | 34 | **20** | 19 |
| 6 Full WebFARM | 33 | 17 | 17 |

- 20 task holo suite-er "development" bhag, fol dekhe bacha na. Kom shomoy-er jonno 37-er bodole 20.
- 6 banam 5, fixed code: 0 ta beshi, 3 ta kom (sign test p = 0.25). Purono code, 37 task: 1 ta beshi, 2 ta kom (p = 1.0).
- Infrastructure error: 0 (duita run-ei).

## Timing bug ar fix

Enter chapar por notun page khulte ~0.3 s lage, score tar age purono page porto. Full WebFARM `wiktionary-serendipity` ar `-ephemeral`-e
thik page-e pouche-o "hoy ni" dhora hoyechilo, tarpor onno link-e chole gechilo. Fix-er por duitai pass (`3990cc94`).
Mot score tobu bare ni: full WebFARM ebar `arxiv-list-cs-ai` ar `stanford-admission` hereche. Duitatei agent shuru-r dike onno link chepeche,
memory kichu dekhay ni. Eki system abar chalale 1-3 task bodlay, tai 1 bar-er run diye choto tofat bichar kora jay na.

## Kon ongsho ki korche (`v4-dev`, 37 task)

| Ongsho | Log-e ja dekha geche |
|---|---|
| Guidance (option) | Full: 23 task-e byabohar, 19 ta complete. Simple rules-eo ache |
| Assessor | Full: 46 bar failure dhoreche, rule dhoreche 15 bar. `who-malaria`: assessor step 3-e, simple rules step 6-e |
| Finish check | No memory: 8 task-e "done" atkeche, 8 tay-i complete. Full: 5 task-e, 4 tay complete |
| Repeat guard | Full 18 bar, no memory 10 bar atkeche; oi task-er ekta-o complete hoy ni |
| Memory | 37 task-er 3 tay kichu dekhano, ekta-o bachay ni |

No memory simple rules-er cheye 7 task beshi: 5 tay finish check kaj koreche, 1 tay assessor, 1 tay (`ephemeral`) kono ongsho-i na.
Eta log pore bojha; ongsho alada bondho kore mapa hoy ni. Assessor-er jonno configuration 3, guard-er jonno configuration 4 lagbe.

## Memory keno labh dey na

1. **Shujog nei.** `v4-dev`-e no memory 3 ta task hereche; matro 1 tar (`arxiv-list-math-recent`) site-e age kono task chilo.
   Mane ei suite-e memory shorbocho 1 ta task barate parto.
2. **Beshir bhag site notun.** 37 task, 24 site. 38 query-r 29 tay oi site-er kono record chilo na. Fixed run: 20 task, 13 site, 24 query-r 17 ta.
3. **Deri-te ashe.** Memory shudhu failure-er por khola hoy.
4. **Bemanan page dekhay.** Fixed run-er `arxiv-list-math-recent`-e 4 bar-i "Computer Science" page 2 bar kore (eki page, alada address)
   3 ta link option-er 2 ta jayga niyeche. Agent ekbar-o bache ni, kintu onno link-er jayga komeche. Memory-r page duita run-e ekbar-o bacha hoy ni.

**Ja bola jay:** ei test memory-r labh mapte pare na, ar labh-er kono lokkhon-o nei. Khoti kore ki na ta-o 1 bar-er run theke nishchit na.

## Prostab (ekhono kichu bodlano hoy ni)

1. Site memory prothom step thekei deya, shudhu failure-er por na.
2. Eki page duibar na dekhano; task-er shathe jothesto na mille memory-r page option-e na deya.
3. Memory mapar moto notun task: eki site-e 4-5 ta kore. Niyom age theke thik kore bacha, memory jetar jonno na. **Banano-r age user-er onumoti.**
4. Kom kore 3 bar chalano, 6 configuration.
5. Er por-o labh na dekha gele thesis-e shoja lekha: ei dhoroner task-e memory labh dey ni.

## Je 2 ta task `v4-dev`-e shob configuration hereche

- `postgresql-licence`: home page-e licence-er link nei (ache About page-e), search box pawa jay ni, tai option chilo shudhu "Go back". Task-e "license", site-e "Licence".
  Prostab: kono link na mille main menu-r link deya; ei dhoroner banan eki dhora.
- `arxiv-list-math-recent`: thik link home page-e ache, naam shudhu "recent"; pasher "Mathematics" lekha ranking dekhe na. Prostab: chhoto naam-er link-e pasher lekha-o dhora.
