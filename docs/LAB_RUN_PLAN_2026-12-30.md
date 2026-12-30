# ল্যাবের কাজের plan: 30 December 2026

চারটা PC-তে একসাথে কাজ চলবে। ল্যাব খোলা: সকাল 10টা – বিকাল 4:30টা।

| PC | কাজ | অবস্থা |
|---|---|---|
| **PC 1** (DGX, data আছে) | InternVL3.5-8B: unseen test evaluation | চালানোর জন্য তৈরি |
| **PC 2** (DGX, সব মোছা) | ~~Qwen2-VL-2B: unseen test evaluation~~ | ✅ **শেষ (1 November 2026)।** আবার চালাতে হবে না |
| **PC 3** (RTX 5060 Ti 16 GB, 30 December থেকে) | Browser Use: ৬টা configuration, 92 task | Setup আর code তৈরি। নতুন 50 task বাকি |
| **PC 4** (অন্য ল্যাব, নতুন) | SeeAct: ৬টা configuration, 92 task | আগে setup, তারপর PC 3-এর মতোই |

**Live evaluation-এর সিদ্ধান্ত: 92 task × 2 বার, ৬টা configuration-ই নতুন করে।** বিস্তারিত ২ নম্বরে।

Branch, চার PC-তেই: `table2/lab-handoff-20260913`

---

## ০. প্রতিটা PC-তে প্রথমে

```bash
cd /home/aiub/kiyas/webagent
```
```bash
git status --short
```
```bash
git fetch origin
```
```bash
git switch table2/lab-handoff-20260913
```
```bash
git pull --ff-only
```

- `git switch` বা `git pull` আটকে গেলে জোর করবে না, কোনো file মুছবে না। Message-টা কপি করে রাখো।
- GPU খালি কিনা দেখো: `nvidia-smi`

---

## ১. PC 1 আর PC 2: unseen test

> **✅ Qwen2-VL-2B-র test আগেই হয়ে গেছে (1 November 2026)। PC 2-তে এটা আবার চালাবে না।**
> Test outcome MCC 0.611 (validation 0.624, হুবহু মিলেছে)। Result: `results/locked_test/qwen2vl_2b_gold_v2_8_dgx*`।
> এখন বাকি শুধু PC 1-এর InternVL3.5-8B। নিচের PC 2-র ধাপগুলো শুধু record হিসেবে রাখা।

**এটা training না।** Save করা checkpoint দিয়ে 7,855টা unseen test record-এ শুধু evaluation।

InternVL-এর run বেশি লম্বা (আনুমানিক 5–6 ঘণ্টা), তাই সেটা data থাকা PC 1-এ। ল্যাবে ঢুকেই আগে এটা শুরু করো।

- **PC 1-এ যা নতুন লাগতে পারে:** InternVL3.5-8B base model (17 GB, `OpenGVLab/InternVL3_5-8B-HF`) আর trained checkpoint (১.৫ দেখো)।
- **PC 2-এ যা লাগবে:** repo, Python environment (`.venv`), dataset (25 GB, unzip করা), recovery supplement (0.4 GB), Qwen2-VL-2B base model (4.4 GB) আর trained checkpoint (১.৫ দেখো)। Dataset PC 1 থেকে SSD বা network দিয়ে কপি করো, internet-এর চেয়ে দ্রুত।
- PC 2-এর run ছোট, আনুমানিক 1.5–3 ঘণ্টা।

Notebook: `notebooks/dgx_locked_test_evaluation.ipynb`

### ১.১ Cell 3-এ এই দুই লাইন বদলাও

**PC 1, InternVL3.5-8B:**
```python
MODEL_ID = 'internvl35_8b_gold_v2_8_dgx'
CKPT_NAME = 'checkpoints/Y_INTERNVL35_8B_GOLD_V2_8_DGX_FULL_SEED42/best_e0_outcome-mcc0.641.ckpt'
```

**PC 2, Qwen2-VL-2B:**
```python
MODEL_ID = 'qwen2vl_2b_gold_v2_8_dgx'
CKPT_NAME = 'checkpoints/Y_QWEN2VL_2B_GOLD_V2_8_DGX_FULL_SEED42/best_e6_outcome-mcc0.624.ckpt'
```

### ১.২ শেষ cell-এর file-এর নাম বদলাও (জরুরি)

শেষ cell-এ নামটা 7B-র জন্য লেখা। না বদলালে **আগের Qwen2.5-VL-7B-র CSV মুছে নতুনটা বসে যাবে।**

আগে:
```python
table.to_csv(OUT_DIR / 'qwen25vl_7b_validation_vs_test.csv')
```
পরে:
```python
table.to_csv(OUT_DIR / f'{MODEL_ID}_validation_vs_test.csv')
```

### ১.৩ চালানো

1. "# 1." থেকে "# 4." লেখা চারটা cell পরপর চালাও। Run background-এ চলবে।
2. "# 5." cell দিয়ে progress দেখো।
3. Log-এ `written` এলে শেষ cell চালাও।

মাঝপথে বন্ধ হলে "# 1." থেকে "# 4." আবার চালাও। শেষ হওয়া অংশ আবার হবে না।

আগের Qwen2.5-VL-7B run-এ প্রায় ৫ ঘণ্টা লেগেছিল। এই দুইটার সময় আলাদা হতে পারে।

### ১.৪ যা মিলতে হবে

Script আগে validation score মিলিয়ে দেখে, তারপর test খোলে।

| মডেল | Validation outcome MCC | Checkpoint SHA-256 শুরু |
|---|---|---|
| InternVL3.5-8B | 0.641 (±0.005) | `35eec6c94083` |
| Qwen2-VL-2B | 0.624 (±0.005) | `9eaab6d24719` |

- Live progress bar-এ "expected 0.678" লেখা দেখাবে। ওটা 7B-র জন্য লেখা, উপেক্ষা করো।
- Validation না মিললে test খুলবে না। তখন `--skip-validation-check` **দেবে না**, error-টা কপি করে রাখো।
- Test score দেখে epoch, threshold বা setting **বদলাবে না**। Score যা আসে তাই লিখব।

### ১.৫ "none found" error এলে (checkpoint ওই PC-তে নেই)

**Qwen2-VL-2B:**
```bash
git lfs pull --include="webagent_comparison/outputs/model_comparison/qwen2vl_2b_gold_v2_8_dgx/seed_42/full/checkpoints/**/best_e6_outcome-mcc0.624.ckpt"
```

**InternVL3.5-8B** (এর checkpoint অন্য branch-এ আছে):
```bash
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../webagent-internvl origin/results/dgx-model-comparison
```
```bash
git -C ../webagent-internvl lfs pull origin --include="results/model_comparison/runs/internvl35_8b_gold_v2_8_dgx/seed_42/full/checkpoints/**/best_e0_outcome-mcc0.641.ckpt"
```
তারপর cell 3-এ `BASES = [...]` অংশের ঠিক নিচে এই লাইন যোগ করো:
```python
BASES.append(Path('/home/aiub/kiyas/webagent-internvl/results/model_comparison/runs'))
```

### ১.৬ Result GitHub-এ পাঠানো

দুই PC যেন একে অন্যের কাজে না আটকায়, তাই আলাদা branch।

**PC 1:**
```bash
git switch -c results/locked-test-internvl35-8b
```
```bash
git add results/locked_test/internvl35_8b_gold_v2_8_dgx*
```
```bash
git commit -m "results: locked Web-Gold-40K test, InternVL3.5-8B assessor"
```
```bash
git push -u origin results/locked-test-internvl35-8b
```

**PC 2:**
```bash
git switch -c results/locked-test-qwen2vl-2b
```
```bash
git add results/locked_test/qwen2vl_2b_gold_v2_8_dgx*
```
```bash
git commit -m "results: locked Web-Gold-40K test, Qwen2-VL-2B assessor"
```
```bash
git push -u origin results/locked-test-qwen2vl-2b
```

---

## ২. PC 3 আর PC 4: live evaluation (Qwen2.5-VL-7B)

### ২.১ কী চলবে

৬টা configuration-ই, একই 92 task-এ, 2 বার করে, সব **নতুন করে**।

| # | Configuration | Browser Use (PC 3) | SeeAct (PC 4) |
|---|---|---|---|
| ১ | Agent alone | ⬜ | ⬜ |
| ২ | Agent + simple rules (trained model ছাড়া) | ⬜ | ⬜ |
| ৩ | Assessor + guidance (guard আর memory বন্ধ) | ⬜ | ⬜ |
| ৪ | Full WebFARM, guard ছাড়া | ⬜ | ⬜ |
| ৫ | Full WebFARM, memory ছাড়া | ⬜ | ⬜ |
| ৬ | Full WebFARM | ⬜ | ⬜ |

| | Episode | আনুমানিক সময় | শুধু 10টা–4:30টা | রাতেও চললে |
|---|---|---|---|---|
| PC 3, Browser Use | 1,104 | 56–65 ঘণ্টা | 10–11 দিন | প্রায় 3 দিন |
| PC 4, SeeAct | 1,104 | 41–53 ঘণ্টা | 7–9 দিন | প্রায় 2 দিন |
| **মোট** | **2,208** | **97–118 ঘণ্টা** | | |

- সময়টা অক্টোবরের run থেকে আন্দাজ। Setup, model load, rerun আর লম্বা task-এর বাড়তি সময় এর বাইরে।
- অক্টোবরের 42-task result (Browser Use 61/84 → 72/84, SeeAct 52/84 → 69/84) আগের run হিসেবে থাকবে। **মূল result হবে নতুন run, যা-ই আসুক।**

> **২ থেকে ৫ নম্বরের code লেখা হয়েছে (30 December)।** `scripts/compare_agents.py`-এ system-এর নাম: Browser Use = `A A2 A3 A4 A5 C`, SeeAct = `S S2 S3 S4 S5 T` (১ থেকে ৬ নম্বর, এই ক্রমে)। Command ২.৫-এ।
>
> - **Simple rules:** action-এর পরে screenshot আর URL একদম না বদলালে, অথবা একই page-এ একই action তৃতীয়বার হলে failure ধরা হয়।
> - **WebFARM v3.4 (30 December):** trained assessor একবারে একটা step দেখে, তাই একই কাজ বারবার করলে ধরতে পারে না (TED scroll, IETF menu)। তাই ৩–৬ নম্বরে assessor-এর সাথে একটা নিয়ম যোগ হয়েছে: একই page-এ একই action তৃতীয়বার হলে failure (`repeat_rule: 3`)। ১ আর ২ নম্বর আগের মতোই। Development task-এর log দেখে ঠিক করা, held-out-এর ফল দেখার আগে।
> - **Guard বন্ধ থাকলে** fail করা action আটকানো হয় না, তবে recovery option-এর তালিকায় দেখানোও হয় না। Note-এর "will be blocked" লাইন বাদ যায়।
> - **Memory:** প্রতিটা configuration-এর আলাদা folder, `memory/<system>`।
> - **16 GB GPU:** `--backend qwen25_shared` দিতে হবে (agent আর assessor একই model copy ব্যবহার করে)। একটা agent-এর ৬টা configuration একই backend-এ চলবে।

### ২.২ Task

| Split | এখন | নতুন | মোট |
|---|---|---|---|
| Development | 20 | 0 | 20 |
| Held-out | 22 | 50 | 72 |
| **মোট** | **42** | **50** | **92** |

**নতুন 50টা task বানানোর নিয়ম:**

- [x] সবগুলো **held-out**। এগুলো দেখে system-এর কিছু বদলানো যাবে না।
- [x] আলাদা ধরনের website, আর form, filter, search ও multi-page কাজ মেশানো। শুধু সহজ navigation না।
- [x] কিছু task একই শুরুর page থেকে (প্রতি page-এ 2–3টা), যাতে experience memory ব্যবহারের সুযোগ পায়।
- [x] Login, payment, CAPTCHA বা ব্যক্তিগত তথ্য লাগে এমন site বাদ।
- [x] প্রতিটা task-এর স্পষ্ট লক্ষ্য আর completion rule থাকবে।
- [x] প্রতিটা rule হাতে যাচাই: সঠিক page-এ মেলে, শুরুর page-এ মেলে না।
- [x] পুরনো 42টা task-এর কোনোটার নকল না।

**হয়ে গেছে (30 December):** `configs/eval/task2/web_tasks_v3.json` = পুরনো 42টা (একটুও বদলায়নি) + নতুন 50টা। 21টা নতুন site, সব dataset-এর val/test domain থেকে। ধরন: navigation 18, multi-page 17, filter 6, form 5, search 4। Form task-এর জন্য rule-এ নতুন শর্ত `query` যোগ হয়েছে: submit করা value-গুলো ঠিকানার `?`-এর পরের অংশে থাকতে হবে। পুরনো 42টা task-এর rule আগের মতোই। Sign-up, contact, order বা login form নেওয়া হয়নি।

### ২.৩ PC-তে সব আছে কিনা দেখো

**PC 4 setup:** PC 3 থেকে দরকারি folder গুলো SSD বা network দিয়ে কপি করা সবচেয়ে সহজ। এটা কাজ করবে যদি দুই PC একই ধরনের হয়, আর username ও folder-এর path একই থাকে। না হলে environment নতুন করে বানাতে হবে।

দুই PC-তেই এটা চালাও। প্রতিটা জিনিসের পাশে OK বা MISSING দেখাবে।

```bash
cd /home/aiub/kiyas/webagent
for p in \
  .venv/bin/python \
  .task2-assets/browser-use-env/bin/python \
  .task2-assets/seeact-env/bin/python \
  .task2-assets/external/SeeAct \
  .task1-assets/Qwen2.5-VL-7B-Instruct \
  /home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python \
  /home/aiub/kiyas/table2-inputs/miniwob-browsers/chromium-1117/chrome-linux/chrome \
  /home/aiub/kiyas/table2-evidence/p4-qwen25-embeddings-v1/manifest.json \
  /home/aiub/kiyas/webagent_full/data/original/final_data_set_40k/images \
  /home/aiub/kiyas/webagent_comparison/outputs/model_comparison/qwen25vl_7b_gold_v2_8_dgx/seed_42/full/checkpoints/Y_QWEN25VL_7B_GOLD_V2_8_DGX_FULL_SEED42/best_e0_outcome-mcc0.678.ckpt
do [ -e "$p" ] && echo "OK       $p" || echo "MISSING  $p"; done
```

- PC 3-তে শুধু Browser Use চলবে, তাই `seeact-env` আর `external/SeeAct` সেখানে MISSING হলে Browser Use আটকাবে না। তখন নিচের পরীক্ষায় শুধু `--systems A C` দাও।
- `final_data_set_40k/images` folder-টা থাকতে হবে। Live run নিজের screenshot ব্যবহার করে, তাই পুরো 25 GB dataset সম্ভবত লাগবে না। এটা code পড়ে বলা, চালিয়ে দেখা হয়নি।
- অন্য কিছু MISSING থাকলে list-টা কপি করে রাখো।

### ২.৪ ছোট পরীক্ষা (সব OK হলে)

পুরনো চারটা system দিয়ে 1টা task, মোট 4 episode। এটা শুধু PC ঠিক আছে কিনা দেখার জন্য, **paper-এর result না।**

```bash
PYTHONPATH=src:scripts .task2-assets/browser-use-env/bin/python scripts/compare_agents.py freeze --out .task2-assets/comparison/smoke-20261230 --repeats 1 --tasks wikipedia-wiki-alan-turing --systems A C S T
```
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src:scripts systemd-inhibit --what=shutdown:sleep .task2-assets/browser-use-env/bin/python -u scripts/compare_agents.py run .task2-assets/comparison/smoke-20261230
```

শেষে 4টা episode-এর প্রতিটায় `completed=True` বা `completed=False` দেখালে PC ঠিক আছে। `INFRASTRUCTURE ERROR` এলে message-টা কপি করে রাখো।

### ২.৫ Run-এর নিয়ম

নতুন 50 task যোগ হওয়ার **পরে** freeze করতে হবে। SeeAct-এর জন্য `--agent seeact`; GPU 16 GB-র বেশি হলে `--backend` বাদ দেওয়া যায়।

```bash
PYTHONPATH=src .task2-assets/browser-use-env/bin/python scripts/compare_agents.py freeze --out .task2-assets/comparison/six-browser-use --repeats 2 --agent browser_use --backend qwen25_shared
```
```bash
PYTHONPATH=src systemd-inhibit --what=shutdown:sleep .task2-assets/browser-use-env/bin/python -u scripts/compare_agents.py run .task2-assets/comparison/six-browser-use
```
```bash
PYTHONPATH=src .task2-assets/browser-use-env/bin/python scripts/compare_agents.py report .task2-assets/comparison/six-browser-use
```

**PC 4 (SeeAct):** আগে 1টা development task-এ ছোট পরীক্ষা, 6 episode। এটা result না। SeeAct-এর configuration ২–৫ এখনো কোনো আসল website-এ চলেনি, তাই এটা বাদ দেওয়া যাবে না।

```bash
PYTHONPATH=src .task2-assets/browser-use-env/bin/python scripts/compare_agents.py freeze --out .task2-assets/comparison/pilot-seeact --repeats 1 --agent seeact --tasks epa-climate-change --backend qwen25_shared
```
```bash
PYTHONPATH=src systemd-inhibit --what=shutdown:sleep .task2-assets/browser-use-env/bin/python -u scripts/compare_agents.py run .task2-assets/comparison/pilot-seeact
```

কোনো `INFRASTRUCTURE ERROR` না এলে আসল run:

```bash
PYTHONPATH=src .task2-assets/browser-use-env/bin/python scripts/compare_agents.py freeze --out .task2-assets/comparison/six-seeact --repeats 2 --agent seeact --backend qwen25_shared
```
```bash
PYTHONPATH=src systemd-inhibit --what=shutdown:sleep .task2-assets/browser-use-env/bin/python -u scripts/compare_agents.py run .task2-assets/comparison/six-seeact
```

মূল তুলনা ৬ বনাম ১। Secondary: ৬ বনাম ২, ৩, ৪, ৫, আর ৫ বনাম ২ (trained model বনাম simple rules; এই দুইটায় শুধু failure কে ধরে সেটাই আলাদা)। এই পাঁচটায় একসাথে Holm correction।

- [ ] Task list, repeat আর analysis-এর নিয়ম **run শুরুর আগেই** freeze। Result দেখে task যোগ বা বাদ দেওয়া যাবে না।
- [ ] দুই PC-তে একই commit, একই actor (Qwen2.5-VL-7B-Instruct), একই trained checkpoint, 15 step limit।
- [ ] একটা agent-এর ৬টা configuration একই PC-তে, একই সময়ে পাশাপাশি চলবে।
- [ ] Memory-ওয়ালা প্রতিটা configuration নিজের আলাদা, খালি memory দিয়ে শুরু।
- [ ] Run শুরুর পরে code বা setting বদলানো যাবে না।
- [ ] ওই PC-তে একই সময়ে অন্য GPU কাজ চলবে না।
- [ ] Development 20 আর held-out 72 আলাদা করেও report হবে। মূল প্রমাণ held-out।
- [ ] p-value task level-এ হিসাব হবে, episode level-এ না।

### ২.৬ সময় কমাতে চাইলে

Unseen test শেষ হলে PC 1 আর PC 2-তেও live run ভাগ করা যায়, তবে আগে সেখানে agent-এর environment বসাতে হবে। ভাগ হবে **task ধরে, configuration ধরে না**: প্রতিটা PC নিজের ভাগের task-এ ৬টা configuration-ই চালাবে। একই শুরুর page-এর task গুলো একই PC-তে থাকবে। এই ভাগও run শুরুর আগেই ঠিক করতে হবে।

---

## ৩. দিন শেষে checklist

- [ ] PC 1: InternVL JSON তৈরি, আলাদা branch-এ push
- [x] PC 2: Qwen2-VL-2B JSON তৈরি, আলাদা branch-এ push (run 1 November, push 30 December)
- [ ] PC 3 আর PC 4: ২.৩-এর OK/MISSING list
- [ ] PC 3 আর PC 4: ছোট পরীক্ষার result
- [ ] যেকোনো error message কপি করা

## ৪. এরপর

- [ ] দুইটা test JSON যাচাই, তিন মডেলের validation আর test score এক টেবিলে
- [x] ৪টা ablation configuration-এর code push করা (30 December)
- [x] 50টা নতুন held-out task বানানো আর যাচাই (30 December)
- [ ] দুই PC-তে freeze করা
- [ ] 92 task × 2 বার, ৬টা configuration, দুই agent-এ run
- [ ] Task level-এ analysis
- [ ] সব result paper-এ যোগ করা
