# ল্যাবের কাজের plan: 30 December 2026

তিনটা PC-তে একসাথে কাজ চলবে।

| PC | কাজ | অবস্থা |
|---|---|---|
| **PC 1** (DGX) | InternVL3.5-8B: unseen test evaluation | চালানোর জন্য তৈরি |
| **PC 2** (DGX) | Qwen2-VL-2B: unseen test evaluation | চালানোর জন্য তৈরি |
| **PC 3** (অন্য ল্যাব) | Qwen2.5-VL-7B দিয়ে ৪টা ablation configuration, তারপর 108টা নতুন task | **Code আর নতুন task এখনও তৈরি হয়নি**, আগে শুধু PC পরীক্ষা |

**Live evaluation-এর লক্ষ্য: মোট 150 task** (পুরনো 42 + নতুন 108)। বিস্তারিত ২.৬-এ।

Branch, তিন PC-তেই: `table2/lab-handoff-20260913`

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

**এটা training না।** Save করা checkpoint দিয়ে 7,855টা unseen test record-এ শুধু evaluation।

যে PC-তে যে মডেল train হয়েছিল, সেই PC-তেই সেটা চালানো সবচেয়ে সহজ। Checkpoint আর base model সেখানে আগে থেকেই থাকার কথা।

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

## ২. PC 3: ablation আর 150 task (Qwen2.5-VL-7B)

### ২.১ কোনগুলো বাকি

Ablation চলবে পুরনো 42 task-এ। দুই agent-এই (Browser Use আর SeeAct), 42 task × 2 বার = প্রতিটায় 84 episode।

| # | Configuration | Browser Use | SeeAct |
|---|---|---|---|
| ১ | Agent alone | ✅ 61/84 | ✅ 52/84 |
| ২ | Agent + simple rules (trained model ছাড়া) | ⬜ | ⬜ |
| ৩ | Assessor + guidance (guard আর memory বন্ধ) | ⬜ | ⬜ |
| ৪ | Full WebFARM, guard ছাড়া | ⬜ | ⬜ |
| ৫ | Full WebFARM, memory ছাড়া | ⬜ | ⬜ |
| ৬ | Full WebFARM | ✅ 72/84 | ✅ 69/84 |

বাকি ৪টার আনুমানিক সময়: **28–38 ঘণ্টা**, model load আর rerun বাদে। একদিনে শেষ হবে না। Run থামিয়ে পরে আবার চালানো যায়।

> **⚠️ ২ থেকে ৫ নম্বরের code এখনও লেখা হয়নি।** `scripts/compare_agents.py` এখন শুধু A, C, S, T চালাতে পারে। Code push হলে চালানোর command এখানে যোগ হবে।

### ২.২ এই PC-তে সব আছে কিনা দেখো

আগের live run যে PC-তে হয়েছিল, সেটাই ব্যবহার করা সবচেয়ে ভালো। নিচের command প্রতিটা জিনিসের পাশে OK বা MISSING দেখাবে।

```bash
cd /home/aiub/kiyas/webagent
for p in \
  .venv/bin/python \
  .task2-assets/browser-use-env/bin/python \
  .task2-assets/seeact-env/bin/python \
  .task2-assets/comparison/web-v3/plan.json \
  .task2-assets/comparison/web-v5-seeact-ours/plan.json \
  .task1-assets/Qwen2.5-VL-7B-Instruct \
  /home/aiub/kiyas/table2-envs/miniwob-feasibility/bin/python \
  /home/aiub/kiyas/table2-inputs/miniwob-browsers/chromium-1117/chrome-linux/chrome \
  /home/aiub/kiyas/table2-evidence/p4-qwen25-embeddings-v1/manifest.json \
  /home/aiub/kiyas/webagent_comparison/outputs/model_comparison/qwen25vl_7b_gold_v2_8_dgx/seed_42/full/checkpoints/Y_QWEN25VL_7B_GOLD_V2_8_DGX_FULL_SEED42/best_e0_outcome-mcc0.678.ckpt
do [ -e "$p" ] && echo "OK       $p" || echo "MISSING  $p"; done
```

কিছু MISSING থাকলে list-টা কপি করে রাখো। নতুন PC হলে আগে setup লাগবে।

### ২.৩ ছোট পরীক্ষা (সব OK হলে)

পুরনো চারটা system দিয়ে 1টা task, মোট 4 episode। এটা শুধু PC ঠিক আছে কিনা দেখার জন্য, **paper-এর result না।**

```bash
PYTHONPATH=src:scripts .task2-assets/browser-use-env/bin/python scripts/compare_agents.py freeze --out .task2-assets/comparison/smoke-20261230 --repeats 1 --tasks wikipedia-wiki-alan-turing --systems A C S T
```
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src:scripts systemd-inhibit --what=shutdown:sleep .task2-assets/browser-use-env/bin/python -u scripts/compare_agents.py run .task2-assets/comparison/smoke-20261230
```

শেষে 4টা episode-এর প্রতিটায় `completed=True` বা `completed=False` দেখালে PC ঠিক আছে। `INFRASTRUCTURE ERROR` এলে message-টা কপি করে রাখো।

### ২.৪ Ablation চালানোর সময় যা এক থাকবে

- একই 42 task (`configs/eval/task2/web_tasks_v2.json`), 2 repeat, 15 step limit
- একই actor (Qwen2.5-VL-7B-Instruct) আর একই trained checkpoint
- Memory-ওয়ালা প্রতিটা configuration নিজের আলাদা, খালি memory দিয়ে শুরু
- Run শুরুর পরে code বা setting বদলানো যাবে না
- ওই PC-তে একই সময়ে অন্য GPU কাজ চলবে না

### ২.৫ ঐচ্ছিক: Full WebFARM আবার চালানো

৬ নম্বরের result অক্টোবরের। এখন আবার চালালে বোঝা যাবে website বদলেছে কিনা। দুই agent মিলে আনুমানিক 7 ঘণ্টা। সিদ্ধান্ত এখনও হয়নি।

---

### ২.৬ 150 task-এর পরিকল্পনা

| অংশ | Task | কী চলবে (দুই agent, 2 বার করে) | Episode | আনুমানিক সময় |
|---|---|---|---|---|
| ক. Ablation | পুরনো 42 | বাকি ৪টা configuration | 672 | 28–38 ঘণ্টা |
| খ. নতুন held-out | নতুন 108 | শুধু Agent alone আর Full WebFARM | 864 | প্রায় 42 ঘণ্টা |
| **মোট** | **150** | | **1,536** | **70–80 ঘণ্টা** |

- সময়টা অক্টোবরের run থেকে আন্দাজ। Model load, rerun আর লম্বা task-এর বাড়তি সময় এর বাইরে।
- PC দিন-রাত চললে প্রায় 3–4 দিন। দিনে 6–7 ঘণ্টা চললে প্রায় 11–13 দিন।

**Task-এর ভাগ:**

| Split | এখন | নতুন | মোট |
|---|---|---|---|
| Development | 20 | 0 | 20 |
| Held-out | 22 | 108 | 130 |
| **মোট** | **42** | **108** | **150** |

**নতুন 108টা task বানানোর নিয়ম:**

- [ ] সবগুলো **held-out**। এগুলো দেখে system-এর কিছু বদলানো যাবে না।
- [ ] আলাদা ধরনের website, আর form, filter, search ও multi-page কাজ মেশানো। শুধু সহজ navigation না।
- [ ] কিছু task একই শুরুর page থেকে (প্রতি page-এ 2–3টা), যাতে experience memory ব্যবহারের সুযোগ পায়।
- [ ] Login, payment, CAPTCHA বা ব্যক্তিগত তথ্য লাগে এমন site বাদ।
- [ ] প্রতিটা task-এর স্পষ্ট লক্ষ্য আর completion rule থাকবে।
- [ ] প্রতিটা rule হাতে যাচাই: সঠিক page-এ মেলে, শুরুর page-এ মেলে না।
- [ ] পুরনো 42টা task-এর কোনোটা আবার ব্যবহার হবে না।

**Run-এর নিয়ম:**

- [ ] Task list, repeat আর analysis-এর নিয়ম **run শুরুর আগেই** freeze। Result দেখে task যোগ বা বাদ দেওয়া যাবে না।
- [ ] নতুন 108 task-এ Agent alone আর Full WebFARM পাশাপাশি একই সময়ে চলবে।
- [ ] Browser Use আর SeeAct-এর run আলাদা folder-এ, প্রতিটার memory আলাদা আর শুরুতে খালি।
- [ ] পুরনো 42 আর নতুন 108-এর result আলাদা করেও report হবে, run-এর তারিখসহ।
- [ ] p-value task level-এ হিসাব হবে, episode level-এ না।

---

## ৩. দিন শেষে checklist

- [ ] PC 1: InternVL JSON তৈরি, আলাদা branch-এ push
- [ ] PC 2: Qwen2-VL-2B JSON তৈরি, আলাদা branch-এ push
- [ ] PC 3: ২.২-এর OK/MISSING list
- [ ] PC 3: ছোট পরীক্ষার result
- [ ] যেকোনো error message কপি করা

## ৪. এরপর

- [ ] দুইটা test JSON যাচাই, তিন মডেলের validation আর test score এক টেবিলে
- [ ] ৪টা ablation-এর code লেখা, test করা, push করা
- [ ] পুরনো 42 task-এ ablation run
- [ ] 108টা নতুন held-out task বানানো, যাচাই আর freeze করা
- [ ] নতুন 108 task-এ Agent alone আর Full WebFARM run
- [ ] Task level-এ analysis (150 task)
- [ ] সব result paper-এ যোগ করা
