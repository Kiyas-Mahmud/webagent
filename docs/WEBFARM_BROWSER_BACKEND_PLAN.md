# WebFARM Browser — backend implementation plan (Phase C: live agent, fast)

Status: plan, 2026-11-12. Supersedes §9 phases C/C2/D of `docs/WEBFARM_BROWSER_PLAN.md` for the
live backend; that document stays the reference for the event schema, API and UI. Deployment:
`docs/WEBFARM_BROWSER_DEPLOY_PLAN.md`.

Goal: WARD runs real tasks in a real Chromium page from the UI, with WebFARM (P1 detection,
recovery, P4 memory) attached, **at interactive speed**: a step in single-digit seconds instead of
~35 s.

## 0. Order changed by the author (2026-11-12): working first, then fast and strong

**C-W (done first): a working live agent on the existing models**, before C0's serving work.
The research pipeline that ran the 84 WebFARM episodes is reused as is; only the task source and
the UI hook-up are new:

| Piece | File | Notes |
|---|---|---|
| Live runner | `src/webfarm_browser/live_runner.py` | Browser Use env; loads the model worker once (~7 min); runs tasks with the unchanged `live.episode()` (system C, v3.3, experience memory in `<home>/memory`); one task at a time; stop cancels the episode; workers serialised so a stopped call cannot interleave |
| Live browser worker | `src/webfarm_browser/live_web_worker.py` | `web_worker` contract on any start URL; persistent profile `<home>/profile`; no hidden scorer (episodes end when the agent says done, on the step budget, or on stop) |
| Incremental translation | `src/webfarm_browser/translate.py` | `EpisodeTranslator`: records -> events as they settle; replay now uses it too (golden unchanged; growing-directory test reproduces the replay exactly) |
| Server | `src/webfarm_browser/live.py`, `server.py` | `LiveRunner` (process, health `live_state`), `LiveSession` (start, stream, stop); WS `start {goal}`; start page = a site named in the task, else `WEBFARM_START_URL` (default Bing) |
| Answer repair | `src/webfarm_browser/repair.py` | renames a class-named action (`DoneAction`) to its schema key (`done`), taken from Browser Use's schema; logged in `actor-*-raw.json`; product-only |
| UI | `ui/` | typing a task starts a live run; "WARD loading…/ready" status; stop = composer button |

**Live browser (2026-11-12, author: "the page should be shown live; when the agent is off, the browser
should be usable").** `src/webfarm_browser/cdp.py` `BrowserHost`: the server launches one headless
Chromium for its lifetime (persistent profile), follows the newest tab, streams it with
`Page.startScreencast` (JPEG frames as binary WebSocket messages), and forwards the user's mouse,
wheel, keys, paste, address bar (URL or search; only http/https) and Back/Forward/Reload — refused
while WARD drives. The agent's worker attaches to the same Chromium over CDP and starts on the
user's page unless the task names a site. Viewport = the UI panel's size while the user browses,
pinned to 1280×720 while WARD drives (the size P1 was trained on; headless Chromium's own viewport
was 1280×633). Runner shutdown kills its process group (an orphaned model worker was found).

First live run (2026-11-12, "Search en.wikipedia.org for Alan Turing and open his article."):
reached `https://en.wikipedia.org/wiki/Alan_Turing` in 2 executed steps, then the actor wrote
`{"DoneAction": …}` instead of `{"done": …}` five times (≈55 s each) and Browser Use stopped on
`native_max_failures` → the repair above. The research runs hid this slip because the hidden scorer
ended episodes on the target URL.

## 1. Where the time goes today (measured)

From the 84 system-C episodes and 790 actor calls of the frozen web-v3 run
(`.task2-assets/comparison/web-v3/episodes/*`, `actor-*-raw.json` `latency_seconds`/`token_count`,
file write times):

| Stage | p50 | p90 | Notes |
|---|---:|---:|---|
| **Actor call** (Qwen2.5-VL-7B, bitsandbytes 4-bit, HF `generate`) | **34.4 s** | 53.0 s | 122 output tokens p50 (143 p90) at **3.55 tok/s** |
| Actor prompt | — | — | ~22k-char system prompt + ~12k-char page state + 1 screenshot (1280×720) + output schema ≈ 9–12k input tokens |
| P1 assessment | 1.24 s | 1.99 s | already overlapped with the next page capture |
| P4 memory query (on confident failures) | 0.82 s | 0.83 s | a second forward pass of the same checkpoint |
| Recovery option pick (short answer) | 0.46 s | 0.63 s | |
| **Whole step (system C)** | **34.9 s** | 52.9 s | elapsed ÷ agent steps |

**The actor's decode is ~98 % of the step.** Bitsandbytes 4-bit dequantises weights on every matmul
and HF `generate` runs eager, without CUDA graphs or a KV-cache-aware server. Everything else on the
critical path is ~1–2 s.

## 2. Speed targets (gates, measured by the benchmark in §4)

| Metric | Today | Target | Gate |
|---|---:|---:|---|
| Actor decode | 3.55 tok/s | ≥ 25 tok/s | benchmark, recorded prompts |
| Actor call (full prompt) p50 / p90 | 34.4 / 53.0 s | ≤ 6 / ≤ 9 s | benchmark |
| Step p50 / p90 (live, WebFARM on) | 34.9 / 52.9 s | ≤ 8 / ≤ 12 s | live timing spans |
| Extra wait on a confident failure | ~2.1 s | ≤ 1.5 s | live timing spans |
| Click → visible in the UI | n/a | < 300 ms | screencast + `step.executed` event |
| Task start with warm models | n/a | < 5 s | live |
| Invalid actor outputs | 53 error files across web-v3/v5 | 0 | structured (schema-guided) decoding |

Targets are engineering goals for the product. They are **not** paper results: Table 1/2 numbers stay
the frozen 4-bit runs.

## 3. Architecture (live)

```
Nuxt UI ──WS/REST──► webfarm server (FastAPI, asyncio; Browser Use 0.13.10 in-process)
                      ├─ LiveSession: adapted v3.3 loop + emit + controls + timing spans
                      ├─ VllmActor (Browser Use LLM): prompts built exactly as model_worker.native_messages
                      │      └── HTTP ─► actor service: vLLM (OpenAI API), WARD actor weights
                      ├─ AssessorClient ── UDS/HTTP ─► assessor service (PyTorch, checkpoint 71f867cc):
                      │                                 P1 outcome + recovery outcome + P4 memory, warm
                      ├─ BrowserHost: one Chromium, persistent profile, CDP (Playwright async)
                      │      └─ screencast (JPEG frames) + input forwarding for take-over
                      └─ Store (sessions, history, events, P4 experience store)
```

Three long-lived processes, all loaded once and kept warm: **actor service**, **assessor service**,
**server**. No per-task model loading, no per-call `torch.cuda.empty_cache()`, no subprocess
stdin/stdout hops on the hot path.

## 4. Work items, in order

### C0 — Benchmark harness and serving decision (first, no live browsing yet)

1. `scripts/webfarm_bench_actor.py`: loads N recorded actor requests (`actor-*-started.json` →
   `request`: system prompt, page state, inline screenshot, output schema, advice), builds the exact
   messages the evaluated system sent (port of `model_worker.native_messages`: contract text, guard
   rejection, recovery note placement unchanged), and replays them against a backend:
   `hf4bit` (current), `vllm` (OpenAI endpoint). Records TTFT, decode tok/s, total latency, output tokens.
2. Candidates, all from the same model family, served by NVIDIA's DGX vLLM container (§ deploy plan):
   - **A. bf16**, exact revision `Qwen/Qwen2.5-VL-7B-Instruct@cc59489…` (the evaluated weights);
   - **B. FP8**, same revision, vLLM on-the-fly quantisation;
   - **C. NVFP4**, `nvidia/Qwen2.5-VL-7B-Instruct-NVFP4` (NVIDIA's DGX Spark playbook model; check which
     upstream revision it was quantised from and record it).
   Common flags: CUDA graphs on, `--enable-prefix-caching`, `--max-model-len 16384`,
   `--limit-mm-per-prompt image=1`, single-sequence latency profile.
3. **Quality gate** (per candidate, 300 recorded prompts stratified over runs/sites, incl. recovery-note
   and option-choice prompts): valid JSON 100 % (with structured output); same action type as the
   recorded frozen-actor output ≥ 90 %; same target element ≥ 80 %; option-choice prompts same number
   ≥ 90 %. Exact agreement is not expected (4-bit NF4 vs other numerics); the gate catches a candidate
   that behaves differently, not one that is merely faster.
4. Decision rule: the **fastest candidate that passes the quality gate**. Record the numbers in
   `docs/WEBFARM_BROWSER_BACKEND_PLAN.md` §8 and `project_progress.md`.
5. Same harness for the assessor: replay recorded transitions (`assessment-*.json` → transition +
   images) through the assessor service and check **parity** with the recorded outputs (outcome label
   identical, P(failure) within 1e-3) before any assessor speed change.

Exit: a serving choice with measured speed and quality numbers.

### C1 — Services

1. **Actor service** = vLLM container with the chosen weights, served model name `ward-actor`,
   OpenAI API on `127.0.0.1:8001`, structured outputs (JSON schema) enabled.
2. **Assessor service** (`src/webfarm_browser/services/assessor.py`, project `.venv`): loads the
   selected checkpoint once (`Qwen25TransitionAssessor` + experience store), HTTP on a Unix socket
   (`/run/webfarm/assessor.sock`), endpoints `assess`, `assess_with_memory`, `memory_write`, `health`.
   Images are passed as files in a tmpfs directory (`/dev/shm/webfarm/<session>/`), not re-encoded.
   Warm-up forward pass at start. Keeps the 4-bit checkpoint as evaluated (parity-checked in C0.5).
3. `assess_with_memory`: one request that returns the P1 outcome and, when the step is a confident
   failure, the P4 memory key + store probability + retrieval. First version: two forwards inside one
   request (saves an IPC round trip and lets the server ask once). Later (C3): a shared-backbone pass
   if a parity test shows identical logits/embeddings.

Exit: both services start, report `ready` in `/api/health`, and pass the C0 parity/quality checks.

### C2 — Live session (the agent loop)

1. **`BrowserHost`** (`src/webfarm_browser/runtime/browser.py`): one Chromium per server (not per task),
   persistent profile (`~/.webfarm/profile`, mode 0700), viewport 1280×720 (the evaluated size), CDP on
   `127.0.0.1` only. Page facts reuse `web_worker.page_facts` logic (ported to Playwright async).
   Screenshot for the assessor: PNG (as trained). Screencast for the UI: CDP `Page.startScreencast`
   JPEG q≈60, ≤ 10 fps, acked per frame, sent as binary WebSocket frames.
2. **`VllmActor`** (`runtime/actor.py`): the Browser Use custom-LLM interface of
   `native_model.LocalInternVL` (guard, ≤ 2 regenerations, recovery-option choice, advice/note, overlap
   with the pending assessment) on the vLLM endpoint instead of the stdin worker. Same prompts; the
   option choice uses guided choice (`0..n`), so it can only answer a valid number.
3. **`LiveSession`** (`runtime/session.py`): the v3.3 loop adapted from `live.episode()`:
   no hidden scorer; ends on the actor's `done` → `done.claim`; control checkpoint before each step
   (pause, stop, take-over); `emit()` at every point the research loop writes a record; the same per-step
   records written to the session directory (asynchronously, off the hot path).
4. Pointer/box/scroll/key in `step.executed` from Browser Use's result metadata (as in replay), bbox from
   the interacted element; the UI cursor already consumes these.
5. Commands wired to the UI: `start`, `stop` (the composer button), `pause`/`resume` (page pill),
   `hint`, `confirm_done`. Take-over and approval follow in C4.
6. **Start page and search — by interaction, no search API** (author decision 2026-11-12). The agent
   finds things the way a person does: it types into a website's own search box, presses Enter and opens
   results. If the task names a site or URL, the session starts there; otherwise it starts on a search
   engine's home page (configurable, default in settings) and the agent searches there. When the user types
   a search into the address bar, the search engine's results page opens in the tab, as in Chrome. Search
   engines may show a CAPTCHA to an automated browser (DuckDuckGo did in the research runs): that triggers
   the C4 hand-over ("please solve this, then Continue") and the agent carries on. No search API key is used.

Exit: 10 tasks from `web_tasks_v2.json` run live from the UI end to end; the event stream matches the
schema; recovery notes/options appear as in the research logs.

### C3 — Speed pass (measure → change one thing → re-measure)

Every change ships only with before/after timing spans from the same 10-task set:

| # | Change | Expected effect | Risk / check |
|---|---|---|---|
| S1 | Serving choice from C0 | decode 3.55 → ≥ 25 tok/s; actor call ~34 s → ≤ 6 s | quality gate (C0.3) |
| S2 | Prefix caching on the constant system prompt (~5.5k tokens) | lower TTFT | none (exact) |
| S3 | Structured output (JSON schema of Browser Use's `AgentOutput`) | no invalid outputs, no retries | grammar overhead small; measure |
| S4 | Parallel failure path: page facts ‖ P4 query (`asyncio.gather`) | failure wait ~2.1 s → ~1.3 s | none |
| S5 | Settle policy: `domcontentloaded` + 400 ms network-quiet, cap 3 s (instead of `load` up to 30 s) | removes long tails on slow sites | assess on the settled screenshot only |
| S6 | Records/screenshots written asynchronously; no per-call `empty_cache` | tens–hundreds of ms per step | none |
| S7 | n-gram (prompt-lookup) speculative decoding in vLLM — actor output copies element text/indices from the prompt | 1.3–2× decode | check multimodal support in the pinned vLLM; same quality gate |
| S8 | Shorter actor output: Browser Use `flash_mode` (memory + action only) | ~122 → ~50 tokens | **changes the prompt vs the evaluated agent**: product-only, opt-in "WARD Fast", quality gate + 10-task A/B |
| S9 | Assessor in bf16 with merged LoRA, `torch.compile` | 1.2 s → < 0.5 s | must pass assessor parity (C0.5); otherwise keep 4-bit |

Not planned: a different/smaller actor model. It would change WARD's behaviour beyond what the quality
gate can vouch for; only considered if S1–S7 miss the targets.

Exit: §2 targets met on the 10-task set, or a written explanation of the remaining gap.

### C4 — Interaction and safety

Approval gate inside the guard hook (irreversible actions), hand-over for sign-in/CAPTCHA/payment,
take-over with input forwarding, done-claim confirm/continue with a hint, persistent P4 store across
sessions (as in `WEBFARM_BROWSER_PLAN.md` §7). Each with a fixture test page.

### C5 — Hardening

Timeouts with clean recovery (actor > 30 s, assessor > 10 s → `error` event, session paused, not
crashed), service restarts without losing the session log, one active session at a time with a queue,
`/api/metrics` (step and stage latency histograms), soak test: 30 tasks back to back without a restart.

## 5. Timing spans (built in from C2)

Every step emits a `timing` event (and logs it): `capture` (Browser Use DOM + screenshot),
`actor.ttft`, `actor.decode`, `actor.tokens`, `execute`, `settle`, `assess` (async), `failure_path`
(facts + memory, when triggered), `option_choice`, `step_total`. The UI's technical-details view shows
them; `/api/metrics` aggregates p50/p90.

## 6. Code layout (new code only)

```
src/webfarm_browser/
  runtime/   browser.py  actor.py  session.py  safety.py  timing.py
  services/  assessor.py  (runs in the project .venv)
  server.py  events.py  replay.py  store.py  favicons.py   (existing)
scripts/     webfarm_bench_actor.py  webfarm_bench_assessor.py
tests/webfarm_browser/  test_actor_prompts.py  test_session_controls.py  test_timing.py  ...
```

Frozen research code (`src/web_agent/eval/task2/*`, `src/web_agent/memory/*`) is imported, never
edited. `tests/task2` must keep passing.

## 7. Tests

- Prompt parity: `VllmActor` builds byte-identical message text to `model_worker.native_messages` for
  recorded requests (images compared by hash).
- Assessor parity: recorded transitions → identical outcome labels, P(failure) within 1e-3.
- Session controls with fake actor/assessor/browser: pause, stop, done-claim, timeouts, hint.
- Live smoke (manual, GPU): 10 tasks, timing report attached to the progress log.

## 8. Results (to be filled in by C0 and C3)

| Candidate | decode tok/s | actor p50 / p90 | quality gate | chosen |
|---|---:|---:|---|---|
| HF 4-bit (today) | 3.55 | 34.4 / 53.0 s | reference | — |
| A. bf16 | | | | |
| B. FP8 | | | | |
| C. NVFP4 | | | | |

## 9. Timeline (graduation December 2026)

| Phase | Dates |
|---|---|
| C0 benchmark + serving decision | Nov 13–15 |
| C1 services | Nov 16–17 |
| C2 live session | Nov 18–21 |
| C3 speed pass | Nov 22–24 |
| C4 interaction & safety | Nov 25–28 |
| C5 hardening + deploy (see deploy plan) | Nov 29 – Dec 2 |

## 10. Risks

| Risk | Mitigation |
|---|---|
| vLLM image/kernels on GB10 (SM 12.1) | NVIDIA's DGX vLLM container; candidates A/B/C give fallbacks; bf16 needs no special kernels |
| Faster serving changes WARD's choices | C0 quality gate on recorded prompts + 10-task A/B before switching |
| GPU shared with research runs | caps on vLLM memory; the browser is not run during frozen/locked runs (deploy plan §7) |
| Browser Use internals | pinned 0.13.10 as in the research runs |
| Product numbers mistaken for paper numbers | all live/product timings are labelled engineering measurements |
