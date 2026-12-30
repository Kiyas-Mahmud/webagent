# WebFARM Browser — deployment plan (lab DGX, GB10)

Status: plan, 2026-11-12. Implementation: `docs/WEBFARM_BROWSER_BACKEND_PLAN.md`.
Target: the AIUB lab machine that already runs the research (one node, one user at a time), reached
from a laptop. Not a public internet service: the agent drives a real browser that can hold the user's
logins.

## 1. The machine (checked 2026-11-12)

| Item | Value |
|---|---|
| GPU | NVIDIA GB10 (DGX Spark class), compute capability 12.1, driver 580.173 |
| Memory | 121 GB unified (CPU and GPU share it) |
| CPU / arch | 20 cores, **aarch64** |
| OS | Ubuntu 24.04.4, systemd 255 |
| CUDA / torch | CUDA 13.0, torch 2.13.0+cu130, transformers 4.57.6 |
| Containers | Docker 29.2; `nvidia-ctk` installed, CDI spec `/var/run/cdi/nvidia.yaml`; user in `docker`, `sudo` |
| Disk | 3.3 TB free |
| Cached weights | `Qwen/Qwen2.5-VL-7B-Instruct` in `/home/aiub/kiyas/webagent_comparison/hf_cache` |

## 2. What runs where

| Service | Runs as | Environment | Listens on | Memory budget |
|---|---|---|---|---:|
| **actor** — vLLM, WARD actor weights | Docker container `webfarm-actor` | `nvcr.io/nvidia/vllm:<tag>-py3` (DGX/aarch64 build, pinned by digest) | `127.0.0.1:8001` | ≤ 30 GB (`--gpu-memory-utilization` set from §5) |
| **assessor** — P1/P4 checkpoint `71f867cc…` | systemd user unit `webfarm-assessor` | project `.venv` (torch 2.13, bnb 0.50, peft 0.20) | Unix socket `/run/user/<uid>/webfarm/assessor.sock` | ~12 GB |
| **server** — FastAPI + Browser Use + UI | systemd user unit `webfarm-server` | `.task2-assets/webfarm-env` + `browser-use==0.13.10` (pinned as in the research env) | `127.0.0.1:8000` | ~2 GB |
| **Chromium** — one instance, persistent profile | child of the server | Playwright Chromium (as in the research runs) | CDP on `127.0.0.1` only | ~3–5 GB |
| **UI** | static files | built with `npm run generate`, served by the server | — | — |

Total ≈ 50 GB, leaving > 60 GB for the OS and for research jobs. Only the server port is ever
reachable from outside the machine, and only through SSH.

The upstream (x86) vLLM image does not run on this aarch64 machine; NVIDIA's DGX vLLM container does
([NVIDIA DGX Spark vLLM playbook](https://build.nvidia.com/spark/vllm)).

## 3. One-time setup

```bash
# 0. Code
cd /home/aiub/kiyas/webagent && git fetch && git switch webfarm-browser && git pull

# 1. GPU containers: verify CDI works (no install needed if this prints the GB10)
docker run --rm --device nvidia.com/gpu=all nvcr.io/nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi

# 2. Actor image: pull NVIDIA's DGX vLLM build and pin it by digest in deploy/actor.env
docker pull nvcr.io/nvidia/vllm:<tag>-py3
docker inspect --format '{{index .RepoDigests 0}}' nvcr.io/nvidia/vllm:<tag>-py3

# 3. Server environment: add Browser Use (same pin as the research env) to webfarm-env
.task2-assets/webfarm-env/bin/pip install browser-use==0.13.10   # resolve against
#    .task2-assets/browser-use-dependency-plan.json; record the freeze in deploy/webfarm-env.lock

# 4. UI
cd ui && npm ci && npm run generate && cd ..

# 5. Runtime directories
mkdir -p ~/.webfarm && chmod 700 ~/.webfarm      # sessions, memory store, browser profile
```

## 4. Configuration (`deploy/`, in the repo; no secrets)

```
deploy/
  actor.env                 IMAGE=nvcr.io/nvidia/vllm@sha256:…   MODEL=<chosen in C0>   GPU_MEM=0.25
  webfarm-actor.service     docker run (see §4.1), Restart=on-failure
  webfarm-assessor.service  .venv python -m webfarm_browser.services.assessor
  webfarm-server.service    webfarm-env python -m webfarm_browser --port 8000
  webfarm.target            groups the three; `systemctl --user start webfarm.target`
  webfarm-env.lock          pip freeze of the server env
  Makefile                  install / start / stop / status / logs / release / rollback
```

### 4.1 Actor container command (shape; flags finalised by C0)

```bash
docker run --name webfarm-actor --rm --device nvidia.com/gpu=all --ipc=host \
  -p 127.0.0.1:8001:8000 \
  -v /home/aiub/kiyas/webagent_comparison/hf_cache:/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  "$IMAGE" vllm serve "$MODEL" \
    --served-model-name ward-actor \
    --max-model-len 16384 --limit-mm-per-prompt '{"image":1}' \
    --enable-prefix-caching --gpu-memory-utilization "$GPU_MEM" \
    --max-num-seqs 2
```

`HF_HUB_OFFLINE=1` after the first download: the demo must not depend on Hugging Face being reachable.
The revision actually served is recorded in `/api/health`.

### 4.2 Secrets and tokens

- `WEBFARM_TOKEN`: generated at install into `~/.config/webfarm/token` (mode 600), read by the
  server unit via `EnvironmentFile=`. Never committed. Rotate with `make rotate-token`.
- `HF_TOKEN` only if a gated download is needed; not stored in units.

## 5. Start, health, warm-up

Order (systemd dependencies): **assessor** and **actor** → **server**.

1. Assessor loads the checkpoint, verifies its SHA-256 against `71f867cc…`, runs one warm-up forward
   pass, then reports `ready`.
2. Actor: vLLM loads weights and captures CUDA graphs; the server sends one warm-up request with a
   recorded prompt (pre-fills the prefix cache with the constant system prompt).
3. Server starts Chromium with the persistent profile, then reports healthy.

`GET /api/health` → `{actor: ready|loading|down, assessor: …, browser: …, warm: bool, versions: {…}}`.
The UI shows "Agent ready" only when all three are ready and warm; otherwise it stays in replay mode
(recorded runs still work, so a demo never shows a dead screen).

Memory budget check at start: the server refuses to start a live session if free unified memory
< 16 GB (the same guard the research worker uses), and says so in the UI.

## 6. Access from a laptop

```bash
ssh -N -L 8000:127.0.0.1:8000 aiub@<lab-host>
# then open http://127.0.0.1:8000/?token=<token>
```

- Only port 8000 is forwarded. vLLM (8001), the assessor socket and Chromium's CDP port stay local.
- For a large screen at a defence/demo: the same tunnel from the presentation laptop; no change on the
  server.
- Remote access beyond SSH (e.g. Tailscale) only with the token kept and the CDP port still local.
  No public exposure.

## 7. Sharing the GPU with research jobs

- Live WebFARM Browser sessions are **not run while a frozen or locked research run is in progress**
  (comparisons, locked test): `make stop` frees the GPU memory; `make start` brings it back
  (warm start target < 3 min).
- vLLM memory is capped (`--gpu-memory-utilization`), so a training job can run alongside replay mode
  (replay needs no GPU).
- The assessor and actor services are stoppable independently; replay mode keeps working without them.

## 8. Releases and rollback

```
/home/aiub/kiyas/webfarm-releases/
  2026-11-28-c3/   (git commit, UI build, deploy/ files, env lock)
  current -> 2026-11-28-c3
```

- `make release`: tag the commit (`webfarm-YYYYMMDD`), build the UI, copy into a new release dir,
  switch `current`, restart the server unit only (models stay warm).
- `make rollback`: point `current` at the previous release, restart the server.
- Model/serving changes (actor image, weights, flags) are separate releases with their own C0 gate
  results recorded in `docs/WEBFARM_BROWSER_BACKEND_PLAN.md` §8.

## 9. Logs, metrics, backups

- Logs: `journalctl --user -u webfarm-server -u webfarm-assessor -u webfarm-actor`.
- Per session: `~/.webfarm/sessions/<id>/` (events, records, screenshots) — the same evidence format as
  the research runs.
- `GET /api/metrics`: step and stage latency p50/p90 (from the timing spans), sessions, errors.
- Backups: nightly `rsync` of `~/.webfarm/{sessions,memory,index.sqlite3}` to the research backup disk;
  the browser profile (`~/.webfarm/profile`, holds logins) is **excluded** from backups.

## 10. Security checklist

- [ ] Server bound to `127.0.0.1`; token required on REST, WebSocket, frames and favicons.
- [ ] CDP, vLLM and assessor never bound to a non-loopback address (`ss -ltnp` check in `make status`).
- [ ] `~/.webfarm` mode 700; profile excluded from backups and from the repo.
- [ ] Favicon fetcher only reaches public hostnames (already enforced).
- [ ] Approval gate on irreversible actions enabled by default (C4); hand-over for passwords/payments.
- [ ] No tokens or keys in git (`deploy/` holds names of env files only).

## 11. Demo-day checklist

1. `make start` the morning of; `make status` shows all ready and warm.
2. Run two warm-up tasks (one from the 42-task suite, one free task); check `/api/metrics` step p50.
3. Open the tunnel from the presentation laptop; keep the theme and the "Technical details" toggle
   where you want them.
4. Fallback ready: if the live agent misbehaves or the network fails, switch to a recorded run
   (Marie Curie, EPA, TED) — same UI, no GPU needed.
5. After the demo: `make stop` if research jobs need the GPU.

## 12. Timeline

| Step | Date |
|---|---|
| §3 one-time setup + CDI check + image pull (with C0) | Nov 13–15 |
| Units, Makefile, health/warm-up (with C1) | Nov 16–17 |
| First live deployment for testing (with C2) | Nov 21 |
| Release process, backups, security checklist (with C5) | Nov 29 – Dec 2 |
| Demo-day rehearsal | first week of December |
