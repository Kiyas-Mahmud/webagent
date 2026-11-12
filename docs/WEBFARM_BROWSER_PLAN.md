# WebFARM Browser — backend and UI integration plan

Status: plan, 2026-11-01. Nothing here is built yet.
Design: claude.ai canvas "WebFARM Browser" (boards: New tab, Agent run, Mobile).
Scope: a usable agentic browser for the thesis demo. Paper results stay the frozen
web-v3/v4/v5 runs; numbers from this app are never reported as results.

---

## 1. Goal

A user types a task, watches an agent do it in a real Chromium page, and sees WebFARM
catch failed steps, recover and remember, in the right-sidebar chat from the design.
The user can pause, take over, approve risky actions, and confirm when the task is done.

## 2. Ground rules

1. **Do not edit frozen research code.** `compare_agents.py freeze` hashes the Task 2
   sources. New code lives in `src/webfarm_browser/` and `ui/` and *imports* from
   `web_agent.eval.task2` (`assessment`, `web_worker.page_facts`, `native_model.LocalInternVL`,
   `live.recorded_action/same_action/search_query/search_box`, `memory.experience`).
   Where behaviour must change, subclass or copy into the new package.
2. **The WebFARM invariant holds.** The actor chooses every action. WebFARM only adds a note,
   offers numbered options and blocks exact repeats, and only after a confident P1 failure
   (P ≥ 0.9). The user can add hints and approvals; the UI never picks recovery options.
3. **One event schema.** Live sessions and replays emit the same events, so the UI is
   built once and can be developed and demoed without the GPU.

## 3. Architecture

```
┌──────────────────────────── UI (React, ui/) ────────────────────────────┐
│ AppShell: TabStrip · Toolbar · Rail                                      │
│ NewTab (greeting, prompt box, widgets)   WebView (screencast + overlays) │
│ Sidebar chat (history, new chat, thread, composer)                       │
└───────────────▲─────────────── WebSocket /ws + REST /api ───────────────┘
                │ events ↓   commands ↑   frames ↓ (binary JPEG)
┌───────────────┴──── webfarm_browser.server (FastAPI, Browser Use env) ───┐
│ SessionManager ── LiveSession (adapted episode loop + emit + controls)   │
│                └─ ReplaySession (recorded episode dir → same events)     │
│ EventedActor(LocalInternVL): options/choice/guard events, approval gate  │
│ Safety (risky actions, handover)  Store (sessions, history, memory)      │
│ Screencast + input forwarding (own CDP connection)                       │
└──────┬───────────────────────────────┬───────────────────────────────────┘
       │ Worker IPC (existing ipc.py)  │ Worker IPC
┌──────┴─────────────────────┐  ┌──────┴───────────────────────────────────┐
│ model worker (project env, │  │ browser worker (Playwright): headful     │
│ GPU): generate · assess ·  │  │ Chromium, persistent profile, CDP port;  │
│ experience · write · chat  │  │ open · observe · facts · close           │
└────────────────────────────┘  └──────────────────────────────────────────┘
```

Process notes:
- The server runs in the isolated Browser Use environment (`.task2-assets/browser-use-env`),
  as the orchestrator does today. The model worker stays in the project environment on the DGX.
- One GPU model worker means **one active session at a time**; further tasks queue.
- Browser Use, the browser worker and the server's screencast each hold a CDP connection to
  the same Chromium. CDP allows several clients.
- Remote use: the server binds to `127.0.0.1` only and is reached through an SSH tunnel
  (`ssh -L 8000:127.0.0.1:8000 dgx`). The WebSocket needs a session token printed at startup.
  The Chromium CDP port is never exposed.

## 4. Backend components (`src/webfarm_browser/`)

| File | Responsibility | Reuses |
|---|---|---|
| `events.py` | Pydantic event and command models (§5), `EventBus` (async fan-out to sockets + append to `events.jsonl`) | — |
| `session.py` | `LiveSession`: the v3.3 loop adapted from `live.episode()` with `emit()` at every point that writes a record today, a control checkpoint between steps, no hidden scorer, done-claim instead | `assessment.recovery_note`, `ExecutedTransition`, `live.recorded_action/same_action/search_query/search_box/page_path` |
| `actor.py` | `EventedActor(LocalInternVL)`: wraps `guard` (emit `guard.blocked`, then approval gate), overrides `choose()` to emit `recovery.options` / `recovery.choice`, emits the actor's `next_goal` as `agent.message` | `native_model.LocalInternVL` |
| `safety.py` | Risky-action rules (§7.2), handover detection (password field, CAPTCHA frame, payment field), allowed-site check | `elements.element_summary` |
| `browser_worker.py` | Subprocess like `web_worker.py`, but headful, persistent profile (`~/.webfarm/profile`), any start URL, ops `launch/open/observe/facts/close`; no `score` op | `web_worker.screenshot`, `web_worker.page_facts`, `CONTROL_JAVASCRIPT` |
| `model_worker.py` | Extends the Task 2 worker with a `chat` op (Ask mode: screenshot + page text + question → answer). Keeps `generate/assess/experience/experience_write` unchanged by importing them | `task2.model_worker` helpers |
| `screencast.py` | Async CDP client: `Page.startScreencast` (JPEG q≈60, ≤10 fps, ack each frame), `Input.dispatchMouseEvent/KeyEvent` for take-over in the in-app view | — |
| `replay.py` | `ReplaySession`: reads a recorded episode directory (`action-*.json`, `assessment-*.json`, `gate-*`, `note-*`, `memory-*`, `experience-*`, `result.json`, screenshots) and emits the same events on a timer | — |
| `store.py` | `~/.webfarm/sessions/<id>/` (events.jsonl + the same per-step records as live.py + screenshots), SQLite index for history and search, memory list/delete over `ExperienceMemory` | `memory.experience` |
| `server.py` | FastAPI app: REST (§6.2), WebSocket (§6.1), serves the built UI | — |
| `config.py` | Paths, model backend, budgets, gate 0.9, approval level, allowed sites | `configs/eval/task2/qwen25_v1.json` values |

### 4.1 What changes from the research loop

| Research loop (`live.py`) | WebFARM Browser (`session.py`) |
|---|---|
| Task from `web_tasks_v2.json`; frozen goal check | Goal and start URL from the user (or the current tab) |
| `reset` launches fresh headless Chromium per episode | One headful Chromium with a persistent profile, launched once |
| Hidden `score` URL rule ends the episode | No hidden rule. Ends on actor `done` → **done-claim** → user confirms or says "keep trying" with a hint |
| `allowed_domains` per task | User setting: anywhere, or a list |
| 15/30 steps, 2,700 s wall clock | User settings (defaults: 20 steps, 15 min) |
| Memory store per repeat; frozen hash checks | One persistent store per user, `write=True`, same checkpoint hash check |
| `write_new` per-episode files | Same files, plus `events.jsonl` |
| No pause | Control checkpoint before each `agent.step()`: pause, stop, take over |
| No approvals | Approval gate inside the guard hook, before Browser Use executes |

**Take-over:** at the checkpoint the loop waits. The user acts in the window or the in-app
view. On "give back", the loop calls `observe` again so `before` is the page the user left.
Any open incident and blocked actions are cleared because the page state changed outside the agent.

## 5. Event schema (server → UI)

Every event: `{"type", "session_id", "seq", "ts", ...payload}`. The table gives each event's
source in today's loop, so the live emitter is a 1:1 mapping.

| Event | Payload | Emitted where (live.py today) | UI element (design) |
|---|---|---|---|
| `session.started` | goal, start_url, settings | after `reset` | user bubble, tab title |
| `status` | `idle/running/paused/takeover/recovering/awaiting_approval/handover/done/failed` | state changes | status pill, frame glow, avatar orbit |
| `thinking` | stage: `reading/choosing/assessing/recovering/choosing_option/checking_done` | before `agent.step`, before `llm.ready()`, inside `assess_step` | shimmer row, scan sweep |
| `agent.message` | text (actor `next_goal`) | `agent.state.last_model_output` | agent text bubble |
| `step.executed` | step, action_type, label (`describe_action`), element summary, bbox, status `executed/rejected`, url | `action-XXXX.json` | step row, cursor + ripple, scroll indicator |
| `assessment` | step, outcome, p_failure, phase, gate `triggered/uncertain/none` | `assessment-XXXX.json`, `gate-XXXX.json` | ✓/✗ icon, `P 0.98`, fail outline |
| `recovery.note` | step, text, facts (at_bottom, goal_links, search box) | `note-XXXX.json` | recovery card body |
| `memory.hits` | examples (page, failed action, what worked) | `memory-XXXX.json` | "I have been stuck here before" card |
| `recovery.options` | step, options `[{n,label}]` | `EventedActor.choose()` | numbered options |
| `recovery.choice` | step, n (0 = actor decides) | `EventedActor.choose()` | "agent chose" badge, target highlight |
| `guard.blocked` | step, label, regeneration n of 2 | `guard()` non-None | repeat-guard row |
| `approval.request` | id, action label, url, reason | safety gate | approval card |
| `handover.request` | reason `login/captcha/payment` | safety detector | hand-over card |
| `memory.written` | memory_id, page, store_size | `experience-*.json` stored=true | "Saved. 1 experience stored" |
| `done.claim` | summary (actor `done` text), steps, recoveries | native `done` | done card |
| `session.finished` | result (counters as in `result.json`) | `result.json` | history entry, widgets |
| `error` | message, recoverable | infrastructure errors | error toast |
| `frame` (binary) | JPEG + metadata (url, title, viewport, device scale) | screencast | web view |

**Overlay coordinates:** `step.executed.bbox` in CSS pixels, from Browser Use's interacted
element (verify the bounds field in 0.13.10 in Phase C; fallback: `DOM.getBoxModel` on the
element's backend node id over CDP). The UI scales by `canvas_width / viewport_width`.
Replay has no bbox in the records, so replay overlays use the step label without a box.

## 6. API

### 6.1 WebSocket `/ws?token=…` (UI → server commands)

```
start           {goal, start_url?, settings?}          → new session
pause | resume | stop
takeover | give_back
approve | reject   {approval_id}
handover_done
hint            {text}       → appended to the next actor prompt as "User hint: …"
confirm_done    {ok: bool, hint?}  → ok: finish; not ok: continue with the hint
input           {kind: click|scroll|key|text, x?, y?, …}  (take-over in the in-app view only)
```

### 6.2 REST `/api`

```
GET    /health                    model worker READY, GPU memory, browser up
POST   /sessions                  same as WS start (for scripts)
GET    /sessions?query=           history list (title, site, favicon, result, date)
GET    /sessions/{id}/events      full event log → UI rebuilds the chat (history "open")
GET    /sessions/{id}/frames/{n}  stored screenshot
POST   /replay                    {episode_dir, speed} → replay session (demo/dev)
GET    /memory  · DELETE /memory/{id}
GET    /settings · PUT /settings  approval level, allowed sites, step limit, model, theme
GET    /favicon?url=              site favicon via the browser (cached), fallback letter tile
```

## 7. Product logic beyond the research loop

### 7.1 Done-claim (replaces the hidden URL rule)
Actor emits `done(text)` → loop stops acting → `done.claim` card. "Yes" ends the session
(`session.finished`, completion = user-confirmed). "Keep trying" with an optional hint
resumes the loop with the hint in the next prompt. Later option: a VLM judge pre-check.

### 7.2 Approval gate (in `EventedActor.guard`)
Runs on the proposed action before Browser Use executes it. Approval level:
- **every**: every action;
- **irreversible** (default): click/Enter on an element whose text, `type` or form matches
  submit / buy / pay / order / checkout / send / post / delete / remove / confirm / subscribe,
  any form with a password or card field, navigation outside allowed sites;
- **never**: off.

Reject → the guard returns a reason, so the actor regenerates (≤ 2), as with blocked repeats.

### 7.3 Hand-over
If the page has a password field, a CAPTCHA frame or a card field, the loop pauses with
`handover.request`. The model never receives typed passwords: the agent is paused while the
user types, and the next observation is taken after "Continue". Sign-ins persist in the profile.

### 7.4 Memory in the product
One persistent `ExperienceMemory` store (`~/.webfarm/memory`), memory head decides storage
(P > 0.5), same-page retrieval (cos ≥ 0.839) as in the paper, plus user view/delete.
Cross-session reuse is the product feature the paper could only measure weakly.

### 7.5 Ask mode
Composer messages are tasks by default. A question about the current page ("summarise this",
"what did you learn here?") goes to the `chat` op: one actor call with screenshot + page text
(+ memory records for the page). Routing: an explicit Ask/Do toggle in the composer (no classifier).

## 8. UI (`ui/`) — Nuxt

Decided 2026-11-01 (author): **Nuxt 4 (Vue 3)** instead of React. SPA mode (`ssr: false`): all data comes
from the FastAPI server. **Pinia** stores fed by the WebSocket; the design's CSS variables (`tokens.css`,
`.wf.dark` / `.wf.light`) and keyframes (`motion.css`) plus Vue `<Transition>`/`<TransitionGroup>` for motion;
**@nuxt/fonts** self-hosts Plus Jakarta Sans and JetBrains Mono (offline demos). Production: `nuxt generate`
→ `ui/.output/public`, served by the FastAPI server on its own origin (SPA fallback to `200.html`).

| Design element | Component (`ui/app/components/`) | Driven by |
|---|---|---|
| Tab strip, toolbar, status pill, theme switch | `ChromeBar` | `frame`, `status` |
| Left rail (recent sites, history) | `SideRail` | `/api/sessions` |
| New tab: greeting, prompt, recorded runs, widgets | `pages/index.vue` | `/api/replay/episodes`, `/api/sessions`, `/api/health` |
| Web view + overlays (progress bar, reading sweep, scroll indicator, fail outline + P(failure), chosen option, result, agent pill) | `WebView` | `frame`, `thinking`, `step.executed`, `assessment`, `recovery.choice`, `session.finished` |
| Sidebar: header (orbit while working), history (search, day groups), new chat, thread, pause/stop | `AssistantSidebar` | events, `/api/sessions` |
| Thread messages (user, agent, step + verdict, no-op, memory hits, recovery card with note/facts/options/choice, guard, memory saved, finished) | `ThreadItem` | events |
| Composer (rotating ring while working) | `ChatComposer` | `status` |
| Site favicons (letter tile fallback), WebFARM logo, icons | `SiteIcon`, `AppLogo`, `WfIcon` | — |
| Token entry when missing/wrong | `TokenGate` | 401 / WS close 4401 |

State: `app/utils/reduce.ts` (pure reducer: events → `SessionState`, dedupes by `seq` after reconnects),
`app/stores/sessions.ts` (socket, reconnect with backoff, replay/open/control, history, episodes),
`app/stores/ui.ts` (theme, sidebar, toasts, token gate). `prefers-reduced-motion` disables animation.

### Phase B status (2026-11-01): done (replay)

- Run: `PYTHONPATH=src .task2-assets/webfarm-env/bin/python -m webfarm_browser` and open the printed
  `http://127.0.0.1:8000/?token=…` (serves the generated UI). UI development:
  `cd ui && NUXT_PUBLIC_API_BASE=http://127.0.0.1:8000 npm run dev` → `http://localhost:3000/?token=…`
  (CORS allows the dev origin). Rebuild for the server: `cd ui && npm run generate`.
- Checks: `vue-tsc` clean; Vitest 6 pass (`ui/tests/reduce.test.ts`, fixture = server replay of web-v3
  Marie Curie r0 C); backend tests 13 pass; headless-Chromium walkthrough at 1440×900, 1024×768 and 390×844
  (dark/light, replay to completion, history, new chat, token gate) with no page errors.
- npm 11 blocks dependency install scripts; only `esbuild` was approved (`allowScripts` in `ui/package.json`).
- Composer/prompt submit shows a notice in replay mode; live tasks, hints, approvals and take-over arrive in Phase C.

### Browser view and agent cursor (2026-11-01, author request)

- The page fills the area between the toolbar and the sidebar edge to edge, like a normal browser viewport
  (scrolls on its own if the window is shorter than the page). The sidebar is docked: fixed width (400 px,
  360 px under 1200 px), full height, never scrolls with the page; under 900 px it is a slide-over drawer.
- `step.executed` now carries `pointer` (normalised x/y + `click`/`input`, from Browser Use's own
  `click_x/click_y` / `input_x/input_y` result metadata, CSS px ÷ viewport), `box` (smallest observed control
  `target_bbox` under the pointer), `scroll` (`direction`, `pages`) and `key` (PRESS_KEY); `frame` carries
  `width`/`height` (PNG header). In web-v3/v5 records: 307 clicks and 65 inputs have coordinates.
- `AgentCursor` (UI): the hand glides to each click/typing point, outlines the element (purple; orange once P1
  judges the step FAILURE), ripples on click, types the text in a bubble, shows a keycap for keys and a wheel
  for scrolls; a new page after a scroll slides in from the scroll direction; NAVIGATE (no on-page position)
  lights up the address bar. Phase C live sessions fill the same fields from Browser Use directly.

### Monochrome theme, icons, favicons and polish (2026-11-12, author request)

- Theme: black / white / greys in both dark and light (`tokens.css`); no gradients, glows or purple/pink.
  The only colours are status signals: red = a step P1 judged failed, green = passed.
- Icons: Lucide (`@lucide/vue`) behind `WfIcon`; logo and favicon are a monochrome shield mark.
- Favicons: `GET /api/favicon?host=` (`src/webfarm_browser/favicons.py`) fetches the site's real icon
  (`<link rel="icon">` first, then `/favicon.ico`), caches it under `<home>/favicons/` (misses retried after a
  day), and accepts only DNS hostnames whose addresses (and redirect targets) are all globally routable.
  The UI falls back to a neutral globe tile, as a browser does for sites without one (e.g. ietf.org).
- Polish: fixed the collapsed New-tab prompt (scrolling flex column shrank overflow-hidden children),
  "Session not found" screen, cursor tags clear when a run ends, centred New-chat welcome, skeleton cards
  while runs load, "Reconnecting…" bar, keyboard shortcuts (⌘/Ctrl+K ask bar, ⌘/Ctrl+J assistant, `/` message
  box, Esc close/back), `role="log"`/`aria-live` thread, `aria-busy` web view.

## 9. Build order and timeline

Today is 2026-11-01; graduation is December 2026. Phases A–C are the thesis demo; D–E come after submission.

| Phase | Work | Done when | Target |
|---|---|---|---|
| **A. Events + replay** (no GPU) | `events.py`, `replay.py`, `store.py`, `server.py` with WS/REST; golden test: replay one web-v5 T episode (e.g. EPA, `.task2-assets/comparison/web-v5-seeact-ours/episodes/…`) and one web-v3 C episode → expected event sequence | `POST /replay` streams a recorded rescue end to end | Nov 2–5 |
| **B. UI on replay** | Nuxt app, tokens/motion from the design, AppShell, WebView (replay frames = screenshots), Sidebar + Thread + all message cards, History, New tab | The design's demo plays from a real recorded episode | Nov 5–12 |
| **C. Live sessions** | `browser_worker.py` (headful, profile), `screencast.py`, `actor.py`, `session.py` (Browser Use actor, system C settings v3.3), pause/stop/take-over, done-claim, persistent memory; per-stage latency logging | 5 tasks from `web_tasks_v2.json` run live from the UI; behaviour matches system C (same notes/options in the logs) | Nov 12–22 |
| **C2. Safety + Ask** | `safety.py` approval gate and hand-over, `chat` op, settings page | Approval card blocks a test "Place order" button on a local fixture page; login hand-over works | Nov 22–29 |
| **D. Speed** (after submission) | Actor on vLLM/SGLang (OpenAI-compatible, Browser Use `ChatOpenAI`), assessor stays in PyTorch; assess only page-changing steps if latency demands | p50 step time measured and reported | Dec+ |
| **E. Real browser shell** (after submission) | Electron (or Tauri) app: same React UI as the chrome, pages in `WebContentsView`, backend attaches over Electron's CDP port; or a Chrome extension side panel attached to the user's Chrome | User browses normally and summons the agent in any tab | 2027 |

### Phase A status (2026-11-01): done

Built: `src/webfarm_browser/{events,replay,store,server,__main__}.py`, tests in `tests/webfarm_browser/`
(12 pass; golden timeline for web-v3 `0-wikipedia-wiki-marie-curie-C`, 50 events).
Environment: `.task2-assets/webfarm-env` (Python 3.12, FastAPI 0.162, uvicorn 0.54, pydantic 2.14),
separate from the research environments. Replay covers Browser Use episodes (systems A and C);
SeeAct episodes are refused with a clear error. Replay pacing is fixed per event type (scaled by
`speed`), not the recorded timing.

```bash
# server (prints the token)
PYTHONPATH=src .task2-assets/webfarm-env/bin/python -m webfarm_browser --port 8000
# tests
.task2-assets/webfarm-env/bin/python -m pytest tests/webfarm_browser -q
```

WebSocket commands implemented: `replay {episode_dir, speed}`, `subscribe {session_id}`,
`pause | resume | stop {session_id}`. REST: `/api/health`, `/api/sessions[?query]`,
`/api/sessions/{id}/events`, `/api/sessions/{id}/frames/{n}`, `/api/replay/episodes`, `POST /api/replay`.
Auth: `x-webfarm-token` header or `?token=` (frames in `<img>`), `?token=` on `/ws`.

## 10. Tests

- `tests/webfarm_browser/test_replay_events.py`: recorded episode → exact event sequence (golden file).
- `test_event_schema.py`: every event validates; `seq` strictly increasing; reducer round-trip.
- `test_safety.py`: risky-action rules on fixture elements (submit, buy, password form, off-site navigate).
- `test_session_controls.py`: fake actor + fake workers: pause blocks the next step, stop ends cleanly,
  take-over re-observes, approval reject → guard regeneration, done-claim → confirm/continue.
- UI: Vitest for the reducer (`ui/tests/`); headless-Chromium walkthrough against replay mode.
- Existing `tests/task2/` must still pass untouched (proves frozen code was not modified).

## 11. Risks

| Risk | Mitigation |
|---|---|
| Latency (≈2 min per task in web-v5) feels slow live | Show progress continuously (thinking stages, screencast); Phase D vLLM; measure per stage first |
| Without the hidden rule the actor stops early or never | Done-claim with user confirm; step limit; "keep trying" with a hint |
| Prompt injection from page text | Page text only reaches the actor as Browser Use already passes it; approval gate on irreversible actions; allowed-site setting |
| GPU busy with other experiments | Replay mode for UI work and as a demo fallback |
| Breaking frozen research code | New package only; `tests/task2/` must pass; freeze hashes unchanged |
| Browser Use 0.13.10 internals (history, selector map) shift | Pin the version in the browser env as today |

## 12. Open decisions (author)

1. In-app web view (screencast) vs. a separate headful window for Phases C/C2. Recommended:
   screencast in the app, with a "pop out window" button.
2. Default approval level: recommended **irreversible**.
3. Demo actor: SeeAct (stronger raw, 82.1 % with WebFARM) or Browser Use (85.7 % with WebFARM).
   Recommended: Browser Use, since the `LocalInternVL` hooks above exist only on that path.
