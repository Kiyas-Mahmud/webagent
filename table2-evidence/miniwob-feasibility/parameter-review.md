# PC-01 MiniWoB parameter check — 2026-09-09

Actual registered hybrid resolver outcome: REJECTED on the saved causal screenshot and unchanged NAVIGATE decision from pc01-action-20260909T091847Z.

The deterministic stage rejected: NAVIGATE requires a URL hint. The real frozen unadapted Qwen fallback rejected parameter resolution. No browser action was executed, no reward was measured, and no alternative action was substituted. This is a saved-observation diagnostic, not a live episode, recovery test, timing calibration, or Table 2 result.

| Action | Existing resolver requirements | Existing browser mapping |
|---|---|---|
| CLICK | Predicted bounding box; validated button/count defaults | Mouse click at normalized target |
| TYPE | Predicted box and nonempty text | Click target and insert text |
| SELECT | Predicted box, option, and matching observable candidate evidence | Select option at predicted location |
| SCROLL | Registered direction, amount, viewport container | Mouse wheel |
| NAVIGATE | Valid URL; accepted schemes http, https, fixture | page.goto |
| PRESS_KEY | Registered key | Keyboard press |

Sources: src/web_agent/runtime/action_parameters.py (DeterministicParameterProvider, HybridParameterProvider); src/web_agent/runtime/qwen2vl_pc01.py (_UnadaptedBaseRuntime.resolve_parameters); src/web_agent/benchmarks/browsergym_webarena.py (_action_code). This table is source inspection, not six live action tests.

The saved MiniWoB observation has no observable_select_controls, so SELECT evidence extraction remains absent. Its file URL is outside the registered navigation schemes; do not whitelist file or invent a destination to make NAVIGATE work. Existing action mapper can be reused; no new six-action framework is required.

Next bounded step: connect the existing resolver and mapper to the MiniWoB test, recording rejection as an attempted step under the existing policy. Before any larger evaluation, assess suitable tasks and P4 relevance and obtain approval for a benchmark/protocol revision. This single example cannot estimate model success or recovery benefit. Table 2 stays N/R.

Evidence: parameter-result.json, parameter-check.log, check_parameters.py in this directory. Existing checkpoint/base files and model settings unchanged.
