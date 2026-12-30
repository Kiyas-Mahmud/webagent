# Exact planner schema mismatch

The unchanged frozen-base planner was replayed once on the saved post-failure screenshot, using the original E0 action prompt, deterministic decoding, and strict parser. The replay reproduced the missing/additional-keys error; the original live raw responses were not captured, so byte identity to those original generations is not established.

Raw response:

```json
{"action_type":"CLICK","target":{"bbox":[197,375,227,404]},"value":"Next"}
```

The required schema has exactly four top-level keys: action_type, target, bbox, value. The generated response omits top-level bbox and nests it inside target. target must be text or null, not an object. Its bbox numbers exceed the registered normalized coordinate range. The numeric convention cannot safely be inferred or converted; this is not evidence of correct grounding. The response chooses CLICK and mentions Next, but no browser execution or recovery success follows from that alone.

The immediate failure is schema/coordinate-contract compliance, not absence of any action proposal. Do not move fields, guess coordinate units, or substitute an observed button box. Keep the raw response intact.

Next proposed development change: a separately versioned recovery-planner prompt that explicitly demonstrates the four top-level keys, target type and normalized [x,y,width,height] convention. Keep the same model and parser; freeze the prompt before rerunning the diagnostic. This would be a planner-interface revision informed by development observations, not an unchanged E0 prompt or a paper result. E2 and E3 must use identical planner versions if adopted. Do not edit the registered E0 baseline prompt to rescue this run.

Files: response.txt, result.json; parent capture_planner_raw.py and planner-raw-capture.log. No model or prompt changes were made in this capture. Table 2 N/R.
