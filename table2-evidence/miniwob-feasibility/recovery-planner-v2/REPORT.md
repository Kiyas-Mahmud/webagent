# Recovery-planner v2: explicit-schema prompt

Created and froze a separate development-only recovery prompt before one saved-input generation. Prompt SHA-256: 711a782c947495365625b157231286880f06e1738d6803020d19a897aa6edc35. PC-01, the unadapted base weights, decoding, strict parser, and E0 baseline prompt remain unchanged.

The response passed the unchanged strict action parser:

```json
{"action_type":"CLICK","target":"Next button","bbox":[0.18,0.45,0.26,0.51],"value":null}
```

All four top-level keys and field types satisfy the parser. This establishes schema compliance on this single development input, not correct grounding, browser execution, recovery success, general reliability, or P4 benefit. No browser action was executed. The prompt is informed by the previously inspected development failure and must not be treated as an outcome-blind final evaluation revision.

Next bounded check: bind this exact prompt to the diagnostic recovery planner and execute the predicted coordinates through the unchanged controller/provider/mapper in the matched E1/E2 development run. Do not correct its box using a visible-element locator or reuse scripted-click evidence as model success. If later adopted, E2/E3 must share the exact planner version. The registered E0 baseline remains unchanged. Table 2 N/R.

Evidence: prompt.txt, manifest.json, saved-input-test/response.txt, saved-input-test/result.json, test.log. Test script is ../test_planner_v2.py.
