# Training/runtime input alignment — 2026-09-09

PASS for the three saved MiniWoB first observations. GoldDataset._vlm_inputs and _RuntimeBatchBuilder.stream, using the pinned processor/configuration, produce exactly equal input_ids, attention_mask, pixel_values, image_grid_thw, and image counts (accounting for the dataset singleton-batch convention). Pre-action prompt strings match exactly. Both image loaders convert the original screenshot to RGB; the Gold VLM path does not impose a separate 256-pixel resize. The processor retains its registered pixel limits.

Training label source src/web_agent/labels.py is byte-identical to training commit 2fadf0f508cec42ce6f89b8961db7cfd2adef1df. CLICK=0, TYPE=1, SELECT=2, SCROLL=3, NAVIGATE=4, PRESS_KEY=5. Training encodes labels through ACTION_TYPE, and runtime decodes the action head argmax through its inverse. All five training source files match their exported source-manifest hashes. No observed label-order mismatch.

The runtime and model forward both use pre-encoded policy-adapter features for action prediction. This audit does not rerun numerical full-model forward parity; the earlier checkpoint compatibility receipt covers its registered fixture.

The actual MiniWoB input dimensions are 498x321 and domain is empty because the task is served via file URL. These are observed input characteristics, not proven causes of NAVIGATE predictions. The label-file comment says NAVIGATE has no training data, but that comment alone is not verified class-count evidence; do not infer checkpoint support from it.

Conclusion: no discrepancy was found in the checked preprocessing or label mapping. This does not establish model competence or exclude other causes. Do not swap labels, mask NAVIGATE, resize to an invented resolution, or change model settings on this evidence. Next inspect existing selected-epoch validation action metrics/class-support artifacts (aggregate reports only) to assess whether this action head is suitable for the proposed test. No new training or locked-data reads are needed.

Evidence: input-alignment.json and check_input_alignment.py. Dataset rows read: zero. Model settings unchanged. Table 2 N/R.
