# Dataset folder structure — Web-Gold-40K and the RETRY/ABORT supplement

Status: checked on disk 2026-11-12 (AIUB lab machine). Counts below were read from the files,
except the locked test split, which was not opened (its row count comes from the split file length
recorded at the one-time test run, `results/locked_test/`).

Location (outside the repository, set in the DGX training notebook as local data folders):

```
/home/aiub/kiyas/webagent_full/data/
├── original/      24 GB   reviewed Web-Gold-40K (main dataset)
└── supplement/    408 MB  RETRY/ABORT recovery supplement v2
```

Hugging Face mirrors (private, see `docs/DGX_FULL_TRAINING_RUNBOOK.md` §2–3): `web-gold-40k`
(original) and `gold-40k-retry` (supplement).

## 1. Original dataset

```
original/final_data_set_40k/
├── split_train.json                  23,499 rows   training
├── split_val.json                     7,861 rows   validation (checkpoint selection)
├── split_test.json                    7,855 rows   LOCKED test — never read by training
│
├── images/                           29,992 task folders
│   ├── gold_v16_40k_000001/
│   │   ├── before_0001.png           screenshot before step 1
│   │   └── after_0001.png            screenshot after step 1
│   ├── gold_v16_40k_000002/
│   └── …                             2 / 4 / 6 PNGs = 1 / 2 / 3 steps
│
├── replays/                          29,978 files  gold_v16_40k_NNNNNN.jsonl, raw trajectory per task
├── review_5000/                      human review sample
│   ├── review.html
│   ├── review_sample.jsonl
│   └── review_summary.json
│
├── gold_audit.jsonl                  85 MB   full audit, incl. result-only fields
├── gold_audit_worker_00…05.jsonl             audit per collection worker
├── gold_audit_clean_resume.jsonl
├── gold_audit_safe_resume.jsonl
├── gold_audit_quarantined_blank.jsonl        removed: blank screenshots
├── gold_audit_quarantined_unsafe.jsonl       removed: unsafe content
├── gold_export_summary.json
├── collection_summary.json, collection_summary_worker_01…05.json
├── collection_failures.jsonl, collection_failures_worker_00…05.jsonl
└── worker_00…05.log                          collector logs
```

Screenshots per task folder: 2 PNGs in 23,371 folders, 4 in 3,977, 6 in 2,630, 3 in 1, and 1 in 13.
The 13 single-screenshot folders are not referenced by any training or validation row.

Training split: 17,981 tasks on 305 website domains. Splits are by domain: test domains never
appear in training (docs/GOLD_40K_SPEC.md §2, Leak B).

## 2. RETRY/ABORT supplement

```
supplement/web_gold_40k_retry_abort_supplement_v2_kaggle/
├── README.md
├── SHA256SUMS.txt                    integrity manifest (verified before training)
├── dataset_manifest.json             relative paths and loss-mask contract
├── data/
│   ├── supplement_train.json         608 rows
│   └── supplement_val.json           194 rows
├── images/                           802 folders (e.g. ra_v2_train_abort_00001/), 2 PNGs each = 1,604 images
└── reports/
    ├── input_shortcut_audit.json
    ├── leakage_quarantine.json
    ├── retry_abort_collection_report.json
    ├── retry_abort_duplicates.csv
    ├── retry_abort_label_audit.csv
    └── retry_abort_split_leakage_report.json
```

The supplement is loaded as a separate source next to the original data, never merged into it.
It supervises only `recovery_strategy` and `recovery_success`. It has no test split, and
quarantined TYPE trajectories are excluded. Supplement validation rows do not select checkpoints
(run contract: `supplement_validation_selects_checkpoint: false`).

## 3. One row of a split file

Both datasets use the same nested format:

```
inputs/   state_before          image path, relative to the dataset root
          state_after           image path
          task_description      goal only; never names the action
          website_domain
labels/   outcome_label         SUCCESS | FAILURE
          failure_type_4        NONE | ACTION_MISMATCH | PERCEPTION_ERROR | LOOP
          action_type
          action_coordinates
          action_target_bbox    {x, y, width, height}
          recovery_strategy
          recovery_attempted
          recovery_success
          agent_confidence_before
          memory_update_flag
meta/     sample_id             e.g. gold_v16_40k_000001__step_0000
          task_id, step_index, source, review_status,
          action_type_eval_mask, failure_type_4_eval_mask, collected_at
          (supplement adds trajectory_id, session_id, site_group, scenario)
```

Only the four `inputs` fields reach the model. Result-only fields (URLs, pixel differences, SSIM,
errors) live in `gold_audit*.jsonl` and are stripped from the split files.

Recovery training pairs (failure state → post-recovery state) are not stored as separate files:
the loader (`src/web_agent/data/gold_dataset.py`) builds them from consecutive steps of the same
task folder.

## 4. Review status

Every split row carries `review_status: "pending"`. The human review is recorded separately in
`/home/aiub/kiyas/webagent_full/preflight/review_attestation.json`: status PASS, two reviewers,
no corrections, no exclusions, source records not modified. The file states its own limitation:
it is a manual no-change attestation without a row-level reconciliation ledger, and should be
reported as an attestation, not as an artifact-verified overlay.

## 5. Rules

- `split_test.json` stays unopened. It was evaluated once (2026-10-27, `results/locked_test/`).
- Keep the image folders extracted: training needs random access to individual PNGs.
- Do not overwrite or merge the original dataset with the supplement.
