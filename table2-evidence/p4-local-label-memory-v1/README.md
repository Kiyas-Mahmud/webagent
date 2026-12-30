# Local training-label memory

User authorized reuse of the existing local dataset without another review.

Prepared 1974 entries with matching local recovery-image hashes; excluded 91 non-executable ABORT/NONE or invalid-image candidates (see excluded.json). Source training file hashes match the transferred preparation. Validation/test rows were not read. Images remain in their existing local locations; no copies were made.

memory-items.jsonl contains labelled corrective experience, source identity and image references. manifest.json binds its bytes. Evidence basis is existing training labels plus the user's statement that the dataset was reviewed. Original source review_status is retained; no independent verifier or final-task success is invented.

This is memory input, not a finished embedding/retrieval store. PC-01 embeddings and development-runtime binding remain to be built. The strict registered E3 store is unchanged. Initial-* files preserve the earlier build with an incorrect supplement image-root lookup and are superseded by the unprefixed files.
