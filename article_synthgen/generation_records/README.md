# Article generation records, December 2026

These summaries describe the two completed article streams, original dialogues and the separate evidence-writing experiment. The source for the totals is the final read-only job databases reconciled against the three JSONL exports. The exports' byte hashes and the tokenizer hash are in `hashes.json`.

- `sources.tsv` groups by run, kind, original source key, requested model and provider. `usage.tsv` rolls these rows up across sources. A job may be scheduled without ever being attempted. Failures count jobs with a final error. `attempts` sums recorded tries, including retries. The high-yield ledger has one job per attempt. Earlier jobs imported after generation have no recorded tries. `unrecorded_attempt_saves` counts those saves. Maximum ranks include the last reservation and last save separately.
- Characters are Unicode code points in article text or message contents. Text tokens use the Mix v3 32K tokenizer on those fields with no wrappers. Model usage sums only saved responses with usage metadata. Zero coverage means unknown. Failed requests, historical bills, elapsed hardware cost and original response bodies cannot be recovered from these tables.
- `rotation.json` records the final original dispatch and per-record success caps. `excluded_sources.tsv` lists 22 original refusals keyed by source and alias ID, and four high-yield blocks keyed by source and canonical ID. Preserve exclusions when extending the corpus. These aggregate records cannot restore an interrupted job.
- `continuation/0000` through `0060` hold 61 unchanged shard receipts. Their hashes refer to the provisional inputs before release screening. Their zero training counts reflect the pending independent audit. They exclude the pilot and unfinished shard 0061.

The mapping of original jobs to the provider's batch ids is not published. It is not needed to use these tables.
