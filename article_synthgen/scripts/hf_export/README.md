# Checks used for the raw data and article releases

`../export_hf_ratmodel.py` builds `data/raw_data/` and `data/articles/` of the Hugging Face dataset `Ambulare/ratmodel`.
The three scripts here are copied unchanged from the release folder on birget (`outputs/hf-ratmodel-20261221/`).
They find the release from their own location, so copy them into the release folder before running them.

- `resolve_links.py` filled in the source URL of 239 `scott_lesswrong` records, and of the 3,568 articles written from
  them, after the first export. It reads `../data_collection/raw_data/scott_lesswrong.jsonl` relative to the article
  generation folder.
- `verify_export.py` and `verify_final.py` re-read the written shards and check row counts, links to the source
  records, URLs, comment ids, body spans and unique article ids.

`../export_hf_dialogues.py` builds and validates `data/dialogues/` in one file.

## Reconstruct and verify the public release

From article_synthgen run `python scripts/verify_hf_prompts.py`. It reads the pinned base dataset anonymously and checks the three original prompt roots. Use `--hf /path/to/dataset` for a local copy. The dataset root contains `data/`. The optional run lives in `data/articles_unaudited/`. The December builder reads `data/articles/` and remains unchanged. Read the separate schema with `rows("articles_unaudited")` or request both sets using `rows("articles", include_reviewed=True)` on a revision containing the new files. Check both parents for every synthesis article.

Email and phone patterns apply to article text and assignment values only. Public list addresses can occur in source URLs. URLs still participate in the full-row secret check and the output overlap test.

The following historical release commands also require the private 61 completed shards and writer ledgers. Use an empty output directory and a separate private directory for the decisions. Screening compares distinct word five-grams directionally, dividing by the candidate count. A score above 55% excludes the candidate. Every original and high-yield article participates in the exact-text check. Containment covers either matching parent against the published set and every pair within the candidate set. The full comparison needs a large-memory Linux machine.

```bash
run=outputs/qwen4-2x-continue
validation=outputs/mix_v3_tok32k
excluded=outputs/qwen4-2x-20261219/excluded.json
python scripts/screen_continuation.py --run "$run" --validation "$validation" --report "$private/peer_screen.json"
opts=(--run "$run" --validation "$validation" --excluded "$excluded" --peer-report "$private/peer_screen.json" --decisions "$private/screen_decisions.json" --output "$out")
python scripts/export_hf_ratmodel.py qwen4-2x-continue "${opts[@]}"
python scripts/verify_continuation.py "${opts[@]}"
```

Run `python scripts/verify_public_continuation.py --revision HF_COMMIT` to check the seven optional shards after publication. Before publication, pass `--staged /path/to/staged/root` instead. This uses only public inputs and the Git reference manifest.

After ledger retirement, `export_continuation.writer_messages(row, RawIndex(dataset))` still reconstructs the two messages from the public row, its raw sources and the frozen templates. Verify SHA-256 of `orjson.dumps(messages)` against `writer_sha256`. Preserve the assignment key order. Only the text is counted in `token_count`.
