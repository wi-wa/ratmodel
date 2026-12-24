# Ratmodel source collection

The original inputs live in `raw_data/`. The existing generator and its outputs live in the sibling `../synthetic_articles/`. Its `raw_data` link points here. The former `../synthgen` path is a compatibility link. Do not change the production reader to load every version together.

## Find an article

Source and original rank identify a saved sample within each export. To see the exact prompt input for one article, run the following commands in this checkout (`$BIRGET_ROOT` is the account's folder on Birget's local disk).

```bash
source "$BIRGET_ROOT/system/env.sh"
P="$BIRGET_ROOT/system/venvs/ratmodel-data/bin/python"
$P scripts/lookup.py lesswrong 1 --show input
$P scripts/lookup.py lesswrong 1 --show original
$P scripts/lookup.py lesswrong 1 --show canonical
$P scripts/lookup.py lesswrong 1 --kind sft
```

The history index stores offsets and SHA-256 checksums for each original record and each line of the two exports. The lineage check compared the original title, exact body slice and ordered comment bodies to every saved user message. The exports stay immutable. No archive is a replacement for the original input.

## Layout

- `configs/inventory.csv` records 107 proposed sources and expansions. Some rows describe subsets or the same posts counted in different ways.
- `manifests/v1.json` records 35 checksums taken before the move.
- `downloads/` holds private cached HTTP responses, receipts, pinned datasets and intermediate extraction. These caches can include unredacted historical public messages. Keep them private.
- `corpus_v2/history.sqlite` indexes 53,359 originals, 1,299,800 articles and 22,738 dialogues. It keeps the 22 prior provider declines for exclusion.
- `corpus_v2/current/` points to a verified build. The new reader should use only its `sources/*.jsonl` for canonical records. Original identities remain accessible through `aliases.jsonl` and `index.sqlite`. Each V2 row contains its ID, source, title, body, comments and metadata. The source represents the anchor. A source that contributes many mirrors can have few or no anchors.
- `inputs/` inside each snapshot holds the normalized new documents before merging. Version 1 aliases address the original raw files. Version 2 offsets address these snapshot inputs. The files are linked to immutable staged data to avoid extra copies.
- `comment_map.jsonl` records original comment IDs by source and record. `records.jsonl` records canonical offsets, quality flags, content references and historical counts. The held-out marker propagates if any member belongs to the historical 1% split.
- `candidates.jsonl` is a planning pool. It contains document slices, unseen tails of at least 1,000 characters, new reply chains and substantial standalone comments. A branch contributes at least two previously unused comments with 500 new characters in total and includes its parents. Candidate IDs identify evidence. They do not authorize generation. Exclude held-out rows for training and recheck budget, quality and overlap before a future generation run.
- `related.jsonl`, `semantic_review.jsonl`, `semantic.usearch`, `semantic_ids.json` and `citations.jsonl` support later review of similar sources, citations and potential debates. Semantic similarity only suggests matches. A citation or close embedding does not establish disagreement.
- `counts.json`, `extraction/`, `normalized_counts/` and `READY.json` contain per-source counts, extraction outcomes and verification checksums. Only aggregate data is sent to the private source explorer.

## How it works

V1 records take priority, with LessWrong ahead of Alignment Forum. Deterministic IDs derive from the anchor source and ID. Authoritative post and paper IDs link mirrors. Shared story URLs and monthly mail files cannot merge their contents. Matching article URLs require compatible titles. For text matches, the pipeline uses Unicode and whitespace normalization, a 5-word shingle sketch, then full Jaccard similarity of at least 0.95 for automatic near-duplicate merges. Borderline and contained texts are left for review. Alternative bodies stay in the versioned inputs. Missing parents are flagged. Mail readers use explicit parent references or the archive's displayed thread hierarchy and remove quotes, signatures and email addresses where recognized.

Quality and relevance flags are heuristic. They flag announcements, negative scores, abstracts, suspect extraction and short inputs. Off-topic mail and broad sites require topic matches. A worthwhile conversation under a weak post can supply a branch without making the post a standalone article candidate. Neither semantic ranking nor keyword rules certify article quality. Archive records may have incomplete authors, dates or parent references. Access restrictions, deleted pages, OCR, browser-only sites and imperfect deduplication limit completeness.

## Rebuild on Birget

Use Python 3.11 and `requirements.lock`. All scripts are local. Run `$P -m unittest discover -s tests` first. The production generator is separate and is never invoked. See `STATE.md` for the release and current collection status.

1. Check `$P scripts/freeze.py`. Rebuild history using `$P scripts/lineage.py` only if the frozen inputs still match.
2. `scripts/bulk.py` caches the Extropians archives, SL4, Stampy and the pinned MiniLM encoder. `scripts/archives.py crypto`, `scripts/archives.py mail` and `scripts/public_mail.py` cover the other public mail archives. The Everything List uses monthly subject discovery and full messages only for relevant topics. Cypherpunks uses a narrow topical screen. Avoid parallel duplicate pulls.
3. `scripts/forum.py posts lw` and `scripts/forum.py comments lw` collect public LessWrong. Repeat with `ea` on the official bots API. Run `scripts/normalize.py forum lw` and `scripts/normalize.py forum ea`. `scripts/orphans.py` supplements public posts missing from the feed. Post and comment cutoffs are 18 December 2026 at 14:30 UTC.
4. `scripts/web.py` discovers publishers. `scripts/remaining.py SOURCE ...` resumes long publisher queues. `scripts/refresh.py SOURCE ...` fills missing public pages. `scripts/research.py index`, `scripts/research.py cited`, `scripts/research.py papers`, `scripts/research.py openreview`, `scripts/snapshots.py`, `scripts/supplement.py extra`, `scripts/reports.py reports` and `scripts/reports.py more_arxiv` cover bibliographies, full papers and public review snapshots. Only run the direct OpenReview fetch if the service accepts it. Metadata-only entries stay marked as abstracts.
5. Normalize with `scripts/normalize.py stampy`, `scripts/mail.py extropians extropy_chat cypherpunks sl4 agi_mail everything_list`, `scripts/reviews.py` and `scripts/extract.py`. Raw receipts and failed extractions are separate from documents.
6. Run `$P scripts/release.py NEW_VERSION` to build, check the complete lineage and comment trees, generate review indexes and switch the current pointer atomically. Use a new version after changing inputs. Restore a previous verified version by switching that relative link back. Skip any folder without a READY file. The generation weights, ledger, historical prompts and saved outputs are unchanged.
