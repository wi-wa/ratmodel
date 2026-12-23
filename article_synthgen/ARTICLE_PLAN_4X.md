# Four times the previous article tokens

Draft for the 19 December 2026 planning discussion · Source release `20261218-r2`

**Aim for 9,449,994,468 new, accepted article-text tokens.** Keep the December export intact. First establish how many useful, distinct articles the new evidence can support. One round of three drafts per input would fall well short, even if every draft passed.

## What counts

The previous 1,299,800 articles contain **2,362,498,617 text tokens**, averaging 1,818 per article. Count the finished `text` field, title included, using the [training tokenizer](../train/data/mix_v3_tok32k/tokenizer.json) and `encode_ordinary`. Exclude source prompts, plans, reviews, rejected drafts, dialogues, raw documents, special tokens and packing overlaps. Count each accepted article once, after filtering. Keep the training split and the full historical export as separate totals.

| Interpretation | New text tokens needed | Combined text tokens | New articles at the old mean |
|---|---:|---:|---:|
| New batch alone equals 4× the previous batch | 9,449,994,468 | 11,812,493,085 | 5,199,200 |
| Combined collection equals 4× the previous batch | 7,087,495,851 | 9,449,994,468 | 3,899,400 |

Use the second row as a checkpoint on the way to the first. Stop at the first complete accepted article that crosses the chosen target. Record any overshoot. For a training run, report the final number actually admitted by the trainer separately.

**Baseline audit.** The [Mix 3 build](../train/data/mix_v3_work/articles.json) records the same SHA-256 as the [sealed export](outputs/qwen4-articles-exhaust/final.json). Its 1,294,871 retained articles had 2,355,526,530 tokens including two boundary tokens per article. Matching source and record IDs to the history index isolated the other 4,929 articles across 156 records. I checked those lines against their saved hashes and counted 9,561,829 more text tokens with the same tokenizer. The full total is 2,355,526,530 − 2 × 1,294,871 + 9,561,829. The [training statistics](../train/data/mix_v3_tok32k/stats.json) report 1,278,440 training articles after further holdouts, with 2,326,063,813 packed tokens.

## How much material is available

Use the expanded collection, including fresh replies and unread sections on original sources. The viewer's gray and green labels describe where a record is filed. They do not say whether its evidence has already been used.

| Step, applied in order | Candidates set aside | Remaining |
|---|---:|---:|
| Start with the [release](../data_collection/corpus_v2/20261218-r2/READY.json) | — | 568,600 |
| Respect the release holdout across aliases | 11,497 | 557,103 |
| Also exclude known Mix 3 validation sources and source records previously excluded for overlap, through their canonical IDs | 5,697 | 551,406 |
| Set aside comments attached to flagged records for separate review | 84,131 | **467,275** |

I reproduced the 561 article validation records from the [original split algorithm](../train/mix3/mix3_build.py) and matched the stored validation token count and training document count. The 467,275 candidates are a preliminary ceiling for this pass. Fresh overlap tests will reduce it.

- **281,364 reply chains** and **40,485 standalone comments or shortforms**. Require the argument to depend on the newly covered comments. Shared ancestors provide context.
- **138,622 document sections** and **6,804 previously unread tails**. Reassemble neighboring sections where a boundary cuts through an argument. Track the exact new span used.
- **123,682 distinct parent records** supply these inputs. The busiest 1,000 supply 104,069 of them. Sample across parents before returning to one discussion.
- Of the total, 254,748 are filed under new sources and 212,527 under original sources. Restricting the run to green rows would raise the required yield from 8.05 to 14.76 accepted articles per input at the pilot mean.
- Of the review pool, 83,973 are attached to announcement or open-thread flags and 158 to abstracts. Screen the replies independently. Admit a reply only if self-contained, substantive and relevant. Keep it linked to its parent. Do not extrapolate a paper's results from an abstract.

## A production mix to test

The [prompt pilot](outputs/prompt-diversity-20261218/RESULTS.md) found 29 useful distinct arguments in 36 jointly planned drafts, against 17 in 36 baseline drafts. The 36 planned articles averaged 2,512 training tokens, with a median of 2,358. It covered only six parent records, and Qwen missed factual errors in its own work.

At that mean, 9.45B needs about **3.76 million accepted articles**. Three drafts for each of the 467,275 inputs would yield **3.52B tokens before rejection**. Also, 155,803 inputs have fewer than 1,500 fresh characters, counting only the new body span or newly covered replies. Many merit zero or one article. The following is a budget to test, with no minimum length or quota for an individual input.

| Article type | Evidence and task | Accepted articles | Mean tokens | Budget |
|---|---|---:|---:|---:|
| Focused argument | A new claim, objection, counterexample or decision in a post or discussion | 1,500,000 | 1,800 | 2.70B |
| Detailed analysis | A substantial source supports a worked model, competing explanations, a prediction or a methodological critique | 1,250,000 | 3,000 | 3.75B |
| Synthesis | Two or more independent sources support a comparison, a change over time or a test that distinguishes accounts | 750,000 | 4,000 | 3.00B |
| **Total** | | **3,500,000** | **2,700** | **9.45B** |

The largest uncertainty is whether the last two rows have enough support. For example, a paper's measurement method, a critic's objection and a later replication might support one synthesis about which conclusion survives. Count it once across all three inputs. First enumerate viable combinations and measure acceptance. Citation links and similarity are leads. Require evidence for the relationship and for any claimed disagreement. Reject interchangeable pairings and comparisons that simply summarize two sources.

## Pilot before committing GPUs at scale

1. **Prepare a separate V2 workspace.** Pin the release and tokenizer. Leave V1, the production ledger, caps and exports untouched. Join candidates to canonical records, aliases, comment maps and `history.sqlite`. Preserve provider declines. Apply the historical 13-word overlap check to every input and finished draft against held-out LessWrong and Scott text. Exclude held-out parents, aliases and any multi-source assignment containing one. Check near matches across splits. Keep the 12,931 semantic review pairs separate from automatic merges.
2. **Sample 2,000 candidates across distinct parents.** Take 1,000 branches, 600 document sections, 200 standalone or shortform inputs, 100 tails and 100 flagged replies for review. Stratify by fresh length, topic, source family and previous coverage. Separately sample 500 proposed cross-source comparisons. Record selection probabilities and include rejected proposals in yield estimates.
3. **Plan up to three briefs together.** Each specifies the question, tentative answer, supporting spans or comment IDs, and what would change the conclusion. Accept fewer when evidence runs out. For research, also test assigning a question and article form. Use a matched 200-input baseline with the old prompt. Write each approved brief in a fresh context. Preserve the common source prefix for caching and append the specific brief last.
4. **Measure diminishing returns.** On 300 substantial inputs, test rounds two through four, up to 12 briefs total. Show the planner the claims already covered. On 100 busy parents also test different branches together for repeated arguments. Count the incremental accepted tokens per round, including zeroes. Only expand a parent when a new question or new evidence changes the answer.
5. **Audit and forecast.** Blindly review 400 randomly selected accepted articles across types and rounds, plus 100 rejections. Use an independent reviewer and a human check on disputed cases. Verify numbers, attributions, quotations and the main inference against the source. Suggested thresholds to expand a type or round are at least 90% substantive and distinct, at most 2% with material factual errors, and zero known holdout leaks. Report uncertainty and pause weak categories for revision.

Estimate supply by multiplying each stratum's eligible input count by its measured **accepted tokens per sampled input**, including failures. Estimate synthesis separately from deduplicated eligible combinations. Resample by parent or linked group for uncertainty. Reconcile all types against one shared claim index. Publish the lower, central and upper forecasts at the pilot review. If the lower estimate falls short, scale only the supported portion and quantify the gap. Review the reserve, recover missing full texts, or collect more relevant sources before increasing repetition. At 2,512 tokens per article, each missing billion needs roughly 398,000 additional accepted articles.

## Scale and stop

- **First 100M accepted tokens.** Use the existing local Qwen4-35B-A3B FP8 setup with thinking off. Benchmark the new queue with actual planning, prefill, rejection and review overhead. Compare quality and throughput with the pilot. Check source and topic shares by accepted tokens, including how much mail and high-volume discussion threads contribute.
- **At 1B and each additional billion.** Allocate the next batch to source types and rounds still producing distinct, supported arguments. Recheck a stratified random sample and the most repeated parents. Pause types that fall below the pilot criteria. Recompute attainable supply, remaining wall time and disk use. Report progress at 7.0875B and 9.45B.
- **Throughout.** Compare proposed claims against all 1,299,800 prior articles and current accepted drafts. Retrieve likely matches using lexical and semantic search, then compare the claim, evidence and conclusion. Apply existing article validation, exact and near-copy checks, source-span verification and checks for personal contact details. Keep rejected attempts outside the training export. An example change alone does not make a new thesis.
- **Delivery.** Store release ID, candidate IDs, canonical IDs, original aliases, spans, new comment IDs, prompt version, model revision, generation ID, validation results and token count for each article. Use a separate resumable ledger and sharded export. Recount exported text independently, verify unique IDs and source links, recheck exclusions and publish a local manifest with checksums and split totals. Reference the old export through the manifest without rewriting it.

## Compute and storage

The [last six-GPU run](outputs/openrouter_batches/qwen-run.json) saved 50,647 articles/hour. At roughly 1,808 training tokens per article near the end of that run, this corresponds to about 91.5M text tokens/hour. It benefited from repeated identical prompts. Longer contexts, planning, review and novelty filtering will change that rate.

| Effective accepted throughput on six GPUs | 7.09B new | 9.45B new |
|---|---:|---:|
| 70% of the earlier rate | 4.6 days | 6.1 days |
| 60% | 5.4 days | 7.2 days |
| 40% | 8.1 days | 10.8 days |

These are continuous generation scenarios conditional on enough evidence and six available GPUs. They exclude engineering, manual review delays and further collection. Replace them with measured end-to-end rates after 100M tokens. At the old byte ratio the new text alone would take about 51.4 GB. The old full JSONL format scaled fourfold would take about 220 GB before separate sample files, ledger, indexes and backups. Measure actual disk use in the pilot, especially for multi-source prompts.

This is a draft. No generation, training, source changes or production writes are part of it.
