# Double the previous article-token output

Draft · 19 December 2026 · Source release `20261218-r2`

Generate **4,724,997,234 new accepted article-text tokens**, exactly half the [4× plan](ARTICLE_PLAN_4X.md). Keep the original 1,299,800 articles and their 2,362,498,617 tokens intact. The combined collection would contain **7,087,495,851 tokens** before any final-article overshoot.

## Production budget

Keep the previous mix and halve each category. Use these counts to plan capacity. Stop on accepted tokens, and let the evidence determine how long each article should be.

| Article type | What the article contributes | Accepted articles | Mean tokens | Token budget |
|---|---|---:|---:|---:|
| Focused argument | Answer a narrow question raised by a post, reply or counterexample | 750,000 | 1,800 | 1.350B |
| Detailed analysis | Work through a model, investigate an alternative explanation or critique a method | 625,000 | 3,000 | 1.875B |
| Multi-source synthesis | Use independent sources to test a claim or trace how the evidence changed | 375,000 | 4,000 | 1.500B |
| **Total** | | **1,750,000** | **2,700** | **4.725B** |

Count the finished `text` field, including the title, once per accepted article using the [training tokenizer](../train/data/mix_v3_tok32k/tokenizer.json) and `encode_ordinary`. Exclude prompts, planning, reviews, rejected attempts, dialogues, raw sources, boundary tokens and packing overlaps. Report the trainer's final split totals separately. The [baseline audit](ARTICLE_PLAN_4X.md#what-counts) gives the full export calculation.

## Where the articles come from

Use all the new evidence in the [expanded collection](../data_collection/corpus_v2/20261218-r2/READY.json), including fresh replies and unread sections filed under original sources. Keep the same holdouts and exclusions as the [source audit](ARTICLE_PLAN_4X.md#how-much-material-is-available). The preliminary pool contains **467,275 candidates across 123,682 parent records**.

| Input | Candidates | How to use them |
|---|---:|---|
| Reply chains | 281,364 | Require the argument to depend on a fresh reply. Use shared ancestors for context. |
| Document sections | 138,622 | Reassemble adjacent sections when a boundary cuts through an argument. |
| Standalone comments and shortforms | 40,485 | Select self-contained claims, objections and examples. |
| Previously unread tails | 6,804 | Identify what the later passage adds to the earlier coverage. |

**Start with breadth.** Rotate across parents and topics. Ask for up to three distinct briefs per input. Each brief needs a question, a tentative answer, supporting passages and evidence that could change the conclusion. Write each approved brief in a fresh context. Allow zero or one brief for thin material. About a third of inputs have fewer than 1,500 fresh characters.

**Return selectively.** The two single-source categories require about 2.94 accepted articles per candidate. Even if every candidate supplied three drafts and 80% passed, the first round would yield 1,121,460 articles, leaving 253,540 single-source articles to find. That is an illustrative scenario. Measure the real gap and commission second rounds only for strong sources with uncovered arguments.

**Test synthesis separately.** Build a list of distinct comparisons using citations, related topics and competing explanations. For example, combine a paper, a methodological objection and a later replication to assess which conclusion survives. Verify the relationship and count that article once. At an illustrative 80% acceptance rate, 375,000 syntheses require 468,750 proposals. Measure whether that many worthwhile comparisons exist before reserving 1.5B tokens for them.

## Pilot and decision to scale

The [previous pilot](outputs/prompt-diversity-20261218/RESULTS.md) found 29 useful distinct arguments in 36 jointly planned drafts versus 17 in 36 baseline drafts. It covered six parent records, and the model missed factual errors. Keep the pilot sample size from the larger plan to measure quality across the same range of sources.

1. **Protect the split.** Use a separate V2 workspace and ledger. Pin the release and tokenizer. Join candidates to aliases, comment maps and `history.sqlite`. Exclude prior declines, held-out parents and their aliases, including every member of a synthesis. Apply the historical 13-word overlap test against held-out LessWrong and Scott text to inputs and outputs. Check near matches across splits.
2. **Sample 2,000 inputs and 500 proposed comparisons.** Use 1,000 branches, 600 document sections, 200 standalone comments or shortforms, 100 tails and 100 flagged replies from the separate review pool. Stratify by source, topic, fresh length and prior coverage. Compare the old prompt on 200 matched inputs. Test a second round on 300 substantial inputs and check repeated arguments across branches on 100 busy parents.
3. **Audit quality.** Compare claims with all earlier articles and the new accepted set. Check for near copies, unsupported statements, incorrect numbers or attributions and personal contact details. Blindly review 400 accepted articles and 100 rejections with an independent reviewer. Have a human check disputed cases. Proposed thresholds for scaling a category are at least 90% substantive and distinct, at most 2% with material factual errors and zero known holdout leaks.
4. **Forecast accepted tokens.** Include rejected inputs as zeroes. Weight each sampled group by its actual population, estimate synthesis separately and deduplicate claims across all categories. Estimate uncertainty by resampling parents or linked groups. If the conservative forecast falls short, shift budget to stronger categories, then screen the 84,131 reserved candidates or recover additional full texts. Report any remaining gap and preserve quality thresholds.

## Run, verify and stop

- **First 100M accepted tokens.** Benchmark local Qwen4-35B-A3B FP8 with thinking off. Include planning, prompt processing, reviews and rejections in the measured rate. Check quality, disk use and the share of tokens from each source family.
- **At each billion through 4B.** Audit a stratified sample and the busiest parents. Reallocate remaining tokens according to measured yield and novelty. Pause weak categories and update the forecast.
- **At 4,724,997,234 new tokens.** Close the export after the first complete accepted article that reaches the target. Record the exact overshoot. Independently recount the text, verify source links and exclusions, and reconcile the sharded files with the ledger. Save checksums, split totals, source spans, comment IDs, model and prompt versions, and generation IDs. Reference the original export without rewriting it.

## Time and storage

The [previous six-GPU run](outputs/openrouter_batches/qwen-run.json) saved about 50,647 articles per hour, equivalent to roughly 91.5M training-text tokens per hour at the observed article length. Use these scenarios until the first 100M tokens establish the actual rate.

| Effective rate relative to the earlier run | Continuous generation on six GPUs |
|---|---:|
| 70% | 3.1 days |
| 60% | 3.6 days |
| 40% | 5.4 days |

Allow separate time for engineering, manual reviews and any additional collection. At historical byte ratios, expect about **25.7 GB of new article text** or **110 GB of full JSONL including prompts and metadata**, plus samples, ledger, indexes and backups. Multi-source prompts could increase storage.
