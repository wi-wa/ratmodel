# Why the first pass falls short of 2×

19 December 2026 · Qwen4-35B-A3B-FP8 · Continuation batches 1–17 of 110 · Provisional articles only

The [2× plan](ARTICLE_PLAN_2X.md) needs **4,724,997,234 new article tokens**. The current queue projects to **204–227 million provisional tokens**, about **4.3–4.8%** of that goal. The largest gap is the number of distinct articles commissioned. Short articles and rejection during review compound it. Even keeping every valid draft projects to just **798–841 million**.

## How the gap opens

| Scenario for the full queue | Articles | Article tokens | Share of goal |
|---|---:|---:|---:|
| Original budget at 2,700 mean tokens | 1,750,000 | 4.725B | 100% |
| Fill every allowed slot at 2,700 tokens and accept everything | 1,046,743 | 2.826B | 59.8% |
| Apply observed valid draft rates at 2,700 tokens | 457,028 | 1.234B | 26.1% |
| Apply observed lengths as well | 457,028 | 798M | 16.9% |
| Apply observed review decisions as well | 120,274 | 204M | 4.3% |

The last three rows weight the observed rates by each input type's share of the full queue. Also accounting for fresh text length and prior coverage gives 483,184 valid drafts, 841M gross tokens and 133,307 provisional articles totaling 227M tokens. The second estimate uses the overall shortform rate for 12 unsampled long shortforms. The spread shows sensitivity to weighting. Later batches revisit busy parent records, so the final yield could fall outside this range. The 2.826B scenario assumes the planned mean length. Only the article count is a hard limit.

The previous run [allowed 16–128 saved articles per raw record](configs/config.json) and counted structurally valid outputs. This run gives each evidence slice one initial plan and checks source support and novelty. Of 450,073 inputs, 150,373 short inputs and 1,365 comparisons allow one article each. The other 298,335 allow up to three. The [queue builder](scripts/v2_queue.py) sets **zero** second-pass flags. The [continuation](scripts/v2_continue.py) stops at the target or at the end of the queue. It never allocates extra work to close a shortfall.

The budget assumed 375,000 accepted syntheses worth 1.5B tokens. The generator considers citations and a sample of neighbors, requires eligible opening sections and limits each parent to two pairings. It found 1,939 pairs before filtering and queued 1,365. All have run. **1,055 received only single-source briefs**, leaving no usable synthesis for those pairs. In total, 186 reached writing, 185 produced valid drafts and 69 passed, totaling 171,021 tokens. This tests a narrow pairing strategy and says little about the supply of good comparisons elsewhere.

## What happened in the first 17 batches

| Stage | Count | Result |
|---|---:|---|
| Evidence inputs | 69,632 | 15,625 produced no writing assignment |
| Proposed briefs excluding skips | 110,250 | 80,796 reached the writer |
| Valid drafts | 80,554 | 99.7% of writing requests succeeded, totaling 139,675,795 tokens |
| Provisional articles | 25,776 | 32.0% of drafts passed, retaining 43,372,171 tokens |
| Inputs yielding no article | 45,929 | 66.0% of inputs |

Each queued input would need to average 10,498 accepted tokens. These batches yielded 623 provisional tokens per input. Focused articles made up 82.3% of passes and averaged 1,589 tokens. Detailed analyses averaged 2,113 and syntheses 2,479. The overall mean was **1,683** against the budgeted 2,700. Only 51 writing requests ended at the length limit.

### The planner often chooses the wrong evidence

Reply chains yielded **316 tokens per input** compared with **719** for document sections. Replies make up 20.3% of the sample and 67.7% of the remaining queue. Of 27,871 non-skip reply briefs, 12,236 quoted the parent post instead of a fresh reply. **3,108 of 14,135 reply inputs lost every proposed brief this way.** The [validator](scripts/v2_pilot.py) correctly enforces the fresh evidence rule.

| Parent post length relative to fresh replies | Inputs | Briefs quoting the post instead of a fresh reply | Tokens per input |
|---|---:|---:|---:|
| Under 1× | 6,118 | 19.6% | 461 |
| 1× to under 4× | 4,682 | 54.0% | 239 |
| 4× to under 10× | 2,336 | 65.9% | 180 |
| At least 10× | 999 | 76.3% | 102 |

This association suggests testing a planner that sees fresh replies first and must select an actual reply span. Source mix and prior coverage also vary across these groups.

### Why review rejects drafts

| Recorded reason, mutually exclusive | Drafts | Share of rejections |
|---|---:|---:|
| Unsupported or inaccurate claims only | 21,571 | 39.4% |
| Insufficient novelty only | 16,300 | 29.8% |
| Both, with no other failure | 16,608 | 30.3% |
| All remaining combinations and review errors | 299 | 0.5% |

No draft failed the mechanical copy check. The model can still reject a restatement of the source or an argument similar to a previous article. Among valid drafts the first planning slot passed 41.3% of the time, the second 18.1% and the third 17.5%. The later slots also faced more comparisons. The writer sees its own brief and the evidence, while the reviewer sees earlier article excerpts. This gives the writer little warning that an argument is already covered.

The [review builder](scripts/v2_filter.py) adds drafts to the comparison set before learning which ones pass. Of the 16,300 novelty-only rejections, 5,325 saw at least one same-batch draft that subsequently failed. **697 saw only subsequently rejected drafts** as earlier articles, representing 1.29M tokens. Those 697 warrant re-review because some may still duplicate the source.

The writer also sometimes treats the instructions as part of the source. The phrases “editorial assignment” or “editorial brief” occur in 3,484 drafts and in 1,949 reviews flagging unsupported claims. The counts measure mentions. In one verified example (`0013 / 054730d0 / A`), the writer credited the source with proposing a specific empirical test that appeared only in the assignment.

I spot-checked the original evidence, drafts and reviewer explanations. These examples identify mechanisms, without estimating reviewer accuracy.

| Batch directory and draft ID prefix | Finding |
|---|---|
| `0010 / 73343fcb / B` | The source credited other outreach steps with more than half the remaining attendees. The draft attributed more than half of all attendees to the named organizations. The reviewer caught the reversal. |
| `0011 / e1d79187 / B` | The draft reproduced a parenthetical affirmation. The reviewer rejected it solely because it called that affirmation explicit. This looks overly strict. |
| `0000 / 0080edee / A` | The writer labeled possible objections as hypothetical. The reviewer treated them as unsupported additions despite the prompt permitting hypothetical reasoning. |
| `0000 / 0158c16f / A and B` | A failed for unsupported details. B passed the other checks and failed novelty solely against A. Neither article survived. |

## What to test first

1. **Fix planning on replies and pairs.** Give the planner selectable fresh passages, separate context from evidence, and use a dedicated synthesis-or-skip response format. Retry invalid selections once. Keep all existing split and source checks.
2. **Prevent avoidable writing and review failures.** Supply previously covered claims before drafting. Check factual claims against their passages and revise specific errors. Perform novelty comparisons against surviving work, selecting the best eligible draft within each overlapping group. Independently re-check the 697 cases and a blinded control sample.
3. **Measure repeat visits before scaling.** On 300 substantial inputs in the separate pilot, round one produced 72 passes and 136,910 tokens. Round two added 70 passes and 123,796 tokens. The pilot used different prompts and selected inputs. Test uncovered arguments on strong sources, and measure independently accepted tokens per input and GPU-hour. The full target will require substantially more distinct supported arguments than the current queue offers.

## Throughput and verification

Across the 6.31 hours through batch 17, the job produced 22.1M valid article tokens per hour and retained 6.88M provisionally. Review calls occupied 24.4% of measured batch time. The client recorded zero preemptions and 7.2% prefix-cache reuse. These costs affect elapsed time. Additional GPUs cannot increase the number of articles scheduled per input.

As a check, batch 18 finished after the cutoff. It passed 1,572 of 4,847 drafts (32.4%). Of the proposed reply briefs, 41.0% quoted the parent post instead of the required fresh evidence. These figures closely match the first 17 batches.

The [read-only audit](scripts/audit_v2_yield.py) checks queue and export checksums, joins the stored evidence, assignments, drafts and reviews, reconstructs writer dispatches and reconciles totals with each batch. It uses the stored training-tokenizer article counts. Run `python scripts/audit_v2_yield.py --shards 17` in the generation environment to reproduce the [queue counts](outputs/yield-audit-20261219/capacity.json) and [stage totals](outputs/yield-audit-20261219/yield-17.json). The audit excludes the separate pilot from projections and all unfinished work. Independent review is pending. No articles were promoted to training.
