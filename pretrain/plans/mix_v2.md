# Plan: corpus `mix_v2` with rows of 4,096 tokens (draft for review, 28 Nov 2026)

Nothing below has been started. Lines marked **DECIDE** need your answer.

## What you asked for
- 20B tokens of web text from `openbmb/Ultra-FineWeb-L3`, without the Chinese part.
- 5B tokens of gpt-oss traces, downloaded.
- All of LessWrong and Scott Alexander, three copies each, with nothing dropped.
- Rows of 4,096 tokens. Pick pretraining documents that are either longer than 4,096 (then cut down) or almost 4,096.
- "Remove them from the pretrain dir."

## Problem 1: Ultra-FineWeb-L3 has no long documents
L3 is synthetic: MiniCPM4 / Qwen3-30B-A3B rewrote Ultra-FineWeb pages into "original text + Q&A pairs" (`qa`, 245B
English tokens) and into several writing styles (`multi_style`, 164B). I sampled 600 English rows (dataset viewer,
three places in each set):

| Set | Median | 90th percentile | Longest seen | Rows over ~3,600 tokens |
| --- | ---: | ---: | ---: | ---: |
| L3 `qa` | ~860 tokens | ~1,170 | ~1,390 | 0 of 300 |
| L3 `multi_style` | ~460 | ~930 | ~1,750 | 0 of 300 |
| Ultra-FineWeb (`ultrafineweb_en`, the original pages L3 was made from) | ~430 | ~1,890 | ~12,900 | 14 of 400 (3.5%), 27% of the text |

(Characters / 4.7 = tokens, roughly, for our tokenizer. The longest L3 rows look like an output-length cap.)

So "longer than 4,096 or almost 4,096" cannot be met from L3. **DECIDE**, one of:
- **A (my recommendation): Ultra-FineWeb (`ultrafineweb_en`, 1T tokens, 2.66 TB).** The same pages and the same
  quality classifier, but the original text. It has enough long documents: about 27% of its text is in documents over
  ~3,600 tokens, so 20B kept tokens means scanning about 110 to 150B tokens, about 300 to 400 GB of downloads. I'd
  stream that file by file: download, keep the long documents, delete.
- B: L3 as you named it, documents whole (all short) and packed together. The web text then teaches no context longer
  than ~1,500 tokens.
- C: both. Long documents from Ultra-FineWeb plus a share of L3 (for example 15B + 5B).

## Problem 2: what is "them" in "Remove them from the pretrain dir"?
**DECIDE.** My guess is the old data on birget under `/data/students/wiwal2741/experiments/`, to make room:
- `pretrain/data/mix_v1_tok32k/` (the corpus in use now, ~18 GB),
- `pretrain_mix/mix_v1/` (`documents.jsonl` 51.5 GB, `work/`),
- `pretrain_nemotron/` (`work/`, `work_tok2/`, 37 GB each).

Or the copies of `mix_v1_tok32k` on Olivia and the Modal volume too? Or do you mean the SFT conversations (they are
not in your new list)? I won't delete anything until you name it. Deleting `mix_v1_tok32k` means the runs on it
(the 20k run, the Codex sweeps) can't be continued or re-evaluated.

## The mix
| Source | What | Tokens | Copies | In training |
| --- | --- | ---: | ---: | ---: |
| web | Option A: Ultra-FineWeb English documents of at least 3,584 tokens: those over 4,097 cut to their first 4,097 (one full row, no end-of-text), the others whole with end-of-text | 20B | 1 | 20B |
| gpt-oss traces | See below; each trace whole, at most 4,096 tokens | 5B | 1 | 5B |
| lesswrong | Every post with its comments, as in mix_v1 (no length filter, nothing dropped) | ~0.24B | 3 | ~0.73B |
| scott | Every post and comment, as in mix_v1 | ~0.013B | 3 | ~0.04B |
| sft | mwdf's conversations: **DECIDE**, in or out? Not in your list, so out unless you say so | (0.04B) | (3) | (0.11B) |

That makes about 25.8B training tokens (52 GB as uint16), about 1.5 passes for a 20,000-step run of 512 rows of
4,096 tokens (42B tokens).

- **Rows:** `src/packing.py` as now. A document of 3,584 to 4,096 tokens leaves a gap, and the packing fills gaps
  with shorter pieces (traces, short LessWrong / Scott documents). A LessWrong thread longer than a row is cut into
  consecutive 4,096-token sequences, each starting with empty context. That's a property of the packing, not a
  filter: no thread is dropped.
- **"Almost 4,096":** I'd set the threshold at 3,584 tokens (7/8 of a row). Lower means more web documents qualify
  and less download, but more gap per row. **DECIDE** if you want another number.
- **Chinese:** the English folders only, plus a guard. A document with more than 1% CJK characters is dropped
  (counted in the build statistics).

## gpt-oss traces (5B tokens)
Downloaded from the Hub: the eight sets the looped project used (`scripts/data_gen/extra_traces.py` in its archive),
with its filters. That means one user turn and one finished assistant turn with reasoning and answer, no tools, no
harmony markup, English, no 13-word overlap with GSM8K test questions, exact duplicates removed. If
`/data/students/wiwal2741/hf_downloads` already holds them (looped downloaded there), I'd read them from there
instead of downloading again.

| gpt-oss-20b | gpt-oss-120b |
| --- | --- |
| zhuyksir/perfect-blend-gptoss-20B-1M | nvidia/Nemotron-Math-v2 |
| jacobmorrison/gpt-oss-20b-combined-outputs | nvidia/Nemotron-Science-v1 |
| nebius/gpt-oss-20b-Infinity-Instruct-0625 | nvidia/Nemotron-Cascade-2-SFT-Data (science) |
| Dogacel/nemotron-post-training-v2-gpt-oss-20b-regen | nebius/gpt-oss-120b-Infinity-Instruct-0625 |

Looped counted 31B tokens in all of them, 12B in traces of at most 4,096 tokens. To pick 5B:
- traces of at most 4,096 tokens in our format only, so a trace is never cut and never split,
- one trace per question,
- all of the general / chat / code sets first, then math and science up to 5B, math at most 40% of the 5B.
  **DECIDE** if you want another balance.

Format: mwdf's chat template, as the SFT conversations had it:
`<bos><user>{query}<end_of_turn>\n<assistant><think>{reasoning}</think>\n{answer}<end_of_turn>`. All of it is
trained on. Licences: several sets say none (perfect-blend, combined-outputs, the Nemotron regen); the rest are
CC BY / BY-SA / NVIDIA Open Model License. Fine for this research run, but worth knowing.

## Held-out sets
- web: 128 rows of 4,097 tokens from Ultra-FineWeb documents that are never trained on.
- traces: 300 traces, never trained on.
- lesswrong, scott: **DECIDE.** "Don't drop any" vs measuring them. Today 48 threads and 64 documents are held out
  of training. I'd keep those small sets as they are (under 1% of both sources), or train on everything and drop
  their held-out numbers.
- headline `val_bpb`: the sets weighted by their share of training bytes, as now. Also bits per byte on the first
  1,664 tokens of every held-out row, so runs on mix_v1 and mix_v2 can be roughly compared.

## Tokenizer
Keep the 32,768-id tokenizer of mix_v1, with the same control tokens and vocabulary. It was fit on Nemotron-CC
web text with LessWrong; Ultra-FineWeb is the same kind of text. Traces are partly math and code, where it
compresses somewhat worse. Refitting on the new mix would take ~1 hour more. **DECIDE** if you want that; I would not.

## Steps (birget CPUs; no GPUs, nothing that touches the Codex sweeps)
1. Measure on 3 to 5 Ultra-FineWeb files: share of documents over 3,584 tokens, CJK share, tokens per GB. That gives
   the number of files to download. Also check birget's free disk space.
2. Web: stream the files (`HF_XET_HIGH_PERFORMANCE=1`, the hf cache on /data): keep the long documents, delete the
   file, stop at 20B kept tokens plus the held-out documents.
3. Traces: download or reuse, filter, select 5B (step above).
4. LessWrong and Scott from their sources as in mix_v1 (`mix_gather.py`), three copies.
5. `mix_build.py tokenize/merge` with `row_tokens` 4,096, then `mix_check.py`. Output:
   `experiments/pretrain/data/mix_v2_tok32k/`, ~52 GB.
6. Copy to Olivia (tar through the VPS) and to the Modal volume `moe-pretrain-data`.
7. Code: `DATA = "mix_v2_tok32k"`, `ctx` 4096 (the corpus sets it).
   - Micro-batch 16 rows (65k tokens; 64 rows of 4,096 do not fit).
   - The batch factor of the lr rule in tokens instead of rows: `(rows * ctx / (64 * 1664)) ^ batch_horizon`, so
     today's lr values mean the same tokens per step.
   - All checks at T = 4,096, then a speed measurement on Olivia (one short job) and on birget. Only 3 of the 12
     layers are full attention and KDA is linear in length, so I expect a few % more time per token.
8. README ("The corpus"), CLAUDE.md, page filter (the data tag separates the corpora). No training runs unless you ask.

Rough time: download 1 to 3 hours (depends on birget's bandwidth), build ~2 hours, copies ~1 hour. Mostly waiting.
Note: the lr and knob values the Codex sweep is finding were measured on rows of 1,664 tokens of mix_v1. They are a
starting point for mix_v2, not settled.

## Open questions, in short
1. Web source: A (Ultra-FineWeb, recommended), B (L3, short), or C (both)?
2. What to remove from "the pretrain dir"?
3. SFT conversations: out (as your list says)?
4. Held-out LessWrong / Scott: keep the small sets, or train on all?
5. Threshold for "almost 4,096": 3,584?
6. Traces balance: math at most 40%?

## Decided (28 Nov, the user's answers) and running
- Web: Ultra-FineWeb English (`ultrafineweb_en`), documents of at least 3,584 tokens, over 4,097 cut. Threshold 3,584.
- Traces: 5B tokens, math at most 40%. SFT conversations: out. LessWrong + Scott: all, three times.
- Held-out: LessWrong + Scott : web : traces at about 1 : 2 : 1 in tokens, no overlap with training (checked by exact
  token sequences, and for traces also by question). LessWrong / Scott held out: mix_v1's 48 threads and 64 documents.
  The headline loss is over the whole held-out set.
- New tokenizer (the user, later): same kind as mix_v1's (split pattern, bytes and isolated characters, 32,768 ids,
  the 8 control tokens and end-of-text at the same ids), merges learned on 1,000 MB of the new mix in its
  proportions. Traces in mwdf's template as the SFT data had it.
- birget is down (the server): everything runs on Olivia's CPU nodes (`scripts/mix2_build.py`, `scripts/mix2_job.sh`).
  LessWrong and Scott come from mix_v1's tokens on Olivia, decoded back to their exact text.
- After the new mix is complete: remove the old tokenizer and old data (the user). Then the user tells the Codex agent.
