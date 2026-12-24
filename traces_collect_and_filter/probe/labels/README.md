# Probe training labels and the labeled turns

The hand-made token labels that the three probes in `..` were trained on, and the text of the assistant turns they
point into (`../labeled_turns/`). Final state of the labeling page: 8 Dec 2026, revision 2,797. The label set of an
earlier probe is the state of the click log when that probe was saved:

| probe | revision |
|---|---|
| Kimi SFT probe | 2318 |
| web-agent probe | 2544 |
| agentic_mix probe | 2797 |

`../README.md`, section "Rebuilding each probe's label set", gives the revisions with their counts and the retraining
steps.

## Files here

| file | what |
|---|---|
| `labels.json` | Final labels: `rev`, `labels` (positive = remove) and `neg` (negative = keep), each a map from a turn's `idx` to sorted token positions. Every other token is unlabeled. |
| `labels.log.jsonl` | Every click, in order: `time` (UTC), `rev`, `idx`, `pos` (one position or a list), `on` (set or clear), `cls` (1 positive, 0 negative; absent in the first 718 rows, which are all positive). Replaying it gives `labels.json` exactly. |
| `labels.before_negatives.json` | The labels at revision 718, before negative labels existed: 27 turns, 965 positive tokens. |

A position counts tokens of `reasoning + answer` of that turn, from 0, as stored in the turn's `token_ids`.

## `../labeled_turns/`

One JSON line per turn that the labeling page showed: `idx`, `id` (conversation or episode id in the source data),
`turn` (message index), `n_reason` (number of reasoning tokens; the answer follows), `token_ids` (K2-Horizon-3.7B
tokenizer, no special tokens), `tokens` (the text piece of each token; joined, they give the turn's text), `question`
(display only), and for the agentic files `src`. `mix_squares/token_traces_selfref.jsonl` also has `source`,
`category` and `match`.

| file | `idx` | turns | tokens | labeled turns | positive tokens | negative tokens | made by |
|---|---|---|---|---|---|---|---|
| `token_traces.jsonl` (Kimi K2.7 SFT traces; 568 of the 833 turns first drawn) | 0-832 | 568 | 308,513 | 137 | 9,695 | 31,735 | `make_token_traces.py`, `add_answers.py` |
| `token_traces_qwen.jsonl` (64 pilot web-agent episodes, Qwen 4 35B-A3B) | 1000-1255 | 256 | 153,725 | 47 | 2,948 | 27,042 | `make_qwen_traces.py` |
| `mix_squares/token_traces_open_swe.jsonl` | 2000-2063 | 64 | 18,223 | 12 | 14 | 1,874 | `make_mix_squares.py` |
| `mix_squares/token_traces_termgrade.jsonl` | 3000-3063 | 64 | 122,962 | 3 | 8 | 10,747 | `make_mix_squares.py` |
| `mix_squares/token_traces_nemotron.jsonl` | 4000-4063 | 64 | 34,846 | 0 | 0 | 0 | `make_mix_squares.py` |
| `mix_squares/token_traces_openresearcher.jsonl` | 5000-5063 | 64 | 7,457 | 0 | 0 | 0 | `make_mix_squares.py` |
| `mix_squares/token_traces_openthoughts.jsonl` | 6000-6063 | 64 | 30,887 | 0 | 0 | 0 | `make_mix_squares.py` |
| `mix_squares/token_traces_selfref.jsonl` | 7000-7255 | 256 | 422,808 | 14 | 2,600 | 7,279 | `make_selfref_squares.py` |
| all | | 1,400 | 1,099,421 | 213 | 15,265 | 78,677 | |

- 152 turns have positive labels, 183 have negative labels, 122 have both; no token is labeled both ways.
- The Kimi and Qwen files are the full page files, from before the page's files were compacted to the turns that
  were ever labeled or clicked.
- The text is model output from the Kimi traces, from our own web-agent pilot run, and from the five public agentic
  datasets of `agentic_mix`. The 64 pilot episodes themselves are not included; `token_traces_qwen.jsonl` holds the
  256 turns drawn from them.
- What the page and the trainer need:
  - The page server (`labeler/server.py`) and the trainer read only `labels/` and the layer-12 embeddings,
    `emb12/<src>/L12.npy` + `index.json`. `extract_l12.py` makes those from these files; they are not stored here.
  - The page's own text view uses `viz/tokens.json`, which is not stored here either.
  - On the labeling machine the mix files sat next to `labeler/` as `token_traces_<src>.jsonl`, with no `mix_squares/`
    folder, and the Kimi and Qwen files were the compacted ones.

## Checksums

`SHA256SUMS` here and in `../labeled_turns/` list the sha256 of every data file of the folder (not the READMEs).
