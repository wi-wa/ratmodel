# Token probes used to clean the SFT traces

Three small per-token classifiers on top of a frozen language model's hidden states. Each gives every token of an
assistant turn a probability p that the token belongs to content the user marked for removal. All three were trained
in the "kimi-grid" token-labeling page on hand-made token labels, and each cleaned one dataset.

| file | probe saved | what it cleaned | W2 shape (context) | extra layers | val. balanced accuracy (seed mean) |
|---|---|---|---|---|---|
| `kimi_sft_probe_20261206.npz` | 6 Dec 2026 | Kimi K2.7 SFT traces, 1,344,940 conversations -> `cleaned_kimi_sft` | (1, 20, 64000) (ctx 12) | 0 | 0.890 (0.889) |
| `web_agent_episodes_probe_20261208.npz` | 7 Dec 2026 (file dated 8 Dec) | 4,096 Qwen 4 35B-A3B web-agent episodes -> `agentic_traces_cleaned` | (1, 32, 64000) (ctx 12) | 1 | 0.883 (0.879) |
| `agentic_mix_probe_20261208.npz` | 8 Dec 2026 | `agentic_mix` (5 public agentic datasets) -> `agentic_mix_cleaned` | (1, 16, 53760) (ctx 10) | 1 | 0.882 (0.878) |

Each file holds one seed (the best of its run) as float32 arrays, plus `meta`: a JSON string with the training config,
the seed and the final train/val metrics. There is no text, no trace ids and no paths.

**Status, 24 Dec 2026.**
- The labeling page's server (`labeler/server.py`) was stopped on 24 Dec 2026 and is retired.
- The layer-12 activations of the labeled turns (`emb12/`, 3.8 GB) were deleted on the user's decision. To recompute
  them, run `scripts/extract_l12.py` on the token files in `labeled_turns/` with the public K2-Horizon-3.7B weights at
  revision `be17816c7c029f94a87ffd45602019cc1dfc750c` (step 2 of "Rebuilding each probe's label set" below).
- The raw Kimi set that the Kimi probe cleaned is the public Hugging Face dataset
  [`cm00cm/kimi-k2.7-open-perfectblend-regenerated`](https://huggingface.co/datasets/cm00cm/kimi-k2.7-open-perfectblend-regenerated)
  at commit `61c25e3e7255d1ef5cd32b390d8e8ecaa07b5c4b` (the commit it had on 24 Dec 2026). The copy that was used had
  these four shards, and their sizes and sha256 hashes equal that commit's files:

  | shard | bytes | sha256 |
  |---|---|---|
  | `kimi-k2.7-open-perfectblend.shard0of4.jsonl` | 3,447,228,382 | `dba4c406c7b00e8e927a2a75302441ebede428b5f53f8939ccc414468eeb896a` |
  | `kimi-k2.7-open-perfectblend.shard1of4.jsonl` | 3,432,944,029 | `aad20b3dbe30459639f14f942d27e36cc4fb31f86651b5dea508a1268422d0f3` |
  | `kimi-k2.7-open-perfectblend.shard2of4.jsonl` | 3,445,505,985 | `69e5ae23b8b8cb880113ac158a8976a8b743cc911731451ad50d3ae9cac08c94` |
  | `kimi-k2.7-open-perfectblend.shard3of4.jsonl` | 2,708,618,677 | `d3f7b5cff3e30d72306f06b064dcdec6c264d9cdcfde8f97f0a3051a8bd32f1b` |

## Shared parts

### Embedding model and input
- Model: the public [IFM/K2-Horizon-3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B) (hidden size 2560, 36 blocks).
  The copy used matched upstream revision `be17816c7c029f94a87ffd45602019cc1dfc750c`.
- Features: the residual stream after **block 12**, with no final norm. That is one 2560-d vector per token, with no
  pooling. All tagging runs ran the model in bf16, cut after block 12.
- Sequence per assistant turn: `[BOS] + reasoning + [</ifm|think>] + answer`.
  - The reasoning and the answer are each tokenized alone with the K2-Horizon tokenizer, with no special tokens.
  - `</ifm|think>` is token id 250030.
  - The BOS and `</ifm|think>` positions are dropped, so there is one probability per reasoning/answer token.
  - For the agentic data, each tool call is written as `<tool_call>{"name": ..., "arguments": ...}</tool_call>` and
    joined to the content by newlines. The Kimi traces have no tool calls.
- Context: the probe for token i sees tokens i-ctx .. i+ctx, concatenated into 2560 x (2 ctx + 1) values. Positions
  outside the turn are zero vectors. Input standardization is folded into `W2`.

### Model
```
a = W2 @ z + b2                                   # z: context window, a: (h,)
x = W0b @ gelu(a) + b0b                           # gelu = tanh approximation
for each extra layer l: x = x + Wla[l] @ gelu(Wlb[l] @ x + blb[l]) + bla[l]
p = sigmoid(w @ x + b1)
```
The arrays carry a leading seed axis of size 1. `Wlb`/`blb`/`Wla`/`bla` also have a layer axis, which has size 0 for
the Kimi probe.

### Training
- Labels were made by hand in the labeling page by clicking tokens: positive = remove, negative = keep explicitly.
  Every other token is unlabeled and unused.
- The train/validation split is by turn, with a fraction `val_frac` of the labeled turns used for validation.
- The training embeddings came from the same model, cut after block 12, run in fp32 and stored as fp16.
- Optimizer (labeler/worker.py at the time of the 8 Dec probe): Adam (betas 0.9, 0.98), class-balanced mean log loss
  plus an L2 penalty `wd/2 * sum of squared weights`, and inverted dropout on the input and on every gelu output. The
  learning rate warms up over the first 10% of steps, stays constant, then decays linearly to 0 over the last 50%.
  Several seeds are trained together and the best seed by validation balanced accuracy is saved.
- Validation metrics are per token at threshold 0.5. "Balanced accuracy" is the mean of the accuracy on positives and
  the accuracy on negatives.
- Reproducing the training needs the label sets and the labeled turns' text. Both are published:
  - `labels/`: the final labels and the full click log;
  - `labeled_turns/`: every turn the labeling page showed, as token ids and text pieces.

  The section below says how to rebuild each probe's label set.

### Rebuilding each probe's label set
Each probe was trained on the labels as they stood when it was saved. To get that set, replay `labels/labels.log.jsonl`
in order up to the revision below. For each row and each position in `pos`:
- `on: true` gives the token label `cls` and removes the other label;
- `on: false` removes label `cls`.

`cls` is 1 (positive) when absent. Replaying to rev 2797 gives `labels/labels.json` exactly. Each set's counts equal
the train + validation totals in that probe's `meta`.

| probe | saved (UTC) | label revision: last click before the save | labeled turns | positive / negative tokens |
|---|---|---|---|---|
| `kimi_sft_probe_20261206.npz` | 6 Dec, ~21:12 | 2318 (6 Dec 15:58:02; the next click is 7 Dec 13:56) | 137 (all Kimi) | 9,695 / 31,735 |
| `web_agent_episodes_probe_20261208.npz` | 7 Dec, ~14:52 | 2544 (7 Dec 14:51:46; the next click is 8 Dec 11:48) | 184 (137 Kimi, 47 Qwen) | 12,643 / 58,777 |
| `agentic_mix_probe_20261208.npz` | 8 Dec, 13:55 | 2797 (8 Dec 13:52:04, the final state) | 213 (+12 Open-SWE, 14 self-reference, 3 termgrade) | 15,265 / 78,677 |

Retraining has no single command: training runs through the labeling page's backend. The steps:
1. Write the replayed set as `labels/labels.json`, in the form `{"rev": R, "labels": {idx: [positions]}, "neg": {idx: [positions]}}`.
2. Embed every token file on a GPU (the `emb12/` folders used for training were deleted on 24 Dec 2026). Download the
   model at revision `be17816c7c029f94a87ffd45602019cc1dfc750c`, e.g. `huggingface-cli download IFM/K2-Horizon-3.7B --revision be17816c7c029f94a87ffd45602019cc1dfc750c
   --local-dir K2-Horizon-3.7B`. Then run `python scripts/extract_l12.py K2-Horizon-3.7B <token file> emb12/<src>`
   for each `src`:

   | src | token file |
   |---|---|
   | kimi | `labeled_turns/token_traces.jsonl` |
   | qwen | `labeled_turns/token_traces_qwen.jsonl` |
   | open_swe, termgrade, nemotron, openresearcher, openthoughts, selfref | `labeled_turns/mix_squares/token_traces_<src>.jsonl` |

3. On a GPU machine, start `python labeler/worker.py --port <port> --token-file <file holding a secret> --emb <the
   emb12/<src> folders, comma-separated>`. (Until 24 Dec 2026, `labeler/server.py` started the worker on birget with
   ssh and `arun`. That copy has been deleted, so its wake/train buttons stop with "birget copy deleted 24 Dec 2026".
   The server itself was stopped on 24 Dec 2026. It needs `emb12/` to start.)
4. `POST /train` to the worker, with the secret in the `X-Token` header. Use the body that `train()` in `server.py`
   builds: `labels` and `neg` from `labels.json` and its `rev` as `labels_rev`; the probe's `meta["cfg"]` as `cfg`,
   with its `epochs`, `batch` and `num_seeds` and each grid key as a one-element `grid` list; and any job `id`.
   Poll `GET /job` until `done`; then `GET /probe` returns the best seed's npz.

What carries over and what doesn't:
- The validation split is fixed per turn: a turn is in validation iff `np.random.default_rng(1000 + idx).random() < val_frac`.
  So a retrain uses the same validation turns.
- Weights will not be bit-identical, because GPU training is nondeterministic.
- The two older probes were trained with `labeler/worker.py` as it was on 6 and 7 Dec. They read layer 12 of a
  36-layer fp16 store, which equals what `extract_l12.py` writes.

### Cleaning rule (the same for all three)
1. **Tag.** Every token with p > 0.8 tags its whole sentence. A sentence runs from just after the previous boundary
   token up to and including the next one; a boundary token is one whose text contains `.` `!` `?` or a newline.
   Reasoning and answer never share a sentence.
2. **Drop.** Rank the rows (conversations or episodes) by the share of their assistant tokens that are tagged, and
   drop the top fraction. The fraction differs per dataset (see below).
3. **Delete.** In the kept rows, delete the text of every tagged token from reasoning and content. A character covered
   by several tokens is kept if any of them is untagged. Tool calls are never edited.

### Scripts (in `../scripts` and `../labeler`)
| step | files |
|---|---|
| training embeddings | `extract_l12.py` (the two older probes used layer 12 of the 36-layer store made by `extract_layers.py`) |
| training | `labeler/worker.py` (train job, GPU; started by hand since 24 Dec 2026), `labeler/server.py` (labeling page backend; also does numpy prediction and evaluation) |
| turns to token files | `make_token_traces.py` (Kimi), `prep_agentic.py` (web-agent episodes), `prep_mix.py` (agentic_mix) |
| tagging | `tag_all.py --probe <file> --layer 12 --threshold 0.8`; add `--check <token file or folder>` for prepared token files |
| cleaning | `build_clean.py` (Kimi), `build_agentic_clean.py` (web-agent episodes), `build_mix_clean.py` + `build_agentic_clean_lib.py` (agentic_mix) |
| final SFT file | `compile_sft.py` (agentic_mix_cleaned + agentic_traces_cleaned) |

### Loading (numpy; works for all three files; X = (n, 2560) layer-12 vectors of one turn)
```python
import numpy as np; z = np.load("agentic_mix_probe_20261208.npz"); P = {k: z[k][0] for k in z.files if k != "meta"}
g = lambda v: 0.5 * v * (1 + np.tanh(0.7978845608 * (v + 0.044715 * v ** 3))); c = (P["W2"].shape[1] // 2560 - 1) // 2
Xp = np.pad(X, ((c, c), (0, 0))); Z = np.stack([Xp[i:i + 2 * c + 1].ravel() for i in range(len(X))])
h = g(Z @ P["W2"].T + P["b2"]) @ P["W0b"].T + P["b0b"]
for l in range(P["Wlb"].shape[0]): h = h + g(h @ P["Wlb"][l].T + P["blb"][l]) @ P["Wla"][l].T + P["bla"][l]
p = 1 / (1 + np.exp(-(h @ P["w"] + P["b1"][0])))      # (n,) probability per token
```

## Per probe

### kimi_sft_probe_20261206.npz
- Size 5,127,836 bytes; sha256 `7be8943eb52dbd4dd5b0543f561b03759b556c3ee913b7d5f3595ff584070044`.
- Saved 6 Dec 2026 (about 21:12 UTC by my notes; the file copy is dated 22:46 CET).
- Config: h 20, extra layers 0, ctx 12, lr 5e-5, wd 0.64, no dropout, val_frac 0.4, class-balanced, 4 epochs,
  batch 128, 4 seeds; this is seed 3.
- Input: the public dataset `cm00cm/kimi-k2.7-open-perfectblend-regenerated` (commit and shard hashes under "Status"
  at the top).
- Labels came from Kimi K2.7 traces only:

  | split | positive tokens | negative tokens |
  |---|---|---|
  | train | 7,217 | 20,016 |
  | validation | 2,478 | 11,719 |

- Validation balanced accuracy 0.890 (seed mean 0.889).
- Validated on the 568 labeled-page traces before the full run. Running the model in bf16 instead of fp32 changed the
  tags on 0.02% of tokens, and validation balanced accuracy was 0.890 either way.
- Tagged all 1,344,940 conversations (1,783,167 assistant turns, 2.764B tokens). 12.4% of tokens were tagged
  (reasoning 17.0%, answer 6.0%).
- Cleaning dropped the top **40%** of conversations by tagged share (cutoff 8.68%), leaving 806,964. In the rest
  52.0M tagged tokens were deleted, taking 1.286B tokens down to 1.234B.
- The exact sequence format on 6 Dec is as recorded on birget (`make_token_traces.py` / `tag_all.py` of that date):
  reasoning + answer as above, no tool calls.

### web_agent_episodes_probe_20261208.npz
- Size 8,210,920 bytes; sha256 `23a2e08981f25fdc43a7429909b3ecb9962d31399a27d6486db13fcc6fba3f00`.
- Saved 7 Dec 2026 (about 14:52 UTC by my notes; the file copy is dated 8 Dec 09:50 CET).
- Config: h 32, extra layers 1, ctx 12, lr 1e-4, wd 1, dropout 0.1 / 0.1, val_frac 0.4, 4 epochs, batch 128,
  16 seeds; this is seed 5.
- Labels came from Kimi traces plus Qwen 4 35B-A3B web-agent turns:

  | split | positive tokens | negative tokens |
  |---|---|---|
  | train | 9,264 | 36,086 |
  | validation | 3,379 | 22,691 |

- Validation balanced accuracy 0.883 (seed mean 0.879).
- Tagged every assistant turn of the 4,096 web-agent episodes (89.4M tokens); 1.0% of tokens were tagged.
- Cleaning dropped the top **10%** of episodes by tagged share (cutoff 3.90%), leaving 3,686. In the rest 655,741
  tagged tokens were deleted, plus 63,106 tagged tokens inside tool calls that were kept.

### agentic_mix_probe_20261208.npz
- Size 3,450,032 bytes; sha256 `e60557a1b168e24d1083f86bcfce032d5c635de989a2f545214063449033bfa7`.
- Saved 8 Dec 2026 13:55 UTC.
- Config: h 16, extra layers 1, ctx 10, lr 1e-3, wd 1, dropout 0.1 on the input / 0.2 on the hidden layer,
  val_frac 0.3, class-balanced, 16 epochs, full batch, 4 seeds; this is seed 0.
- Labels as of 8 Dec 13:52 UTC cover 213 turns:

  | source | turns |
  |---|---|
  | Kimi | 137 |
  | Qwen web-agent | 47 |
  | self-reference turns from agentic_mix | 14 |
  | Open-SWE | 12 |
  | termgrade | 3 |

  That is 15,265 positive and 78,677 negative tokens.

  | split | positive tokens | negative tokens |
  |---|---|---|
  | train | 11,260 | 53,998 |
  | validation | 4,005 | 24,679 |

- Validation (seed 0 / mean of 4 seeds):

  | | balanced accuracy | mean p on positives | 1 - mean p on negatives | log loss |
  |---|---|---|---|---|
  | seed 0 | 0.882 | 0.780 | 0.748 | 0.328 |
  | mean of 4 seeds | 0.878 | 0.787 | 0.742 | 0.338 |

- Tagged all 1,321,457 assistant turns of `agentic_mix` (593M tokens); 5.3% of tokens were tagged.
  - nemotron 16.4%
  - openresearcher 13.8%
  - openthoughts 2.2%
  - open_swe 0.8%
  - termgrade 0.3%
- Cleaning dropped the top **15% per source** by tagged share (20,052 of 133,686 rows). In the rest 21.1M tagged
  tokens were deleted; 0.45M tagged tokens inside tool calls were kept.
- `compile_sft.py` then joined the result with `agentic_traces_cleaned` into `agentic_cleaned_traces_sft.jsonl`
  (117,320 rows, 1.472B tokens).
