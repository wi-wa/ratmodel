# kimi_probe: token probe used to clean the agentic SFT traces

`kimi_probe.npz` (3.4 MB, float32, numpy) is a small per-token classifier on top of a frozen language model's hidden
states. It gives every token of an assistant turn a probability p that the token belongs to content the user marked
for removal. It was trained in the "kimi-grid" token-labeling page and used to tag and clean
`agentic_mix` (2026-12-08).

## Input
- Embedding model: K2-Horizon-3.7B (hidden size 2560, 36 blocks), cut after **block 12**. The input is the residual
  stream after block 12 with no final norm: one 2560-d vector per token, with no pooling.
- Sequence fed to the model per assistant turn: `[BOS] + reasoning + [</ifm|think>] + answer`. The reasoning and the
  answer are each tokenized alone with the K2-Horizon tokenizer, with no special tokens. `</ifm|think>` is id 250030.
  In the answer, each tool call is written as `<tool_call>{"name": ..., "arguments": ...}</tool_call>`, joined to the
  content by newlines. The BOS and `</ifm|think>` positions are dropped, so there is one probability per
  reasoning/answer token.
- Context: the probe for token i sees the vectors of tokens i-10 .. i+10 (ctx = 10), concatenated into
  21 x 2560 = 53,760 values. Positions outside the turn are zero vectors. Input standardization is folded into `W2`.

## Model (single seed, h = 16, 1 residual block)
```
a = W2 @ z + b2                         # z: (53760,) context window, a: (16,)
x = W0b @ gelu(a) + b0b                 # gelu = tanh approximation
x = x + Wla @ gelu(Wlb @ x + blb) + bla
p = sigmoid(w @ x + b1)
```
The arrays carry a leading seed axis of size 1 (and a layer axis of size 1 for Wlb/blb/Wla/bla). `meta` is a JSON
string with the training config, the seed and the final train/val metrics. The file holds nothing else.

## Training data
- Labels were made by hand in the labeling page, by clicking tokens: positive = remove, negative = keep explicitly,
  and every other token is unlabeled and unused. Labels as of 2026-12-08 13:52 UTC cover 213 assistant turns:

  | source | turns |
  |---|---|
  | Kimi K2.7 SFT traces | 137 |
  | Qwen 4 35B-A3B web-agent turns | 47 |
  | self-reference turns from agentic_mix | 14 |
  | Open-SWE traces | 12 |
  | termgrade trajectories | 3 |

  That is 15,265 positive and 78,677 negative tokens.
- Split by turn: 30% of turns go to validation (11,260 pos / 53,998 neg tokens train; 4,005 / 24,679 val).
- Training: classes balanced, AdamW lr 1e-3, weight decay 1, dropout 0.1 on the input and 0.2 on the hidden layer,
  16 epochs, full batch. 4 seeds were trained and this file is seed 0, saved 2026-12-08 13:55 UTC.
- Embeddings for training were extracted in fp32. Tagging ran the model in bf16; on an earlier probe this changed
  the tags on 0.02% of tokens.
- Reproducing the training needs the label set (token positions in the labeled turns) and those turns' text. Neither
  is published here.

## Quality (validation turns, per token, threshold 0.5)
| | balanced accuracy | mean p on positives | 1 - mean p on negatives | log loss |
|---|---|---|---|---|
| this seed | 0.882 | 0.780 | 0.748 | 0.328 |
| mean of the 4 seeds | 0.878 | 0.787 | 0.742 | 0.338 |

## Cleaning rule
1. **Tag.** Every token with p > 0.8 tags its whole sentence. A sentence runs from just after the previous boundary
   token up to and including the next one; a boundary token is one whose text contains `.` `!` `?` or a newline.
   Reasoning and answer never share a sentence.
2. **Drop.** Within each source, the rows with the highest share of tagged assistant tokens are dropped (15% per
   source for agentic_mix).
3. **Delete.** In the kept rows, the text of every tagged token is deleted from reasoning and content. Tool calls are
   never edited.

On agentic_mix this tagged 5.3% of 593M assistant tokens.

## Scripts (in `../scripts` and `../labeler`)
| step | files |
|---|---|
| training embeddings | `extract_l12.py` |
| training | `labeler/worker.py` (train job, GPU), started from `labeler/server.py` (labeling page backend; it also does numpy prediction and evaluation) |
| turns to token files | `prep_mix.py`, `prep_agentic.py` |
| tagging | `tag_all.py --check <token files> --probe kimi_probe.npz --layer 12 --threshold 0.8` |
| cleaning | `build_mix_clean.py --drop-frac 0.15 --per-source`, `build_agentic_clean.py`, `build_agentic_clean_lib.py`, `build_clean.py` |
| final file | `compile_sft.py` |

## Loading (numpy; X = (n, 2560) layer-12 vectors of one turn)
```python
import numpy as np; z = np.load("kimi_probe.npz"); P = {k: z[k][0] for k in z.files if k != "meta"}
g = lambda v: 0.5 * v * (1 + np.tanh(0.7978845608 * (v + 0.044715 * v ** 3)))
Xp = np.pad(X, ((10, 10), (0, 0))); Z = np.stack([Xp[i:i + 21].ravel() for i in range(len(X))])
h = g(Z @ P["W2"].T + P["b2"]) @ P["W0b"].T + P["b0b"]; h = h + g(h @ P["Wlb"][0].T + P["blb"][0]) @ P["Wla"][0].T + P["bla"][0]
p = 1 / (1 + np.exp(-(h @ P["w"] + P["b1"][0])))      # (n,) probability per token
```
