# The tokenizer

`tokenizer.json` is the tokenizer of every corpus from `mix_v2_tok32k` on (`mix_v3_*`, `cool_v1_t32768`,
`sft_v1_t32768`, `r23_*`): each corpus folder carries a copy of this one file. 494,065 bytes, SHA-256
`1077325f6221991895e703418dbc0787a7fb5488a6623807830e588ee4aa10cc`. The same file is on the Hub as
`models/v0/tokenizer.json`.

It is a JSON object with five keys:

- `pattern`: the regular expression that splits text into pieces;
- `tokens`: 32,759 byte strings in base64; the position in the list is the id;
- `special`: the eight special tokens `<bos>`, `<think>`, `</think>`, `<user>`, `<assistant>`, `<end_of_turn>`,
  `<tool>`, `</tool>`, ids 32759 to 32766;
- `bos` (32759) and `eos` (32767). 32,768 ids in all.

The code reads it with `tiktoken` (`pat_str` is `pattern`, `mergeable_ranks` are the decoded `tokens` in order), for
example `enc()` in `scripts/cool_build.py` and `src/sample.py` of `evals_and_rl/rl_and_evals`.
