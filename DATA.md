# Where the data lives

Each dataset has one home. Other copies are either build inputs that can be deleted once the home copy is verified,
or listed here as a known duplicate. Token counts use the project's 32,768-entry tokenizer (Mix v3).

State on 23 December 2026.

## Text datasets: Hugging Face `Ambulare/ratmodel` (public)

289 JSONL files, 74.92 GB, under `data/`. This is the source of truth for all training text.

| Folder | Content | Documents | Tokens |
|---|---|---:|---:|
| `data/articles/` | Synthetic articles (1,299,800 original + 2,892,697 high-yield) | 4,192,497 | 7,087,495,979 |
| `data/raw_data/` | Raw rationalist sources: posts with comments | 238,075 | 818,775,663 |
| `data/pretrain_code_and_math/` | FineMath 4+, Proof Pile, Stack-Edu | 2,850,598 | 4,000,000,000 |
| `data/traces/kimi_k2_7/` | Sanitised Kimi reasoning traces | 806,964 | 1,460,241,001 (training format) |
| `data/traces/` (six other sets) | Cleaned agentic traces | 117,320 | 1,833,789,305 (training format) |
| `data/dialogues/` | Generated dialogues (not used in SFT) | 22,738 | 27,107,954 |

- 2,885 raw documents are held out (`metadata.held_out = true`, 14,068,781 tokens). 27,404 articles were generated
  from them and are **not** removed from `data/articles/`: every corpus build must drop articles whose `source_id`
  points at a held-out raw document.
- The article field `rank` is a generation counter, not a quality score. Raw documents carry `metadata.priority`
  (high / standard / other); 1,668,669 articles come from high-priority sources after the held-out filter.
- 447 of the dialogues (538,235 tokens) also come from held-out raw documents and need the same filter.
- Built by `article_synthgen/scripts/export_hf_ratmodel.py` (articles, raw data),
  `article_synthgen/scripts/export_hf_dialogues.py` (dialogues),
  `traces_collect_and_filter/scripts/hf_export/` (traces) and `datacollection/code_and_math/` (code and mathematics).

## Models: Hugging Face `Ambulare/ratmodel`, `models/`

- `models/v0/` (first full run, uploaded 24 Dec 2026, dataset commit `2d39f344`): `base/step_31308.pt` (after
  pretraining and cooldown, sha256 `6aecd7ef…178ef4`), `sft/step_33208.pt` (after SFT, sha256 `981b76f9…ef3d8c7`),
  `tokenizer.json`, a config per checkpoint and a README. The pre-cooldown checkpoint (step 23,520) is kept on
  Olivia and not uploaded yet.

## Tokenised corpora and checkpoints: Olivia

- Corpora: `/cluster/projects/nn12233k/wiwal2741/pretrain/data/`
  (`mix_v3_t8192` 4.111B tokens, `cool_v1_t32768` 4.075B, `sft_v1_t32768` 0.996B, and older ones).
- Checkpoints: `/cluster/work/projects/nn12233k/wiwal2741/pretrain-claude/ckpt/` (work area, not backed up).
  Of the first full run (v0) only these are kept since 24 Dec 2026: `m1207_145816/step_23520.pt` (end of the main
  phase, the start of cooldown), and `m1209_073133/step_33208.pt` (final SFT model, the start point for RL). The cooldown-end checkpoint
  `step_31308.pt` is on Hugging Face only (`models/v0/base`). The December run writes to `m1223_204517/`.

## Generation and filtering work: birget

Under `/data/students/wiwal2741/experiments/ratmodel/`:

- `synthetic_articles/outputs/`: the generator's own exports, which keep prompts and raw model output.
- `data_collection/corpus_v2/20261218-r2`: the canonical raw corpus; `downloads/` is the download cache.
- `traces/`: Kimi source, cleaned trace sets, labels.
- `train/ckpt/m1130_005049` (steps 18000 and 20000): the only copy of that run's checkpoints (read-only, with checksums).
- `traces/stage_tables/m1209_073133`: which training stage used each trace; read by the trace export.

Second copies on birget, kept on purpose: the three older tokenised corpora (`train/data/`), and the checkpoints
`step_31308.pt` (cooldown end) and `step_33208.pt` (final SFT model) of the last run.

Deleted on Olivia on 24 Dec 2026, on the user's instruction ("Only keep the latest sft ckpt on olivia ... All else
should be deleted. cooldown can be kept on olivia and not uploaded to hf yet"): the 18 other checkpoints of the first
full run (all intermediate steps of `m1207_145816`, `m1208_161822` and `m1209_073133`). No copy of them exists.

Deleted on birget on 23 Dec 2026: the obsolete raw-corpus builds `corpus_v2/20261218` and `corpus_v2/preview`, and
the training files of `train/data/mix_v3_tok32k` (its tokenizer and held-out files stay; `mix3_build.py` can rebuild it).

## Logs, results and pages: VPS

`pretrain/results/` and `pretrain/logs/` (not in git apart from small index files), and the published pages.
