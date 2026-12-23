# ratmodel

A language model trained on LessWrong and other rationalist text, synthetic articles written from it, code and
mathematics, sanitised reasoning traces and cleaned agentic traces.

This repository holds all the code. It holds no data: see [DATA.md](DATA.md) for where each dataset lives.

## Subprojects

| Folder | What it does |
|---|---|
| `datacollection/` | Collects the raw source documents (LessWrong, Alignment Forum, other rationalist sources) and selects the code and mathematics data. |
| `article_synthgen/` | Generates synthetic articles from the raw source documents, and exports the text datasets to Hugging Face. |
| `traces_collect_and_filter/` | Collects reasoning and agentic traces, removes assistant-persona text from them, and builds the cleaned trace sets. |
| `pretrain/` | The mixture-of-experts model, its CUDA kernels, the trainer, the corpus builders, pretraining and cooldown. |
| `sft/` | Supervised fine-tuning after the cooldown: data build and launch. Uses the model in `pretrain/`. |
| `evals_and_rl/` | Evaluations and the reinforcement-learning stage (`rl_and_evals/`), and the LessWrong benchmark environment (`lesswrongbench/`). |

`datacollection/` and `sft/` are being filled in during the December 2026 integration: the data collection code is
coming from birget, and the SFT scripts are still inside `pretrain/scripts/`.

## Rules

- Code lives only here. Every machine gets it with `git pull`; a run records the commit it was started from.
- Each dataset has exactly one home, listed in `DATA.md`. Do not commit data, checkpoints, logs or credentials.
- Each subproject has its own `README.md` with the details.

## Machines

- **Olivia** (Sigma2, GH200 GPUs): training. Code in `/cluster/projects/nn12233k/wiwal2741/`.
- **birget** (University of Bergen, A100 GPUs): data collection, article generation and trace filtering.
  Code and working data under `/data/students/wiwal2741/experiments/ratmodel/`.
- **VPS**: coordination, dashboards and this repository's working copy. No GPUs and no datasets.
