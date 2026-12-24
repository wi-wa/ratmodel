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

`sft/` is still to be filled in: the SFT scripts are inside `pretrain/scripts/` until the December 2026 run's main
phase is under way.

There is one branch, `main`, and all code on it is current. Pull with rebase before pushing; never force-push.

## Rules

- Code lives only here. Every machine gets it with `git pull`; a run records the commit it was started from.
- Each dataset has exactly one home, listed in `DATA.md`. Do not commit data, checkpoints, logs or credentials.
- Each subproject has its own `README.md` with the details.

## Machines

- **Olivia** (Sigma2, GH200 GPUs): training. Code and corpora in the project's folder of the project area
  (`$PROJECT` in this repository's documents), checkpoints in the work area (`$WORK`).
- **birget** (University of Bergen, A100 GPUs): was used for data collection, article generation and trace
  filtering until 24 Dec 2026. No code copy is left there; `DATA.md` lists what data remains (`$BIRGET_ROOT`).
- **VPS**: coordination, dashboards and this repository's working copy. No GPUs and no datasets.
