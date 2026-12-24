# Code and mathematics selection

These scripts selected and exported `data/pretrain_code_and_math/` of the Hugging Face dataset `Ambulare/ratmodel`
on 23 December 2026: FineMath 4+, Proof Pile and Stack-Edu, 4.0B tokens in 2,850,598 documents.

They are copied unchanged from birget, where they ran inside one working folder
(`synthetic_articles/outputs/hf-ratmodel-code-math-20261223/`). Every path in them is relative to that folder:

- `inputs/*.json` lists the upstream files to download, each with its repository, revision, size and SHA-256.
  These manifests are included here.
- `inputs/<source>/`, `official/`, `candidates/`, `logs/` and `release/` are created by the scripts and are not in git.
- `candidates.py` reads the tokenizer at `../../../train/data/mix_v3_t8192/tokenizer.json`.

`describe.py` writes the published folder's own `README.md`. `requirements.txt` lists the packages needed beyond the
article generation environment.

`screen.py` adds the names in the environment variable `RATMODEL_PRIVATE_NAMES` (account names, with `|` between them) to its release screen and stops when the variable is not set. It may be empty. The names are private, so they are not kept in this repository.
