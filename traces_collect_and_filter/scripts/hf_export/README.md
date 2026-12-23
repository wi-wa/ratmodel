# Hugging Face export of the traces

`build.py` wrote `data/traces/` of the Hugging Face dataset `Ambulare/ratmodel` on 23 December 2026, and `validate.py`
checked the result. Both are copied from birget, where they were run from the article generation folder
(`synthetic_articles/`), so their relative paths start there. One line differs from the copies that ran: `R`.

| Name in the scripts | What it points at |
|---|---|
| `T` | the release folder that was written, `outputs/hf-ratmodel-traces-20261223` |
| `H` | the release folder of the raw data and articles, `outputs/hf-ratmodel-20261221` |
| `A`, `K` | the cleaned agentic and Kimi trace sets under `../traces/` |
| `R` | the per-trace stage tables `agentic_traces.csv` and `kimi_k2_7.csv` in `../traces/stage_tables/m1209_073133`, which record the training stages that used each trace |

When the scripts ran, `R` was a temporary folder on birget. The tables were moved to the folder above the same day;
it is read-only and has a `SHA256SUMS` file.
`build.py` masks values that match its credential patterns and counts them in each row's `redactions` field.
