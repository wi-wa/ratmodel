# Article selection trials

The files preserve historical observations and estimates. Use [generation records](../../generation_records/README.md) for final run counts.

| File | What was measured |
|---|---|
| diversity.json and diversity-scores.csv | The 18 December pilot compared 14 prompt policies on 12 inputs from six records. For each policy, Qwen judged shuffled groups of three drafts. The joint planner scored 29 useful distinct arguments out of 36, the production baseline 17. The writer and judge used the same model. The small sample and self-review limit the conclusion. |
| pilot.json | The evidence pilot kept 458 of 2,315 successful writes under model review. The independent review was pending. Pilot drafts are outside the continuation release. |
| capacity.json | The estimated number of evidence inputs and assignments by kind and length. |
| yield-17.json | Early results after 17 continuation shards. The 69,632 inputs yielded 25,776 model passes and 43,372,171 article-text tokens. The projections use this partial run. |
| size.json | Projected article and token counts under different visit caps. The final high-yield selection corresponds to new_clean_only, with 86,194 parents. |

See the prompt and selection scripts under scripts/ for the methods. The score rows retain only short experiment keys, policies, groups and measurements. Raw drafts and reviewer messages are excluded.
