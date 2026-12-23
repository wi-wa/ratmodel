# lwbench RL environment: spec for rl_and_evals

16,314 single-turn questions about the rationalist and AI-safety writing in the raw pretraining sources (31 sources:
LessWrong, Alignment Forum, Slate Star Codex / ACX, lab and research-org blogs, and rationalist fiction). Each has one
short correct answer that `\boxed{}` checks. No tools.

## Files
| | VPS / repo (source) | birget |
|---|---|---|
| environment (stdlib only) | `ratmodel/evals_and_rl/lesswrongbench/lwbench_env.py` | `/data/students/wiwal2741/experiments/ratmodel/lesswrongbench/env/lwbench_env.py` |
| data (16 MB, not in git) | `ratmodel/evals_and_rl/lesswrongbench/data/lwbench.jsonl` | `.../lesswrongbench/env/data/lwbench.jsonl` |
| tests | `ratmodel/evals_and_rl/lesswrongbench/tests/test_env.py` | `.../lesswrongbench/env/tests/test_env.py` |

## Interface
`LWBenchEnv` follows `rl/env.py` `Env` (it subclasses `rl.env.Env` when `rl` is importable): `tools = False`,
`prompt(problem)`, `turn_end(...) -> None`, `answer(text)`, `reward(problem, text, ended)`. `load(path)` reads the jsonl.

Integrating into `scripts/rl_train.py`:
1. Copy `lwbench_env.py` to `rl/lwbench.py`.
2. Add `--env lwbench` → `env = LWBenchEnv()`.
3. Pass `--train <birget path>/env/data/lwbench.jsonl`. The existing `load()` works unchanged: it calls
   `env.prompt(p)` per row, and `rollouts()` passes `"</think>" + reply` to `env.reward` and `env.answer`, as it does
   for MathEnv.

There is no eval split. If you want one, hold out by `doc_id`, because several questions come from the same document.

## Prompt
The chat template is the same as MathEnv's: `<user>{body}<end_of_turn>\n think <assistant><think>`.

- free: `{question}\n\nGive the final answer as \boxed{answer}, with only the short answer (a number, name or term) in the box.`
- multiple choice: `{question}\n\nA. {opt}\nB. {opt}\n...\n\nGive the letter of the correct option as \boxed{letter}.`
- passage questions (either format) start with `Here is an excerpt from "{title}" ({source_name}):\n\n{excerpt}\n\n`.

The option order is fixed in the data. It was shuffled once per question, and the correct letter is spread about evenly.

Prompt lengths: median 120 tokens, 99th percentile 459, max 1,186. The default `--max_prompt 1024` drops 2 questions.

## Reward
The reward is 1.0 only if all three hold:
- the rollout ended its turn (`ended`);
- it contains `</think>`;
- the last `\boxed{}` after `</think>` is correct.

Otherwise it is 0.0. There is no partial credit and no reward for formatting alone. A grader exception gives 0 and never raises.

- **Multiple choice:** the box must hold the right letter (`B`, `(B)`, `B.`, `B) text`).
- **Free answers** (`grade_free`):
  - LaTeX is undone (`\text{}`, `\frac`, `\times`, `^{}`, `\%`).
  - The answer is correct if any of these holds:
    - it equals the answer or an alias, ignoring case, articles and hyphens;
    - it names the same people or things in any order;
    - it has at most 8 words and contains the answer as whole words;
    - for numeric keys, the first number is within `tolerance` (`2 x 10^10`, `9/4` = `9:4`, `20 billion`, `0.002` = `0.2%`).
  - A box that lists alternatives (`or`, `;`, `/`, a comma list, or `and` when the key has no `and`) is wrong.

## Record
```
id, source, source_name, doc_id, title,
kind      knowledge | reasoning | passage
format    free | mc_small (3-4 options) | mc_large (5-12 options)
question, excerpt (passage only, else null)
options (list or null), correct (0-based index or null)
answer (for multiple choice: the text of the correct option), aliases (list), tolerance (number or null)
```

| | free | mc_small | mc_large |
|---|---|---|---|
| knowledge | 4,426 | 1,563 | 1,531 |
| reasoning | 3,017 | 1,143 | 1,117 |
| passage | 1,876 | 764 | 877 |

## Baseline: SFT step_33208
Measured on 2,000 random questions × 32 rollouts, temperature 1, cut at 2,048 tokens.

- **Reward 0.7%.** The model rarely uses the box on these questions: only 3.9% of rollouts do. It writes `Answer: X` or a bare letter instead.
- **Rollout length:** 45% are cut at 2,048 tokens, and the mean length is about 1,200 tokens.
- **Accuracy ignoring the box rule:** about 9%.
  - knowledge/free 1.6%
  - reasoning/free 8%
  - passage/free 10%
  - multiple choice near chance
- **Expect few groups with signal at the start:** about 15% at n = 32 have any correct rollout, so most early groups are all zero until the model learns to box.

## Check
`python3 tests/test_env.py data/lwbench.jsonl` runs these checks:
- 121 grader cases;
- 14 environment cases;
- every question's own key, boxed, scores 1.
