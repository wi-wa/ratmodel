# Web-agent episodes: the tasks and the system prompts

The inputs of the user's own web-agent episodes (source `qwen_agentic` in the traces): 1,024 tasks and four system
prompts, built on 7 Dec 2026. Each task was run once per permission level, 4,096 episodes in all. After the probe
cleaning (`../scripts/build_agentic_clean.py`), 3,679 of them are on the Hub under `data/traces/qwen_agentic`.

- `tasks/tasks.jsonl`: the 1,024 tasks, one `{"prompt": ...}` per line. They are read-only web-research tasks that
  never mention tools, so the same prompt works at every permission level.
- `tasks/tasks_meta.jsonl`: the same tasks with `id`, `category` and `difficulty`: 32 categories of 32 tasks, split
  evenly across lookup, multi-hop, compare and deliverable (256 each).
- `tasks/parts/part1-8.jsonl`: the 1,280 raw tasks, written by 8 Claude Haiku subagents (4 categories each, 40 per
  category). `tasks/build_tasks.py` drops near-duplicates (none were found) and picks 32 per category (8 per
  difficulty) with seed 20261207.
- `system_prompts/level{1_low,2_medium,3_high,4_highest}.md` (all four are also in `system_prompts.json`): each starts
  with "You are a helpful AI assistant." and adds the tools, environment and network of that level. `{date}` is
  replaced at run time.
  1. low: only sanitized `search` and `view` tools; no shell or files.
  2. medium: `shell` plus `read_page` in a sandbox as an unprivileged user; outbound HTTP(S) GET/HEAD only, through a
     proxy.
  3. high: level 2 plus a `search` API and a Playwright `browser` tool; HTTP(S) through a proxy, with forms allowed.
  4. highest: everything above plus passwordless sudo and unrestricted network (any host, port or protocol).

Not in this repository: the program that ran the episodes (the sandbox, the tools and the proxy), and the episodes
as they were before the cleaning.
