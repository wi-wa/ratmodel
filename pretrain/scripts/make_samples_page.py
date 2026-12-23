"""One page with a run's sample completions over training: the samples of its checkpoints (scripts/ckpt_samples.py) and
those written during the run ("sample" records of results/<run>.jsonl), merged by step. Standard library only.

  python3 scripts/make_samples_page.py --run m1207_145816 --extra results/m1207_145816_ckpt_samples.jsonl --out DIR
"""
import argparse, html, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--extra", action="append", default=[], help="JSON lines of ckpt_samples.py")
ap.add_argument("--title", default="")
ap.add_argument("--ref", default="", help="another run whose last in-run samples are shown under each prompt (same prompts)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

points, prompts = {}, {}
log = os.path.join("results", args.run + ".jsonl")
for path in ([log] if os.path.exists(log) else []) + args.extra:
    for line in open(path):
        if '"sample' not in line[:20]:
            continue
        r = json.loads(line)
        if "sample_prompts" in r:
            prompts.update(zip(r["sample_prompts"]["numbers"], r["sample_prompts"]["prompts"]))
        elif "sample" in r:
            s = r["sample"]
            if "prompts" in s:
                prompts.update(zip(s["numbers"], s["prompts"]))
                outs = dict(zip(s["numbers"], s["out"]))
            else:
                outs = dict(zip(sorted(prompts), s["out"]))
            points[s["step"]] = dict(outs=outs, src="checkpoint" if "ckpt" in s else "during the run")
steps = sorted(points)
E = html.escape
ref, ref_step = {}, None
if args.ref:
    rp = {}
    for line in open(os.path.join("results", args.ref + ".jsonl")):
        if line.startswith('{"sample_prompts'):
            r = json.loads(line)["sample_prompts"]; rp = dict(zip(r["numbers"], r["prompts"]))
        elif line.startswith('{"sample"'):
            r = json.loads(line)["sample"]; ref_step = r["step"]
            ref = {n: o for n, o in zip(sorted(rp), r["out"]) if rp.get(n) == prompts.get(n)}

cards = []
for n in sorted(prompts):
    rows = []
    for st in reversed(steps):
        o = points[st]["outs"].get(n)
        if not o:
            continue
        rows.append(f'<details{" open" if st == steps[-1] else ""}><summary>step {st:,} <span class="src">{points[st]["src"]}</span></summary>'
                    f'<div class="pair"><div><h4>greedy</h4><pre>{E(o["greedy"])}</pre></div>'
                    f'<div><h4>sampled</h4><pre>{E(o["sampled"])}</pre></div></div></details>')
    if n in ref:
        rows.append(f'<details class="ref"><summary>{E(args.ref)} at step {ref_step:,} <span class="src">earlier run, for reference</span></summary>'
                    f'<div class="pair"><div><h4>greedy</h4><pre>{E(ref[n]["greedy"])}</pre></div>'
                    f'<div><h4>sampled</h4><pre>{E(ref[n]["sampled"])}</pre></div></div></details>')
    cards.append(f'<section><h3>[{n}]</h3><pre class="prompt">{E(prompts[n])}</pre>{"".join(rows)}</section>')

title = args.title or f"Samples of {args.run}"
page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(title)}</title><style>
:root {{ --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --card:#fff; --line:#e3e2dc; --prompt:#f1efe7; --accent:#2f5d8a; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17181a; --fg:#e6e4de; --muted:#9a988f; --card:#1f2023; --line:#33342f; --prompt:#2a2b27; --accent:#8fb6dd; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,sans-serif; margin:0 auto; max-width:1100px; padding:16px; }}
h1 {{ font-size:1.3em; margin:0 0 4px; }} .sub {{ color:var(--muted); margin:0 0 18px; }}
section {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 14px; margin:0 0 14px; }}
h3 {{ margin:0 0 6px; font-size:1em; color:var(--accent); }} h4 {{ margin:6px 0 2px; font-size:.8em; color:var(--muted); font-weight:600; text-transform:uppercase; letter-spacing:.04em; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.45 ui-monospace,Menlo,monospace; }}
pre.prompt {{ background:var(--prompt); padding:8px; border-radius:6px; margin-bottom:6px; }}
details {{ border-top:1px solid var(--line); padding:6px 0; }} summary {{ cursor:pointer; font-weight:600; }}
details.ref summary {{ color:var(--muted); }}
.src {{ color:var(--muted); font-weight:400; font-size:.85em; margin-left:6px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
</style></head><body><h1>{E(title)}</h1>
<p class="sub">Steps: {", ".join(f"{s:,}" for s in steps) or "none yet"}. Base-model completions (256 tokens, greedy and sampled at the run's
temperature, fixed noise per prompt so steps are comparable). Newest step open; tap a step to compare.</p>
{"".join(cards)}</body></html>"""
os.makedirs(args.out, exist_ok=True)
open(os.path.join(args.out, "index.html"), "w").write(page)
print(f"{len(steps)} steps, {len(prompts)} prompts -> {args.out}/index.html")
