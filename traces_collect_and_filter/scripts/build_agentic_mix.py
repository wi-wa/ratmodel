#!/usr/bin/env python3
"""agentic_mix: up to 300M tokens from each of 5 agentic datasets, rows with 1,000 < tokens < 32,000, in one shared
OpenAI-style chat file.

Sources (downloaded to hf_downloads/agentic_mix):
  open_swe        nvidia/Open-SWE-Traces config v2.0 (data/*/qwen38_flash_next/**: Qwen3.8-Flash-Next, 5 harnesses)
  termgrade       ai-and/termgrade-trajectories config trajectories_messages
  nemotron        nvidia/Nemotron-SFT-Agentic-v4 (knowledge_agent + tool_calling)
  openresearcher  OpenResearcher/OpenResearcher-Dataset (all 16 seeds; harmony format converted, see to_openresearcher)
  openthoughts    open-thoughts/OpenThoughts-Agent-SFT-100K (assistant "<think>..</think>" moved to reasoning_content)
Row: {source, id, messages: [{role, content, reasoning_content?, tool_calls? [{id,type,function:{name,arguments}}],
tool_call_id?, name?}], tools: [tool definitions], n_tokens, meta: JSON string with every other original field}.
n_tokens (K2-Horizon tokenizer) = tokens of json(tools) + per message: role, reasoning, content, tool-call names and
arguments (each piece tokenized as one text joined by newlines).
Pass 1 normalizes and counts every row, keeps the eligible ones in work/<unit>.jsonl; pass 2 draws eligible rows of each
source in random order (seed 0) until the next one would pass 300M, and writes them shuffled across sources to
OUT/agentic_mix.jsonl with stats.json.
  python build_agentic_mix.py --src hf_downloads/agentic_mix --out agentic_mix
"""
import argparse, ast, glob, json, os, random, re, sys, time
import numpy as np
from multiprocessing import Pool
from local_config import get

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tokenizer", help="default: $BIRGET_ROOT/traces/K2-Horizon-3.7B/tokenizer.json")
ap.add_argument("--lo", type=int, default=1000); ap.add_argument("--hi", type=int, default=32000)
ap.add_argument("--budget", type=int, default=300_000_000); ap.add_argument("--procs", type=int, default=64)
ap.add_argument("--block-mb", type=int, default=64)
A = ap.parse_args()
A.tokenizer = A.tokenizer or os.path.join(get("BIRGET_ROOT"), "traces/K2-Horizon-3.7B/tokenizer.json")
G = {}
THINK = re.compile(r"\A\s*<think>(.*?)</think>\s*", re.S)


def tc_norm(tcs):
    if not tcs:
        return None
    if isinstance(tcs, str):
        tcs = json.loads(tcs)
    out = []
    for c in tcs:
        f = c.get("function") or {}
        args = f.get("arguments")
        out.append({"id": c.get("id"), "type": "function", "function": {"name": f.get("name"), "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    return out


def msg(role, content=None, reasoning=None, tool_calls=None, **kw):
    m = {"role": role, "content": content if content is not None else ""}
    if reasoning: m["reasoning_content"] = reasoning
    if tool_calls: m["tool_calls"] = tool_calls
    for k, v in kw.items():
        if v is not None: m[k] = v
    return m


def to_openai_like(r, msgs_key="messages"):
    return [msg(m["role"], m.get("content"), m.get("reasoning_content"), tc_norm(m.get("tool_calls")),
                tool_call_id=m.get("tool_call_id"), name=m.get("name")) for m in (r.get(msgs_key) or [])]


def to_openthoughts(r):
    out = []
    for m in r["conversations"] or []:
        c = m.get("content") or ""; reasoning = None
        if m["role"] == "assistant":
            g = THINK.match(c)
            if g: reasoning, c = g.group(1).strip("\n"), c[g.end():]
        out.append(msg(m["role"], c, reasoning))
    return out


def to_openresearcher(r):
    """Harmony -> chat: developer text = system message; system part's browser tools = tools; assistant analysis text =
    reasoning; assistant message with a recipient = tool call (name = recipient, arguments = text); final = content;
    tool messages keep the tool name and point at the call. One assistant turn ends at a tool call or the final message."""
    text = lambda m: "".join((p.get("text") or "") for p in (m.get("content") or []))
    out, tools, sysinfo, cur, nid = [], [], {}, None, 0
    def flush():
        nonlocal cur
        if cur is not None: out.append(cur); cur = None
    for m in r["messages"] or []:
        role = m["role"]
        if role == "system":
            p = (m.get("content") or [{}])[0]
            sysinfo = {k: p.get(k) for k in ("model_identity", "conversation_start_date", "knowledge_cutoff", "reasoning_effort")}
            for ns, spec in (p.get("tools") or {}).items():
                for t in (spec or {}).get("tools") or []:
                    params = {k: v for k, v in (t.get("parameters") or {}).items() if v is not None}
                    if "properties" in params: params["properties"] = {k: {kk: vv for kk, vv in v.items() if vv is not None} for k, v in params["properties"].items() if v is not None}
                    tools.append({"type": "function", "function": {"name": f"{ns}.{t['name']}", "description": t.get("description"), "parameters": params}})
        elif role == "developer":
            flush(); out.append(msg("system", text(m)))
        elif role == "user":
            flush(); out.append(msg("user", text(m)))
        elif role == "assistant":
            if cur is None: cur = msg("assistant", "")
            if m.get("recipient"):
                nid += 1; cur["tool_calls"] = [{"id": f"call_{nid}", "type": "function", "function": {"name": m["recipient"], "arguments": text(m)}}]; flush()
            elif m.get("channel") == "final":
                cur["content"] = text(m); flush()
            else:
                cur["reasoning_content"] = (cur.get("reasoning_content", "") + ("\n" if cur.get("reasoning_content") else "") + text(m))
        elif role == "tool":
            flush(); out.append(msg("tool", text(m), tool_call_id=f"call_{nid}", name=m.get("name")))
    flush()
    return out, tools, sysinfo


def tools_norm(t):
    if t is None: return []
    if isinstance(t, str): t = json.loads(t)
    return [json.loads(x) if isinstance(x, str) else x for x in t]


def count(tok, msgs, tools):
    parts = [json.dumps(tools, ensure_ascii=False)] if tools else []
    for m in msgs:
        parts += [m["role"], m.get("reasoning_content") or "", m.get("content") or ""]
        for c in m.get("tool_calls") or []:
            parts += [c["function"]["name"] or "", c["function"]["arguments"] or ""]
    return len(tok.encode("\n".join(parts), add_special_tokens=False).ids)


def units():
    S = A.src; u = []
    for f in sorted(glob.glob(f"{S}/Open-SWE-Traces/data/*/qwen38_flash_next/**/*.parquet", recursive=True)): u.append(("open_swe", f, None))
    for f in sorted(glob.glob(f"{S}/termgrade-trajectories/data/messages/*.parquet")): u.append(("termgrade", f, None))
    for f in sorted(glob.glob(f"{S}/OpenResearcher-Dataset/seed_*/*.parquet")): u.append(("openresearcher", f, None))
    for f in sorted(glob.glob(f"{S}/OpenThoughts-Agent-SFT-100K/data/*.parquet")): u.append(("openthoughts", f, None))
    for f in sorted(glob.glob(f"{S}/Nemotron-SFT-Agentic-v4/data/*.jsonl")):
        size, step = os.path.getsize(f), A.block_mb << 20
        u += [("nemotron", f, (s, min(s + step, size) - 1)) for s in range(0, size, step)]
    return u


def rows(src, path, rng):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for g in range(pf.num_row_groups):
            for i, r in enumerate(pf.read_row_group(g).to_pylist()):
                yield f"{g}:{i}", r
    else:
        s, e = rng
        with open(path, "rb") as f:
            if s: f.seek(s - 1); f.readline()
            while f.tell() <= e:
                pos = f.tell(); line = f.readline()
                if not line: break
                yield str(pos), json.loads(line)


def normalize(src, path, key, r):
    rel = os.path.relpath(path, A.src)
    if src == "open_swe":
        msgs, tools = to_openai_like(r), tools_norm(r.get("tools"))
        rid = r["trajectory_id"]; harness = rel.split("/")[2]
        meta = {k: v for k, v in r.items() if k not in ("messages", "tools")}; meta.update(harness=harness, subset="/".join(rel.split("/")[4:-1]))
    elif src == "termgrade":
        msgs, tools, rid = to_openai_like(r), [], r["trial"]
        meta = {k: v for k, v in r.items() if k != "messages"}
    elif src == "nemotron":
        msgs, tools, rid = to_openai_like(r), tools_norm(r.get("tools")), r["uuid"]
        meta = {k: v for k, v in r.items() if k not in ("messages", "tools")}; meta["subset"] = os.path.basename(path)[:-6]
    elif src == "openresearcher":
        msgs, tools, si = to_openresearcher(r); seed = rel.split("/")[1]
        rid = f"{seed}-{r['qid']}"; meta = {k: v for k, v in r.items() if k != "messages"}; meta.update(seed=seed, harmony_system=si)
    else:
        msgs, tools = to_openthoughts(r), []
        rid = f"{r['trial_name']}-{r['episode']}"; meta = {k: v for k, v in r.items() if k != "conversations"}
    meta["source_file"], meta["source_row"] = rel, key
    return rid, msgs, tools, meta


def init():
    from tokenizers import Tokenizer
    G["tok"] = Tokenizer.from_file(A.tokenizer)


def work(u):
    src, path, rng = u
    name = f"{src}__" + os.path.relpath(path, A.src).replace("/", "__") + (f"__{rng[0]}" if rng else "")
    outp = os.path.join(A.out, "work", name + ".jsonl"); statp = outp[:-6] + ".npz"
    if os.path.exists(statp):
        return name, dict(np.load(statp))
    ns, offs = [], []; seen = bad = 0
    with open(outp + ".tmp", "w") as fo:
        for key, r in rows(src, path, rng):
            seen += 1
            try:
                rid, msgs, tools, meta = normalize(src, path, key, r)
            except Exception as ex:
                bad += 1; continue
            if not msgs:
                bad += 1; continue
            n = count(G["tok"], msgs, tools)
            ns.append(n)
            if A.lo < n < A.hi:
                offs.append((fo.tell(), n))
                fo.write(json.dumps(dict(source=src, id=rid, messages=msgs, tools=tools, n_tokens=n,
                                         meta=json.dumps(meta, ensure_ascii=False, default=str)), ensure_ascii=False) + "\n")
    os.replace(outp + ".tmp", outp)
    st = dict(n_all=np.array(ns, np.int64), off=np.array([o for o, _ in offs], np.int64), n_ok=np.array([n for _, n in offs], np.int64),
              seen=np.int64(seen), bad=np.int64(bad))
    np.savez(statp, **st)
    return name, st


if __name__ == "__main__":
    os.makedirs(os.path.join(A.out, "work"), exist_ok=True)
    U = units(); print("units", len(U), flush=True); t0 = time.time(); res = {}
    with Pool(A.procs, initializer=init) as pool:
        for i, (name, st) in enumerate(pool.imap_unordered(work, sorted(U, key=lambda u: -os.path.getsize(u[1]) if not u[2] else -(A.block_mb << 20)))):
            res[name] = st
            if i % 25 == 0: print(f"{i + 1}/{len(U)} units {time.time() - t0:.0f}s", flush=True)
    stats = {}; pick = []
    rng = random.Random(0)
    for src in ("open_swe", "termgrade", "nemotron", "openresearcher", "openthoughts"):
        cand = [(name, int(o), int(n)) for name, st in sorted(res.items()) if name.startswith(src + "__") for o, n in zip(st["off"], st["n_ok"])]
        nall = np.concatenate([st["n_all"] for name, st in res.items() if name.startswith(src + "__")])
        rng.shuffle(cand); tot = 0; take = []
        for c in cand:
            if tot + c[2] > A.budget: break
            take.append(c); tot += c[2]
        pick += take
        stats[src] = dict(rows=int(len(nall)), unreadable=int(sum(int(st["bad"]) for name, st in res.items() if name.startswith(src + "__"))),
                          tokens_all=int(nall.sum()), rows_eligible=len(cand), tokens_eligible=int(sum(c[2] for c in cand)),
                          rows_too_short=int((nall <= A.lo).sum()), rows_too_long=int((nall >= A.hi).sum()),
                          rows_taken=len(take), tokens_taken=tot, mean_tokens_taken=round(tot / max(1, len(take))))
        print(src, json.dumps(stats[src]), flush=True)
    rng.shuffle(pick)
    fh = {}
    out = os.path.join(A.out, "agentic_mix.jsonl")
    with open(out + ".tmp", "w") as fo:
        for name, o, n in pick:
            f = fh.get(name) or fh.setdefault(name, open(os.path.join(A.out, "work", name + ".jsonl")))
            f.seek(o); fo.write(f.readline())
    os.replace(out + ".tmp", out)
    stats["total"] = dict(rows=len(pick), tokens=sum(n for _, _, n in pick), lo=A.lo, hi=A.hi, budget_per_source=A.budget, seed=0)
    json.dump(stats, open(os.path.join(A.out, "stats.json"), "w"), indent=1)
    print("done", json.dumps(stats["total"]), flush=True)
