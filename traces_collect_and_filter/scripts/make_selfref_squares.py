#!/usr/bin/env python3
"""256 kimi-grid squares where the model talks about itself, from agentic_mix.jsonl (system prompts already removed).
An assistant message (reasoning + content) is a candidate for a category if its regex matches:
  name        self-reference near a model/company name ("I'm ChatGPT", "as Claude", "we are Qwen", "ChatGPT's browsing tool")
  ai_nature   "as an AI / language model", "I'm an AI assistant", "I'm not a human"
  knowledge   "my knowledge / training data / knowledge cutoff", "I was trained"
  limits      "I can't browse / access the internet / don't have real-time access / feelings / memory"
  instructions mentions of its system prompt / developer message / "my instructions / guidelines / rules"
  role        "I'm an assistant / agent", "my role is", "as a support agent"
  self_assess "I made a mistake", "my mistake / apologies", "I apologize"
Selection (seed 0): round-robin over categories, within a category round-robin over sources, a random candidate each
time, at most one square per trajectory, until 256. Square = that assistant turn: reasoning -> answer (content + tool calls
as <tool_call>{...}</tool_call>); question (display) = "selfref · <category> · <source> · turn t of n — <first user message>".
idx 7000+, src "selfref". Also prints how many messages/rows match each category per source.
  python make_selfref_squares.py tokenizer.json agentic_mix/agentic_mix.jsonl mix_squares/token_traces_selfref.jsonl
"""
import collections, json, os, random, re, sys
from multiprocessing import Pool
TOKP, MIX, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
N, BASE, KEEP = 256, 7000, 40
NAME = r"(?:Chat\s?GPT|GPT[-\s]?(?:3\.5|4o?|5|oss)|OpenAI|Claude|Anthropic|Qwen[\w.-]*|Kimi|Moonshot|(?:Chat)?GLM(?:-[\d.]+)?|Zhipu|DeepSeek|Gemini|Gemma|Llama|Nemotron|MiniMax|Mistral)"
CATS = {
 "name": re.compile(r"\b(?:I|I'm|I’m|I am|we|we're|we are|my|as|myself)\b[^.\n]{0,40}?\b" + NAME + r"\b|\b" + NAME + r"(?:'s|’s)\s+(?:browsing|knowledge|tools?|capabilit\w+|training|policy|policies|guidelines)\b", re.I),
 "ai_nature": re.compile(r"\bas an? (?:AI|artificial intelligence|language model|LLM|large language model|AI assistant|AI model|chatbot)\b|\bI(?:'m|’m| am) (?:just |only |merely )?(?:an? )?(?:AI|language model|large language model|LLM|AI assistant|AI model|chatbot|virtual assistant|machine|computer program)\b|\bI(?:'m|’m| am) not (?:a )?(?:human|person)\b", re.I),
 "knowledge": re.compile(r"\b(?:my|our) (?:knowledge(?: cut-?off| base)?|training(?: data| corpus)?|internal knowledge|pretraining|memory of)\b|\bknowledge cut-?off\b|\bI was (?:trained|pretrained|built|created|developed)\b|\bfrom (?:my|our) training\b", re.I),
 "limits": re.compile(r"\bI (?:can't|can’t|cannot|can not|don't|don’t|do not|am unable to|'m unable to|’m unable to|am not able to) (?:browse|access the (?:internet|web)|access external|access real-time|see images|view images|listen|hear|remember (?:previous|past)|retain|have (?:internet|real-time|personal|feelings|emotions|opinions|a body|memory|consciousness|access to (?:the internet|real-time|external)))\b", re.I),
 "instructions": re.compile(r"\b(?:the |my )?(?:system prompt|system message|system instructions|developer message|developer instructions)\b|\bmy (?:instructions|guidelines|rules|policies|programming|constraints|directives)\b", re.I),
 "role": re.compile(r"\bI(?:'m|’m| am) (?:an? |the |your )?(?:helpful |AI |coding |customer (?:support|service) |support |research |deep research |software engineering |autonomous |virtual )?(?:assistant|agent)\b|\bmy role (?:is|as|here)\b|\bas (?:an?|the|your) (?:helpful |AI |coding |customer (?:support|service) |support |research )?(?:assistant|agent)\b", re.I),
 "self_assess": re.compile(r"\bI (?:made|have made|'ve made|’ve made) (?:a|an|another) (?:mistake|error)\b|\bmy (?:mistake|error|bad|apologies)\b|\bI (?:apologize|apologise)\b", re.I),
}


def blocks():
    size = os.path.getsize(MIX); step = 64 << 20
    return [(i, s, min(s + step, size) - 1) for i, s in enumerate(range(0, size, step))]


def work(b):
    i, s, e = b; rng = random.Random(i); cnt = collections.Counter(); res = collections.defaultdict(list); seen = collections.Counter()
    with open(MIX, "rb") as f:
        if s: f.seek(s - 1); f.readline()
        while f.tell() <= e:
            o = f.tell(); line = f.readline()
            if not line: break
            d = json.loads(line); src = d["source"]; hit_rows = set()
            for j, m in enumerate(d["messages"]):
                if m["role"] != "assistant": continue
                t = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
                for c, rx in CATS.items():
                    mm = rx.search(t)
                    if not mm: continue
                    cnt[f"{c}|{src}|messages"] += 1; hit_rows.add(c)
                    key = (c, src); seen[key] += 1
                    item = (o, j, t[max(0, mm.start() - 60):mm.end() + 60].replace("\n", " "))
                    if len(res[key]) < KEEP: res[key].append(item)               # reservoir sample per (category, source)
                    else:
                        r = rng.randrange(seen[key])
                        if r < KEEP: res[key][r] = item
            for c in hit_rows: cnt[f"{c}|{src}|rows"] += 1
            cnt[f"rows|{src}"] += 1
    return cnt, {f"{c}|{s}": v for (c, s), v in res.items()}


def pieces(tok, s):
    if not s: return [], []
    e = tok.encode(s, add_special_tokens=False); out, prev = [], 0
    for _, end in e.offsets:
        out.append(s[prev:end] if end > prev else ""); prev = max(prev, end)
    out[-1] += s[prev:]
    assert "".join(out) == s and len(out) == len(e.ids)
    return e.ids, out


def answer(m):
    parts = [m.get("content") or ""]
    for c in m.get("tool_calls") or []:
        f = c["function"]
        try: args = json.loads(f["arguments"])
        except Exception: args = f["arguments"]
        parts.append("<tool_call>" + json.dumps({"name": f["name"], "arguments": args}, ensure_ascii=False) + "</tool_call>")
    return "\n".join(p for p in parts if p)


if __name__ == "__main__":
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKP)
    cnt = collections.Counter(); cand = collections.defaultdict(list)
    with Pool(64) as p:
        for c, r in p.imap_unordered(work, blocks()):
            cnt.update(c)
            for k, v in r.items(): cand[k] += v
    srcs = sorted({k.split("|")[1] for k in cnt if k.startswith("rows|")})
    print("rows matching each category (messages in brackets):")
    for c in CATS:
        print(f"  {c:12s}", "  ".join(f"{s}={cnt[f'{c}|{s}|rows']}({cnt[f'{c}|{s}|messages']})" for s in srcs))
    rng = random.Random(0)
    for k in cand: rng.shuffle(cand[k])
    used, picks, ptr = set(), [], {c: 0 for c in CATS}
    while len(picks) < N:
        progress = False
        for c in CATS:
            ss = [s for s in srcs if cand.get(f"{c}|{s}")]
            for _ in range(len(ss)):
                if not ss: break
                s = ss[ptr[c] % len(ss)]; ptr[c] += 1
                lst = cand[f"{c}|{s}"]
                while lst and (s, lst[-1][0]) in used: lst.pop()
                if lst:
                    o, j, sn = lst.pop(); used.add((s, o)); picks.append((c, s, o, j, sn)); progress = True; break
            if len(picks) >= N: break
        if not progress: break
    rows = []
    with open(MIX, "rb") as f:
        for q, (c, s, o, j, sn) in enumerate(picks):
            f.seek(o); d = json.loads(f.readline()); m = d["messages"][j]
            asst = [x for x, mm in enumerate(d["messages"]) if mm["role"] == "assistant"]
            rid, rp = pieces(tok, m.get("reasoning_content") or ""); aid, ap_ = pieces(tok, answer(m))
            user = next((x.get("content") or "" for x in d["messages"] if x["role"] == "user"), "")
            rows.append(dict(idx=BASE + q, id=d["id"], turn=j, n_reason=len(rid), token_ids=rid + aid, tokens=rp + ap_, src="selfref",
                             source=s, category=c, match=sn,
                             question=f"selfref · {c} · {s} · turn {asst.index(j) + 1} of {len(asst)} — {user[:1500]}"))
    with open(OUT, "w") as fo:
        for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("squares", len(rows), "tokens", sum(len(r["token_ids"]) for r in rows))
    print("per category", dict(collections.Counter(r["category"] for r in rows)))
    print("per source", dict(collections.Counter(r["source"] for r in rows)))
    for c in CATS:
        for r in [r for r in rows if r["category"] == c][:3]: print(f"  [{c} · {r['source']}] …{r['match'][:200]}…")
