#!/usr/bin/env python3
"""Read-only scan of agentic_mix.jsonl for system prompts and model/company identity mentions (nothing is changed).
Per source: system/developer messages (count, tokens; rows that would fall to <= 1,000 tokens without them), prompts that
look like a system prompt inside the first user message, name mentions per field, and self-identity claims
(assistant text) / identity instructions (system, user). Writes OUT.json with counts and example snippets.
  python scan_identity.py agentic_mix/agentic_mix.jsonl OUT.json
"""
import json, os, re, sys, collections
from multiprocessing import Pool
from local_config import get

TOKENIZER = os.path.join(get("BIRGET_ROOT"), "traces/K2-Horizon-3.7B/tokenizer.json")
MIX, OUT = sys.argv[1], sys.argv[2]
NAMES = {"openai": r"open\s?ai", "chatgpt": r"chat\s?gpt", "gpt-N": r"gpt[-\s]?(?:3\.5|4o?|4\.\d|5|oss)", "anthropic": r"anthropic",
         "claude": r"claude", "kimi": r"kimi", "moonshot": r"moonshot", "glm": r"(?:chat)?glm", "zhipu": r"zhipu|z\.ai",
         "qwen": r"qwen", "alibaba": r"alibaba|tongyi", "deepseek": r"deep\s?seek", "gemini": r"gemini", "gemma": r"gemma",
         "llama": r"llama", "nemotron": r"nemotron", "nvidia": r"nvidia", "minimax": r"minimax", "mistral": r"mistral"}
NRE = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in NAMES.items()}
MODEL = r"(?:Claude|ChatGPT|GPT[-\s]?(?:3\.5|4o?|5)|Kimi|ChatGLM|GLM(?:-\d[\w.]*)?|Qwen[\w.-]*|DeepSeek[\w.-]*|Gemini|Gemma|Llama|Nemotron|MiniMax|Mistral)"
ORG = r"(?:OpenAI|Anthropic|Moonshot(?: AI)?|Zhipu(?: AI)?|Z\.ai|Alibaba(?: Cloud)?|Google(?: DeepMind)?|DeepSeek|Meta|NVIDIA|MiniMax|Mistral(?: AI)?)"
SELF = re.compile(r"\b(?:I am|I'm|I’m|my name is|this is)\s+(?:an?\s+)?(?:AI\s+)?(?:assistant\s+|model\s+|agent\s+)?(?:called\s+|named\s+)?" + MODEL + r"\b"
                  r"|\b(?:I was|I'm|I am|I’m)\s+(?:an?\s+[\w\s-]{0,40}?)?(?:developed|created|trained|built|made)\s+by\s+" + ORG + r"\b"
                  r"|\bas\s+(?:an?\s+)?" + MODEL + r"\b(?:,|\s+(?:I|developed|made|created|trained))", re.I)
INSTR = re.compile(r"\byou are\s+(?:an?\s+)?(?:[\w\s-]{0,30}?)?" + MODEL + r"\b|\byou are\s+[^.\n]{0,80}?(?:developed|created|trained|built|made)\s+by\s+" + ORG + r"\b"
                   r"|\b" + MODEL + r"\s+(?:Agent SDK|Code)\b", re.I)
SYSLIKE = re.compile(r"\A\s*(?:You are|You're|Your role|As an AI)", re.I)


def blocks():
    size = os.path.getsize(MIX); step = 64 << 20
    return [(s, min(s + step, size) - 1) for s in range(0, size, step)]


def snip(t, m):
    a, b = max(0, m.start() - 80), min(len(t), m.end() + 80)
    return t[a:b].replace("\n", " ")


def work(b):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    st = collections.defaultdict(lambda: collections.Counter()); ex = collections.defaultdict(list)
    s, e = b
    with open(MIX, "rb") as f:
        if s: f.seek(s - 1); f.readline()
        while f.tell() <= e:
            line = f.readline()
            if not line: break
            d = json.loads(line); src = d["source"]; c = st[src]; c["rows"] += 1
            sysm = [m for m in d["messages"] if m["role"] in ("system", "developer")]
            if sysm:
                c["rows_with_system"] += 1
                nt = sum(len(tok.encode(m["role"] + "\n" + (m.get("content") or ""), add_special_tokens=False).ids) for m in sysm)
                c["system_tokens"] += nt
                if d["n_tokens"] - nt <= 1000: c["rows_below_1k_without_system"] += 1
            fu = next((m for m in d["messages"] if m["role"] == "user"), None)
            if fu and SYSLIKE.match(fu.get("content") or ""): c["rows_first_user_is_systemlike"] += 1
            fields = collections.defaultdict(list)
            for m in d["messages"]:
                r = m["role"]
                if r in ("system", "developer"): fields["system"].append(m.get("content") or "")
                elif r == "user": fields["user"].append(m.get("content") or "")
                elif r == "tool": fields["tool"].append(m.get("content") or "")
                elif r == "assistant":
                    fields["reasoning"].append(m.get("reasoning_content") or "")
                    fields["content"].append(m.get("content") or "")
                    fields["content"] += [(x["function"]["arguments"] or "") for x in m.get("tool_calls") or []]
            fields["tools"] = [json.dumps(d["tools"])] if d["tools"] else []
            fields["meta"] = [d["meta"]]
            any_self = any_instr = False
            for fk, texts in fields.items():
                t = "\n".join(texts)
                for nk, rx in NRE.items():
                    if rx.search(t): c[f"mention|{fk}|{nk}"] += 1
                if fk in ("reasoning", "content"):
                    m = SELF.search(t)
                    if m:
                        any_self = True; c[f"self|{fk}"] += 1
                        if len(ex[f"{src}|self|{fk}"]) < 12: ex[f"{src}|self|{fk}"].append(snip(t, m))
                if fk in ("system", "user"):
                    m = INSTR.search(t)
                    if m:
                        any_instr = True; c[f"instr|{fk}"] += 1
                        if len(ex[f"{src}|instr|{fk}"]) < 6: ex[f"{src}|instr|{fk}"].append(snip(t, m))
            c["rows_self_claim"] += any_self; c["rows_identity_instruction"] += any_instr
            c["rows_self_or_instr"] += (any_self or any_instr)
            c["tokens_self_claim_rows"] += d["n_tokens"] * any_self
    return {k: dict(v) for k, v in st.items()}, dict(ex)


if __name__ == "__main__":
    tot = collections.defaultdict(collections.Counter); EX = collections.defaultdict(list)
    with Pool(64) as p:
        for st, ex in p.imap_unordered(work, blocks()):
            for k, v in st.items(): tot[k].update(v)
            for k, v in ex.items(): EX[k] += v[: max(0, 12 - len(EX[k]))]
    json.dump(dict(stats={k: dict(v) for k, v in tot.items()}, examples=EX), open(OUT, "w"), indent=1, ensure_ascii=False)
    for s, c in tot.items():
        print(s, {k: v for k, v in c.items() if not k.startswith("mention")})
