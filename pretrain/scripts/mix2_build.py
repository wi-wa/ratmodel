"""mix_v2: the corpus of rows of 4,096 tokens with its own tokenizer (plans/mix_v2.md; the user's mix of 28 Nov 2026),
built on Olivia's CPU nodes in the x86 environment <pretrain>/tools/venv_x86 (scripts/mix2_job.sh runs a step).

Text first, then the tokenizer, then the tokens:
  mix2_build.py web        Ultra-FineWeb English (openbmb/Ultra-FineWeb, data/ultrafineweb_en), file by file (download,
                           keep, delete): documents without CJK text (at most 1% of the characters) that are long enough
                           by the old tokenizer (at least 3,300 tokens, a margin under 3,584), kept up to ~5,200 old
                           tokens of text. Until 22.4B tokens' worth (20B plus 12%) in documents not seen before
                           (Ultra-FineWeb repeats many long documents across its files); one more file is the held-out one.
  mix2_build.py traces     gpt-oss traces of the eight Hub sets the looped project used, with its filters (one user turn,
                           a finished answer with reasoning, no tools, no harmony markup, English, no GSM8K test
                           question); those of at most ~4,500 old tokens, as text.
  mix2_build.py lwscott    LessWrong and Scott Alexander: the text of mix_v1_tok32k's documents (its byte-level tokens
                           decode to the exact text), without the three copies, and of its held-out sets.
  mix2_build.py tokenizer  a new 32,768-id tokenizer of the same kind (as mix_v1's was built: split pattern, bytes
                           and isolated characters kept, merges learned anew; mwdf's 8 control tokens and end-of-text
                           at the same ids), on 1,000 MB of the new mix in its proportions.
  mix2_build.py tokenize   everything with the new tokenizer. web: at least 3,584 tokens; over 4,097 cut to their first
                           4,097 (one full row, no end-of-text), the others whole with end-of-text. traces: mwdf's chat
                           template, at most 4,097 tokens, one per question, general / chat / code first, then science
                           and math (math at most 40%), 5B tokens plus a held-out set.
  mix2_build.py merge      the corpus folder: training documents (web: one copy of each; LessWrong and Scott three
                           times), held-out sets at about
                           1 : 2 : 1 (LessWrong + Scott : web : traces, in tokens), stats.json, the check that no held-out
                           document is among the training documents, SHA256SUMS.

Every step can be run again: what is finished is kept.
"""
import argparse, base64, collections, glob, hashlib, json, os, random, re, shutil, time
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from local_values import expand   # $WORK, $PROJECT: scripts/local.env

T = 4096
ROW = T + 1                     # a row's tokens: 4,096 inputs and the target of the last one
MIN_WEB = 3584                  # "almost 4,096": a web document must have at least 7/8 of a row
WEB_TARGET = 20_000_000_000
TRACE_TARGET = 5_000_000_000
MATH_CAP = 0.4                  # of the traces' tokens
SEED = 0
# the text stage measures with the old tokenizer; the new one may count a few % differently, hence the margins
OLD_MIN, OLD_CAP, OLD_TRACE_MAX, WEB_TEXT_TARGET = 3300, 5200, 4500, 22.4e9

WORK = expand(os.environ.get("MIX2_WORK", "$WORK/mix_v2"))     # (the VPS helped with the web
DATA = expand("$PROJECT/pretrain/data")                                #  step: its own folders)
V1 = os.environ.get("MIX2_V1", os.path.join(DATA, "mix_v1_tok32k"))
OUT = os.path.join(DATA, "mix_v2_tok32k")
NEW_TOK = os.path.join(WORK, "tokenizer.json")
SOURCES = ("web", "lesswrong", "scott", "traces")       # train_sources.npy: the index of each document's source
CONTROL = ("<bos>", "<think>", "</think>", "<user>", "<assistant>", "<end_of_turn>", "<tool>", "</tool>")

UFW, UFW_DIR = "openbmb/Ultra-FineWeb", "data/ultrafineweb_en"
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f]")
MIN_CHARS = 10_000              # shorter documents cannot have 3,300 tokens (that would take < 3 characters a token)
HEAD_CHARS = 32_000             # a document is tokenized this far (enough for OLD_CAP tokens at up to 6 characters a token)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def path(*p):
    return os.path.join(WORK, *p)


# ------------------------------------------------------------------------------------------------ tokenizers
def load_tokenizer(file):
    """A tiktoken-style tokenizer file (tiktoken): byte-pair ranks, control tokens apart."""
    import tiktoken
    spec = json.load(open(file))
    ranks = {base64.b64decode(t): r for r, t in enumerate(spec["tokens"])}
    special = dict(spec["special"])
    special["<|endoftext|>"] = spec["eos"]
    enc = tiktoken.Encoding(name=os.path.basename(os.path.dirname(file)) or "t", pat_str=spec["pattern"], mergeable_ranks=ranks,
                            special_tokens=special, explicit_n_vocab=len(spec["tokens"]) + len(special))
    return spec, enc


def token_bytes(spec):
    nb = np.zeros(65536, dtype=np.int64)                 # control tokens and end-of-text: no bytes
    nb[:len(spec["tokens"])] = [len(base64.b64decode(t)) for t in spec["tokens"]]
    return nb


def worker_init(file):
    global SPEC, ENC, NB
    import pyarrow as pa
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    SPEC, ENC = load_tokenizer(file)
    NB = token_bytes(SPEC)


def retry(f, *a, tries=8, **kw):
    for i in range(tries):
        try:
            return f(*a, **kw)
        except Exception as ex:                          # noqa: BLE001  (rate limits, dropped connections)
            if i == tries - 1:
                raise
            say(f"retry {i + 1} after {type(ex).__name__}: {str(ex)[:200]}")
            time.sleep(min(300, 15 * 2 ** i))


def write_parquet(file, cols):
    import pyarrow as pa, pyarrow.parquet as pq
    pq.write_table(pa.table(cols), file + ".tmp", compression="zstd")
    os.replace(file + ".tmp", file)


def done_json(file, st):
    json.dump(st, open(file + ".tmp", "w"))
    os.replace(file + ".tmp", file)


# ------------------------------------------------------------------------------------------------ web: text
def web_files():
    """The files of ultrafineweb_en in a fixed shuffled order; the last one is the held-out file."""
    from huggingface_hub import HfApi
    cache = path("web_files.json")
    if not os.path.exists(cache):
        names = sorted(f for f in retry(HfApi().list_repo_files, UFW, repo_type="dataset")
                       if f.startswith(UFW_DIR + "/") and f.endswith(".parquet"))
        random.Random(SEED).shuffle(names)
        json.dump(names, open(cache, "w"))
    return json.load(open(cache))


def web_file(job):
    """One Ultra-FineWeb file: the long documents' text to web_text/<k>.parquet, counts to <k>.json."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    k, name = job
    out = path("web_text", f"{k:05d}")
    if os.path.exists(out + ".json"):
        if not os.path.exists(out + ".hash.npy"):            # (files of before the duplicate count)
            tb = pq.read_table(out + ".parquet")
            web_hashes(out, tb.column("text").to_pylist(), np.asarray(tb.column("old_tokens")))
        return json.load(open(out + ".json"))
    t0 = time.time()
    dl = path("dl", f"{k:05d}")
    local = retry(hf_hub_download, UFW, name, repo_type="dataset", local_dir=dl)
    st = collections.Counter()
    texts, old = [], []
    import pyarrow.compute as pc
    for batch in pq.ParquetFile(local).iter_batches(batch_size=4096, columns=["content"]):
        cand = []
        col = batch.column(0)
        long_ = pc.filter(col, pc.greater_equal(pc.fill_null(pc.utf8_length(col), 0), MIN_CHARS))    # before any Python string
        st["documents"] += len(col); st["short"] += len(col) - len(long_)
        for t in long_.to_pylist():
            head = t[:20000]
            if len(CJK.findall(head)) > 0.01 * len(head):
                st["cjk"] += 1
                continue
            cand.append(t[:HEAD_CHARS])
        for t, ids in zip(cand, ENC.encode_ordinary_batch(cand, num_threads=1)):
            n = len(ids) + 2                                 # with <bos> and end-of-text
            if n < OLD_MIN:
                st["short"] += 1
                continue
            if len(ids) > OLD_CAP:                           # the text of the first OLD_CAP tokens (they decode to it exactly)
                t = t.encode("utf-8")[:int(NB[np.asarray(ids[:OLD_CAP])].sum())].decode("utf-8", "ignore")
            texts.append(t); old.append(min(n, OLD_CAP))
            st["kept"] += 1
            st["est_tokens"] += min(n - 1, ROW) if n >= MIN_WEB else 0     # what it would give by the old count
    write_parquet(out + ".parquet", {"text": texts, "old_tokens": np.asarray(old, np.int32)})
    web_hashes(out, texts, np.asarray(old, np.int64))
    st = dict(st, file=name, seconds=round(time.time() - t0))
    done_json(out + ".json", st)
    shutil.rmtree(dl, ignore_errors=True)
    return st


def web_hashes(out, texts, old):
    """Per kept document: a hash of its text (Ultra-FineWeb repeats many long documents across its files: 39% of those
    in the first 355 files) and what it would add by the old count, to <k>.hash.npy / .est.npy."""
    h = np.asarray([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in texts], np.uint64)
    est = np.where(old >= MIN_WEB, np.minimum(old - 1, ROW), 0).astype(np.int64)
    np.save(out + ".est.npy", est)
    np.save(out + ".hash.npy", h)


def web(args):
    """Files in their shuffled order until the documents not seen before add up to WEB_TEXT_TARGET (old count)."""
    os.makedirs(path("web_text"), exist_ok=True)
    names = web_files()
    held_k = len(names) - 1
    say(f"{len(names)} files; held-out file {held_k}: {names[held_k]}")
    with mp.Pool(args.workers, initializer=worker_init, initargs=(os.path.join(V1, "tokenizer.json"),)) as pool:
        if not args.no_held:
            say("held-out file:", pool.apply(web_file, ((held_k, names[held_k]),)))
        done, running, seen = {}, {}, set()
        have = 0

        def count(k):                                        # the tokens of the documents of file k not seen before
            nonlocal have
            h = np.load(path("web_text", f"{k:05d}.hash.npy")); est = np.load(path("web_text", f"{k:05d}.est.npy"))
            new = 0
            for x, e in zip(h.tolist(), est.tolist()):
                if x not in seen:
                    seen.add(x); new += e
            have += new
            return new
        todo = list(range(held_k))
        old_done = [k for k in todo if os.path.exists(path("web_text", f"{k:05d}.hash.npy")) and os.path.exists(path("web_text", f"{k:05d}.json"))]
        todo = list(range(args.start, min(args.stop, held_k)))          # several jobs: each its own range of files
        for k, st in zip(old_done, pool.map(web_file, [(k, names[k]) for k in old_done])):     # (adds missing hashes)
            done[k] = st; done[k]["new"] = count(k)
        say(f"{len(done)} files done before: {have / 1e9:.2f}B tokens in documents not repeated")
        target = have + args.more if args.more else args.target
        todo = [k for k in todo if k not in done]
        t0 = time.time()
        last_scan = time.time()
        while True:
            if time.time() - last_scan > 30:                 # files the other jobs finished (on Olivia or sent from the VPS)
                last_scan = time.time()
                for f in glob.glob(path("web_text", "*.json")):
                    k = int(os.path.basename(f)[:5])
                    if k != held_k and k not in done and k not in running and os.path.exists(path("web_text", f"{k:05d}.hash.npy")):
                        done[k] = json.load(open(f)); done[k]["new"] = count(k)
                        if k in todo:
                            todo.remove(k)
            per = sum(s["new"] for s in done.values()) / max(1, len(done))
            while todo and len(running) < args.workers and (not done or have + per * len(running) < target):
                k = todo.pop(0)
                running[k] = pool.apply_async(web_file, ((k, names[k]),))
            if not running:
                break
            time.sleep(5)
            for k in [k for k, r in running.items() if r.ready()]:
                s = done[k] = running.pop(k).get()
                s["new"] = count(k)
                say(f"file {k}: {s['kept']} of {s['documents']} documents ({s['cjk']} CJK), {s['est_tokens'] / 1e6:.1f}M tokens, "
                    f"{s['new'] / 1e6:.1f}M not seen before, in {s['seconds']} s | {len(done)} files, {have / 1e9:.2f}B tokens, "
                    f"{(time.time() - t0) / 60:.0f} min")
    say(f"web text done: {len(done)} files, {have / 1e9:.3f}B tokens of documents not repeated, by the old tokenizer")


# ------------------------------------------------------------------------------------------------ traces: text
# The eight sets, their files, readers and filters: the looped project's scripts/data_gen/extra_traces.py (archived
# in ~/agents/.archive/projects/looped/codex/cleanup-review/after/), read there, adapted here.
TRACE_REPOS = {   # name: (repo, files, kind of content: G general / chat / code, S science, M math, or "sub": per row)
    "perfect_blend_gptoss20b": ("zhuyksir/perfect-blend-gptoss-20B-1M", ["*.json"], "sub"),
    "combined_outputs_gptoss20b": ("jacobmorrison/gpt-oss-20b-combined-outputs", ["*.parquet", "**/*.parquet"], "sub"),
    "infinity_instruct_gptoss20b": ("nebius/gpt-oss-20b-Infinity-Instruct-0625", ["*.parquet", "**/*.parquet"], "G"),
    "nemotron_v2_gptoss20b": ("Dogacel/nemotron-post-training-v2-gpt-oss-20b-regen", ["*.jsonl"], "sub"),
    "infinity_instruct_gptoss120b": ("nebius/gpt-oss-120b-Infinity-Instruct-0625", ["data/*.parquet"], "G"),
    "nemotron_science_v1_gptoss120b": ("nvidia/Nemotron-Science-v1", ["data/*.jsonl"], "S"),
    "cascade2_science_gptoss120b": ("nvidia/Nemotron-Cascade-2-SFT-Data", ["science/*.jsonl"], "S"),
    "nemotron_math_v2_gptoss120b": ("nvidia/Nemotron-Math-v2", ["data/*.parquet"], "M"),
}
PARQUET_COLUMNS = {"nemotron_math_v2_gptoss120b": ["messages", "tools", "data_source"],
                   "combined_outputs_gptoss20b": ["dataset", "messages"]}
TASK_ROWS, TASK_BYTES, BATCH = 20_000, 128_000_000, 2_000
BOILERPLATE = {"", "You are a helpful and harmless assistant. You are not allowed to use any tools."}
THINK = re.compile(r"\s*<think>(.*)</think>(.*)", re.S)


def one_turn(messages, role="role", content="content"):
    msgs = [m for m in messages if not (m[role] == "system" and " ".join((m.get(content) or "").split()) in BOILERPLATE)]
    if len(msgs) == 2 and msgs[0][role] in ("user", "human") and msgs[1][role] == "assistant":
        return msgs[0], msgs[1]
    return None


def read_math_v2(rows, drop):
    for r in rows:
        turn = one_turn(r["messages"])
        if r.get("tools") or turn is None or turn[1].get("tool_calls"):
            drop["tools or turns"] += 1; continue
        yield f"math/{r.get('data_source')}", turn[0]["content"], turn[1].get("reasoning_content"), turn[1]["content"]


def read_science_v1(rows, drop):
    for r in rows:
        turn = one_turn(r["messages"])
        if r.get("tools") or turn is None:
            drop["tools or turns"] += 1; continue
        yield "science", turn[0]["content"], turn[1].get("reasoning_content"), turn[1]["content"]


def read_cascade2(rows, drop):
    for r in rows:
        if r.get("generator") != "GPT-OSS-120B":
            drop["not gpt-oss"] += 1; continue
        turn = one_turn(r["messages"])
        text = turn[1]["content"] if turn else ""
        m = THINK.fullmatch(text) if text.count("<think>") == 1 and text.count("</think>") == 1 else None
        if m is None:
            drop["tools or turns"] += 1; continue
        yield str(r.get("source")), turn[0]["content"], m.group(1), m.group(2)


def read_nebius(rows, drop):
    for r in rows:
        conv, msg = r["conversation"], r["generated_message"]
        if r.get("finish_reason") != "stop" or len(conv) != 1 or conv[0]["role"] != "user" or msg.get("tool_calls"):
            drop["unfinished or turns"] += 1; continue
        yield "infinity_instruct", conv[0]["content"], msg.get("reasoning_content"), msg.get("content")


def read_perfect_blend(rows, drop):
    for r in rows:
        parts = {m["from"]: m["value"] for m in r["conversations"]}
        if len(r["conversations"]) != len(parts) or "human" not in parts or "assistant_final" not in parts:
            drop["tools or turns"] += 1; continue
        yield f"effort_{parts.get('assistant_reasoning_effort')}", parts["human"], parts.get("assistant_analysis"), parts["assistant_final"]


def read_combined(rows, drop):
    for r in rows:
        turn = one_turn(r["messages"])
        if turn is None:
            drop["tools or turns"] += 1; continue
        yield str(r.get("dataset")), turn[0]["content"], turn[1].get("reasoning_content"), turn[1]["content"]


def read_dogacel(rows, drop):
    for r in rows:
        turn = one_turn(r["conversations"])
        if r.get("status") != "success" or turn is None:
            drop["unfinished or turns"] += 1; continue
        yield f"{r.get('category')}_reasoning_{r.get('reasoning')}", turn[0]["content"], turn[1].get("reasoning_content"), turn[1]["content"]


READERS = dict(perfect_blend_gptoss20b=read_perfect_blend, combined_outputs_gptoss20b=read_combined,
               infinity_instruct_gptoss20b=read_nebius, nemotron_v2_gptoss20b=read_dogacel,
               infinity_instruct_gptoss120b=read_nebius, nemotron_science_v1_gptoss120b=read_science_v1,
               cascade2_science_gptoss120b=read_cascade2, nemotron_math_v2_gptoss120b=read_math_v2)

WS = re.compile(r"\s+")
LEAK = re.compile(r"<\|(channel|message|start|end|return|call|constrain)\|>")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WORD = re.compile(r"[a-z]+")
LATEX = re.compile(r"\\[a-zA-Z]+")
EN = set("the a an of to and in is that for it on with as are be this by you your what how can i do".split())
FOREIGN = set("los las del que por para una und der die das nicht ist les des est une pas che della não uma yang dan ini itu "
              "dengan untuk adalah ang mga kwa".split())
GRAM = re.compile(r"[a-z0-9]+")
ASCII_LETTER = re.compile(r"[a-zA-Z]")
OTHER_LETTER = re.compile(r"[^\W\d_a-zA-Z]")


def english(text):
    """At most 3% of the letters outside a-z, and short texts (math, code) pass, otherwise more English than foreign
    function words (looped's check)."""
    text = text[:3000]
    latin, other = len(ASCII_LETTER.findall(text)), len(OTHER_LETTER.findall(text))
    if other > 0.03 * (latin + other):
        return False
    words = [w for w in WORD.findall(LATEX.sub(" ", text).lower()) if len(w) > 1 or w in ("a", "i")]
    return len(words) < 8 or sum(w in EN for w in words) >= 1 + sum(w in FOREIGN for w in words)


def grams(text, n=13):
    w = GRAM.findall(text.lower())
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


def qhash(query):
    """8 bytes of SHA-1 of the lowercased, whitespace-collapsed question, as an integer (looped's query key)."""
    return int.from_bytes(hashlib.sha1(WS.sub(" ", query).strip().lower().encode()).digest()[:8], "little")


def kind_of(name, sub):
    k = TRACE_REPOS[name][2]
    if k != "sub":
        return k
    s = sub.lower()
    return "M" if "math" in s else "S" if ("science" in s or "stem" in s) else "G"


def trace_runs(q, r, a):
    """The text runs of mwdf's chat template for one question and one answer with reasoning (as mix_v1's
    chat_segments): <bos><user>q<end_of_turn>\\n think <assistant><think>r</think>\\n a<end_of_turn>, then end-of-text."""
    return [q, "\n think ", r, "\n " + a]


def trace_ids(spec, e):
    """The ids of one trace from the encodings of its four text runs."""
    sp = spec["special"]
    return ([spec["bos"], sp["<user>"]] + e[0] + [sp["<end_of_turn>"]] + e[1] + [sp["<assistant>"], sp["<think>"]] + e[2]
            + [sp["</think>"]] + e[3] + [sp["<end_of_turn>"], spec["eos"]])


def trace_init(file, gsm_path):
    global GSM
    import pyarrow.parquet as pq
    worker_init(file)
    GSM = set().union(*(grams(r["question"]) for r in pq.read_table(gsm_path).to_pylist()))


def trace_dir(name):
    return path("traces_dl", name)


def trace_tasks():
    import pyarrow.parquet as pq
    out = []
    for name, (repo, pats, _) in TRACE_REPOS.items():
        base = trace_dir(name)
        files = sorted({p for pat in pats for p in glob.glob(os.path.join(base, pat), recursive=True)})
        assert files, f"no files for {name} in {base}"
        for f in files:
            if f.endswith(".parquet"):
                md = pq.ParquetFile(f).metadata
                start, rows = 0, 0
                for g in range(md.num_row_groups):
                    rows += md.row_group(g).num_rows
                    if rows >= TASK_ROWS or g == md.num_row_groups - 1:
                        out.append((name, f, "parquet", start, g + 1)); start, rows = g + 1, 0
            elif f.endswith(".json"):                        # perfect-blend: a JSON array or JSON lines per file
                out.append((name, f, "json", 0, os.path.getsize(f)))
            else:
                size = os.path.getsize(f)
                out += [(name, f, "jsonl", s, min(s + TASK_BYTES, size)) for s in range(0, size, TASK_BYTES)]
    return out


def task_rows(name, f, kind, start, end):
    if kind == "parquet":
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(f).iter_batches(batch_size=BATCH, row_groups=range(start, end), columns=PARQUET_COLUMNS.get(name)):
            yield b.to_pylist()
        return
    if kind == "json":
        with open(f, "rb") as fh:
            if fh.read(1) == b"[":
                fh.seek(0)
                rows = json.load(fh)
                for i in range(0, len(rows), BATCH):
                    yield rows[i:i + BATCH]
                return
        start, end = 0, os.path.getsize(f)
    with open(f, "rb") as fh:
        if start:
            fh.seek(start - 1); fh.readline()
        rows = []
        while fh.tell() < end:
            line = fh.readline()
            if not line:
                break
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) == BATCH:
                yield rows; rows = []
        if rows:
            yield rows


def trace_extract(job):
    """One task: the traces that pass the filters and are not much longer than a row, as text, to traces_text/<task>."""
    tid, (name, f, kind, start, end) = job
    out = path("traces_text", f"{tid:05d}")
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    drop = collections.Counter()
    cols = collections.defaultdict(list)
    for rows in task_rows(name, f, kind, start, end):
        drop["read"] += len(rows)
        kept = []
        for s, q, r, a in READERS[name](rows, drop):
            q, r, a = ((x or "").replace("\x08", "\\b").replace("\x0c", "\\f").strip() for x in (q, r, a))
            if not (q and r and a):
                drop["empty field"] += 1
            elif CONTROL_CHARS.search(q) or CONTROL_CHARS.search(r) or CONTROL_CHARS.search(a):
                drop["control characters"] += 1
            elif LEAK.search(q) or LEAK.search(r) or LEAK.search(a):
                drop["harmony markup"] += 1
            elif not (english(q) and english(a)):
                drop["not English"] += 1
            elif grams(q[:4000]) & GSM:
                drop["GSM8K overlap"] += 1
            elif len(q) + len(r) + len(a) > 8 * ROW:
                drop["longer than a row"] += 1
            else:
                kept.append((s, q, r, a))
        if not kept:
            continue
        enc = ENC.encode_ordinary_batch([x for s, q, r, a in kept for x in trace_runs(q, r, a)], num_threads=1)
        for i, (s, q, r, a) in enumerate(kept):
            n = sum(len(e) for e in enc[4 * i:4 * i + 4]) + 8
            if n > OLD_TRACE_MAX:
                drop["longer than a row"] += 1
                continue
            for c, v in (("sub", s), ("query", q), ("reasoning", r), ("answer", a), ("qhash", qhash(q)),
                         ("kind", "GSM".index(kind_of(name, s))), ("old_tokens", n)):
                cols[c].append(v)
            drop["kept"] += 1
    write_parquet(out + ".parquet", {"sub": cols["sub"], "query": cols["query"], "reasoning": cols["reasoning"],
                                     "answer": cols["answer"], "qhash": np.asarray(cols["qhash"], np.uint64),
                                     "kind": np.asarray(cols["kind"], np.uint8), "old_tokens": np.asarray(cols["old_tokens"], np.int32)})
    st = dict(task=tid, name=name, file=os.path.relpath(f, WORK), drop=dict(drop))
    done_json(out + ".json", st)
    return st


def traces(args):
    from huggingface_hub import snapshot_download, hf_hub_download
    os.makedirs(path("traces_text"), exist_ok=True)

    def fetch(name):
        repo, pats, _ = TRACE_REPOS[name]
        marker = os.path.join(trace_dir(name), ".done")
        if not os.path.exists(marker):
            retry(snapshot_download, repo, repo_type="dataset", local_dir=trace_dir(name), allow_patterns=pats, max_workers=8)
            open(marker, "w").close()
        return name
    with ThreadPoolExecutor(len(TRACE_REPOS)) as pool:
        for name in pool.map(fetch, TRACE_REPOS):
            say("downloaded", name)
    gsm = retry(hf_hub_download, "openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset", local_dir=path("traces_dl", "gsm8k"))
    jobs = list(enumerate(trace_tasks()))
    json.dump([j[1] for j in jobs], open(path("trace_tasks.json"), "w"))
    say(f"{len(jobs)} tasks")
    with mp.Pool(args.workers, initializer=trace_init, initargs=(os.path.join(V1, "tokenizer.json"), gsm)) as pool:
        for n, st in enumerate(pool.imap_unordered(trace_extract, jobs), 1):
            if n % 50 == 0 or n == len(jobs):
                say(f"{n}/{len(jobs)} tasks")
    say("traces text done")


# ------------------------------------------------------------------------------------------------ LessWrong, Scott: text
def lwscott(args):
    """mix_v1's training documents of LessWrong and Scott: those that end with end-of-text and are not conversations
    (<bos><user>...). mix_gather.py wrote LessWrong then Scott, each as three copies one after the other: checked here.
    Their text is the decoded tokens between <bos> and end-of-text, checked to encode back to the same tokens."""
    spec, enc = load_tokenizer(os.path.join(V1, "tokenizer.json"))
    eos, bos, user = spec["eos"], spec["bos"], spec["special"]["<user>"]
    arr = np.memmap(os.path.join(V1, "train_tokens.bin"), dtype="<u2", mode="r")
    off = np.load(os.path.join(V1, "train_offsets.npy"))
    v1 = json.load(open(os.path.join(V1, "stats.json")))["train"]["by_source"]
    ends = arr[off[1:] - 1]
    cand = np.nonzero(ends == eos)[0]
    cand = cand[arr[off[cand] + 1] != user]
    n_lw, n_sc = v1["lesswrong"]["documents"], v1["scott"]["documents"]
    say(f"{len(cand)} documents end with end-of-text and are not conversations; mix_v1 says {n_lw} LessWrong + {n_sc} Scott")
    assert len(cand) == n_lw + n_sc, "the LessWrong and Scott documents are not where they should be"
    h = np.array([hashlib.blake2b(arr[off[i]:off[i + 1]].tobytes(), digest_size=8).digest() for i in cand])
    os.makedirs(path("lwscott_text"), exist_ok=True)
    out = {}

    def text_of(ids):
        ids = list(map(int, ids))
        assert ids[0] == bos and ids[-1] == eos and all(i < spec["eos"] - len(CONTROL) for i in ids[1:-1]), "control token inside"
        t = enc.decode_bytes(ids[1:-1]).decode("utf-8")
        assert enc.encode_ordinary(t) == ids[1:-1], "does not encode back"
        return t
    for name, a, n in (("lesswrong", 0, n_lw), ("scott", n_lw, n_sc)):
        u = n // 3
        block = h[a:a + n]
        assert n % 3 == 0 and (block[:u] == block[u:2 * u]).all() and (block[:u] == block[2 * u:]).all(), f"{name}: not three copies"
        texts = [text_of(arr[off[i]:off[i + 1]]) for i in cand[a:a + u]]
        vt, vo = np.fromfile(os.path.join(V1, f"val_{name}_tokens.bin"), dtype="<u2"), np.load(os.path.join(V1, f"val_{name}_offsets.npy"))
        held = [text_of(vt[vo[j]:vo[j + 1]]) for j in range(len(vo) - 1)]
        write_parquet(path("lwscott_text", f"{name}.parquet"), {"text": texts})
        write_parquet(path("lwscott_text", f"{name}_held.parquet"), {"text": held})
        out[name] = dict(documents=u, held_out=len(held), bytes=sum(len(t.encode()) for t in texts))
        say(f"{name}: {u} documents, {len(held)} held out; e.g. {texts[0][:150]!r}")
    json.dump(out, open(path("lwscott_text", "stats.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------------ the new tokenizer
def tokenizer(args):
    """The procedure mix_v1's tokenizer was fitted with, on a sample of the new mix: each source in proportion to its text in the
    training documents (web and traces at their targets, LessWrong and Scott with their three copies)."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, Regex, models, trainers, pre_tokenizers
    base = json.load(open(os.path.join(V1, "tokenizer.json")))
    rng = random.Random(SEED)
    held_k = len(web_files()) - 1
    web_files_ = sorted(f for f in glob.glob(path("web_text", "*.parquet")) if not f.endswith(f"{held_k:05d}.parquet"))
    trace_files = sorted(glob.glob(path("traces_text", "*.parquet")))
    ls = json.load(open(path("lwscott_text", "stats.json")))
    # bytes per token of each source, by the old tokenizer, from a sample: the shares of the training text
    def bpt(files, cols, tokcol):
        b = t = 0
        for f in rng.sample(files, min(8, len(files))):
            tb = pq.read_table(f, columns=cols + [tokcol])
            b += sum(len(x.encode()) for c in cols for x in tb.column(c).to_pylist()); t += int(np.asarray(tb.column(tokcol)).sum())
        return b / t
    share = dict(web=WEB_TARGET * bpt(web_files_, ["text"], "old_tokens"),
                 traces=TRACE_TARGET * bpt(trace_files, ["query", "reasoning", "answer"], "old_tokens"),
                 lesswrong=3 * ls["lesswrong"]["bytes"], scott=3 * ls["scott"]["bytes"])
    tot = sum(share.values())
    share = {k: v / tot for k, v in share.items()}
    say("shares of the training text:", {k: round(v, 4) for k, v in share.items()})

    def feed_source(name, budget):
        got = 0
        if name in ("lesswrong", "scott"):
            texts = pq.read_table(path("lwscott_text", f"{name}.parquet")).column("text").to_pylist()
            rng.shuffle(texts)
            for t in texts:
                if got >= budget:
                    return
                got += len(t.encode()); yield t
            return
        files = list(web_files_ if name == "web" else trace_files)
        rng.shuffle(files)
        for f in files:
            tb = pq.read_table(f)
            rows = list(range(tb.num_rows)); rng.shuffle(rows)
            cols = {c: tb.column(c).to_pylist() for c in (["text"] if name == "web" else ["query", "reasoning", "answer"])}
            for i in rows[:max(1, tb.num_rows // 20)]:       # a few rows of many files
                runs = [cols["text"][i]] if name == "web" else trace_runs(cols["query"][i], cols["reasoning"][i], cols["answer"][i])
                for t in runs:
                    got += len(t.encode()); yield t
                if got >= budget:
                    return

    counts = collections.Counter()
    def feed():
        for name, s in share.items():
            for t in feed_source(name, s * args.train_mb * 1e6):
                counts[name] += len(t.encode()); yield t

    old = [base64.b64decode(t) for t in base["tokens"]]
    n_fixed = next(k for k in range(256, len(old)) if len(old[k].decode("utf-8", "replace")) != 1)
    fixed, n_vocab = old[:n_fixed], 32768 - len(CONTROL) - 1
    if os.path.exists(NEW_TOK):                              # fitted already: only the comparison below
        return tokenizer_report(base, held_k, trace_files)
    tok = Tokenizer(models.BPE())
    split = base["pattern"].replace("(?s:.)", "(?m:.)")
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(split), behavior="isolated"),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    trainer = trainers.BpeTrainer(vocab_size=n_vocab + 3000, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=[], show_progress=False)
    tok.train_from_iterator(feed(), trainer)
    total = sum(counts.values())
    say(f"learned from {total / 1e6:.0f} MB: " + ", ".join(f"{k} {100 * v / total:.1f}%" for k, v in counts.most_common()))
    model = json.loads(tok.to_str())["model"]
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    byte_of = {chr(c): b for b, c in zip(bs, cs)}
    assert set(byte_of) == set(pre_tokenizers.ByteLevel.alphabet())
    to_bytes = lambda s: bytes(byte_of[c] for c in s)
    tokens, seen = list(fixed), set(fixed)
    for m in model["merges"]:
        a, b = (m.split(" ") if isinstance(m, str) else m)
        t = to_bytes(a) + to_bytes(b)
        if t not in seen:
            seen.add(t); tokens.append(t)
            if len(tokens) == n_vocab:
                break
    assert len(tokens) == n_vocab, f"only {len(tokens)} tokens"
    special = {name: n_vocab + k for k, name in enumerate(CONTROL)}
    assert special == base["special"] and n_vocab + len(CONTROL) == base["eos"], "the control tokens moved"
    spec = dict(pattern=base["pattern"], tokens=[base64.b64encode(t).decode() for t in tokens], special=special,
                bos=special["<bos>"], eos=n_vocab + len(CONTROL))
    json.dump(spec, open(NEW_TOK + ".tmp", "w"))
    os.replace(NEW_TOK + ".tmp", NEW_TOK)
    say(f"wrote {NEW_TOK}; first merges {tokens[n_fixed:n_fixed + 12]}, last {tokens[-6:]}")
    json.dump(dict(learned_mb=total / 1e6, learned_by_source=dict(counts), shares=share), open(path("tokenizer_fit.json"), "w"), indent=1)
    tokenizer_report(base, held_k, trace_files)


def tokenizer_report(base, held_k, trace_files):
    """Old and new tokenizer on held-out text of every source (none of it learned from)."""
    import pyarrow.parquet as pq
    _, e_old = load_tokenizer(os.path.join(V1, "tokenizer.json"))
    _, e_new = load_tokenizer(NEW_TOK)
    held = dict(web=pq.read_table(path("web_text", f"{held_k:05d}.parquet")).column("text").to_pylist()[:300])
    for name in ("lesswrong", "scott"):
        held[name] = pq.read_table(path("lwscott_text", f"{name}_held.parquet")).column("text").to_pylist()
    tb = next(t for t in (pq.read_table(f) for f in reversed(trace_files)) if t.num_rows >= 300).slice(0, 300)     # (may overlap the sample)
    held["traces"] = [x for q, r, a in zip(*(tb.column(c).to_pylist() for c in ("query", "reasoning", "answer"))) for x in trace_runs(q, r, a)]
    report = {}
    for name, texts in held.items():
        b = sum(len(t.encode()) for t in texts)
        no, nn = sum(len(e_old.encode_ordinary(t)) for t in texts), sum(len(e_new.encode_ordinary(t)) for t in texts)
        bad = sum(e_new.decode(e_new.encode_ordinary(t)) != t for t in texts)
        report[name] = dict(bytes_per_token_old=round(b / no, 3), bytes_per_token_new=round(b / nn, 3), not_decoding_back=bad)
        say(f"{name:10s} bytes per token: old {b / no:.3f}, new {b / nn:.3f} ({100 * (no / nn - 1):+.1f}% text per token); not decoding back: {bad}")
    fit = json.load(open(path("tokenizer_fit.json"))) if os.path.exists(path("tokenizer_fit.json")) else {}
    json.dump(dict(fit, held_out=report), open(path("tokenizer_stats.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------------ tokenize
def tok_web(k):
    """A web_text file with the new tokenizer: the documents of at least MIN_WEB tokens, cut to a row."""
    import pyarrow.parquet as pq
    out = path("web", f"{k:05d}")
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    bos, eos = SPEC["bos"], SPEC["eos"]
    st, chunks, lens = collections.Counter(), [], []
    texts = pq.read_table(path("web_text", f"{k:05d}.parquet"), columns=["text"]).column("text").to_pylist()
    for i in range(0, len(texts), 2000):
        for ids in ENC.encode_ordinary_batch(texts[i:i + 2000], num_threads=1):
            if len(ids) + 1 >= ROW:
                seq = [bos] + ids[:ROW - 1]; st["cut"] += 1
            elif len(ids) + 2 >= MIN_WEB:
                seq = [bos] + ids + [eos]; st["whole"] += 1
            else:
                st["short"] += 1
                continue
            chunks.append(np.asarray(seq, dtype="<u2")); lens.append(len(seq))
    arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype="<u2")
    arr.tofile(out + ".tok")
    np.save(out + ".len.npy", np.asarray(lens, dtype=np.int64))
    st = dict(st, documents=len(lens), tokens=int(arr.size), bytes=int(NB[arr].sum()))
    done_json(out + ".json", st)
    return st


def tok_traces(t):
    """A traces_text task with the new tokenizer: the traces that fit a row, ids and metadata."""
    import pyarrow.parquet as pq
    out = path("traces_tok", f"{t:05d}")
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    tb = pq.read_table(path("traces_text", f"{t:05d}.parquet"))
    q, r, a = (tb.column(c).to_pylist() for c in ("query", "reasoning", "answer"))
    enc = ENC.encode_ordinary_batch([x for i in range(len(q)) for x in trace_runs(q[i], r[i], a[i])], num_threads=1)
    keep, chunks, lens = [], [], []
    for i in range(len(q)):
        ids = trace_ids(SPEC, enc[4 * i:4 * i + 4])
        if len(ids) <= ROW:
            keep.append(i); chunks.append(np.asarray(ids, dtype="<u2")); lens.append(len(ids))
    arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype="<u2")
    arr.tofile(out + ".tok")
    keep = np.asarray(keep, np.int64)
    np.savez(out + ".npz", qhash=np.asarray(tb.column("qhash"))[keep], kind=np.asarray(tb.column("kind"))[keep],
             length=np.asarray(lens, np.int64), row=keep)
    st = dict(task=t, traces=len(q), fit=len(keep), tokens=int(arr.size))
    done_json(out + ".json", st)
    return st


def tokenize(args):
    import pyarrow.parquet as pq
    for d in ("web", "traces_tok", "lwscott"):
        os.makedirs(path(d), exist_ok=True)
    held_k = len(web_files()) - 1
    web_ks = sorted(int(os.path.basename(f)[:5]) for f in glob.glob(path("web_text", "*.json")))
    trace_ts = sorted(int(os.path.basename(f)[:5]) for f in glob.glob(path("traces_text", "*.json")))
    with mp.Pool(args.workers, initializer=worker_init, initargs=(NEW_TOK,)) as pool:
        have = 0
        for n, st in enumerate(pool.imap(tok_web, [held_k] + [k for k in web_ks if k != held_k]), 1):
            have += st["tokens"] if n > 1 else 0
            if n % 20 == 0:
                say(f"web: {n} files, {have / 1e9:.2f}B tokens")
        say(f"web: {have / 1e9:.3f}B tokens in {len(web_ks) - 1} files (needed: {WEB_TARGET / 1e9:.0f}B)")
        for n, st in enumerate(pool.imap_unordered(tok_traces, trace_ts), 1):
            if n % 200 == 0:
                say(f"traces: {n}/{len(trace_ts)} tasks")
    # LessWrong, Scott
    spec, enc = load_tokenizer(NEW_TOK)
    for name in ("lesswrong", "scott"):
        for part in ("", "_held"):
            texts = pq.read_table(path("lwscott_text", f"{name}{part}.parquet")).column("text").to_pylist()
            docs = [[spec["bos"]] + ids + [spec["eos"]] for ids in enc.encode_ordinary_batch(texts, num_threads=16)]
            np.concatenate([np.asarray(d, dtype="<u2") for d in docs]).tofile(path("lwscott", f"{name}{part}.tok"))
            np.save(path("lwscott", f"{name}{part}.len.npy"), np.asarray([len(d) for d in docs], np.int64))
            say(f"{name}{part}: {len(docs)} documents, {sum(map(len, docs)) / 1e6:.1f}M tokens")
    traces_select(args.held_tokens)


def traces_select(held_tokens):
    """One trace per question (the first in TRACE_REPOS order), then the 5B tokens and the held-out traces."""
    tasks_ = json.load(open(path("trace_tasks.json")))
    order = list(TRACE_REPOS)
    ts = sorted((int(os.path.basename(f)[:5]) for f in glob.glob(path("traces_tok", "*.json"))), key=lambda t: (order.index(tasks_[t][0]), t))
    q, ln, kd, tk, ix = [], [], [], [], []
    for t in ts:
        z = np.load(path("traces_tok", f"{t:05d}.npz"))
        n = len(z["length"])
        q.append(z["qhash"]); ln.append(z["length"]); kd.append(z["kind"]); tk.append(np.full(n, t, np.int32)); ix.append(np.arange(n, dtype=np.int64))
    q, ln, kd, tk, ix = (np.concatenate(x) for x in (q, ln, kd, tk, ix))
    _, first = np.unique(q, return_index=True)               # the first trace of every question, in that order
    keep = np.zeros(len(q), bool); keep[first] = True
    say(f"{len(q)} traces fit a row, {int(keep.sum())} after one per question; tokens by kind (general, science, math): "
        + ", ".join(f"{ln[keep & (kd == k)].sum() / 1e9:.2f}B" for k in range(3)))
    rng = np.random.default_rng(SEED)
    need = TRACE_TARGET + held_tokens
    pools = {k: rng.permutation(np.nonzero(keep & (kd == k))[0]) for k in range(3)}
    tot = {k: int(ln[p].sum()) for k, p in pools.items()}
    g = min(tot[0], need)
    rest = need - g
    s_take = min(tot[1], rest // 2)
    m_take = min(tot[2], int(MATH_CAP * need), rest - s_take)
    s_take = min(tot[1], rest - m_take)
    take = {0: g, 1: s_take, 2: m_take}
    chosen = []
    for k, p in pools.items():
        c = np.cumsum(ln[p])
        chosen.append(p[:int(np.searchsorted(c, take[k])) + 1] if take[k] else p[:0])
    chosen = rng.permutation(np.concatenate(chosen))
    c = np.cumsum(ln[chosen])
    n_held = int(np.searchsorted(c, held_tokens)) + 1
    held, train = chosen[:n_held], chosen[n_held:]
    short = TRACE_TARGET - int(ln[train].sum())
    if short > 0:                                            # one per question is not enough: a further answer to some
        more = rng.permutation(np.nonzero(~keep & ~np.isin(q, q[held]))[0])      # questions (never a held-out one)
        more = more[:int(np.searchsorted(np.cumsum(ln[more]), short)) + 1]
        say(f"one trace per question leaves {short / 1e6:.0f}M tokens to the target: {len(more)} further answers to questions")
        train = np.concatenate([train, more])
    say(f"chosen: general {g / 1e9:.2f}B, science {s_take / 1e9:.2f}B, math {m_take / 1e9:.2f}B (available {[round(v / 1e9, 2) for v in tot.values()]}B); "
        f"held out {n_held} traces ({int(ln[held].sum())} tokens), training {len(train)} traces ({ln[train].sum() / 1e9:.3f}B tokens, "
        f"math {ln[train][kd[train] == 2].sum() / ln[train].sum():.1%})")
    os.makedirs(path("traces"), exist_ok=True)
    counts = {}
    for part, sel in (("train", train), ("held", held)):
        sel = np.sort(sel)
        want = collections.defaultdict(list)
        for i in sel:
            want[int(tk[i])].append(int(ix[i]))
        lens = []
        with open(path("traces", f"{part}.tok.tmp"), "wb") as fh:
            for t in sorted(want):
                z = np.load(path("traces_tok", f"{t:05d}.npz"))
                arr = np.fromfile(path("traces_tok", f"{t:05d}.tok"), dtype="<u2")
                l = z["length"]; starts = np.cumsum(l) - l
                for j in want[t]:
                    arr[starts[j]:starts[j] + l[j]].tofile(fh); lens.append(int(l[j]))
                    key = f"{part} {tasks_[t][0]} {'general science math'.split()[int(z['kind'][j])]}"
                    counts.setdefault(key, [0, 0]); counts[key][0] += 1; counts[key][1] += int(l[j])
        os.replace(path("traces", f"{part}.tok.tmp"), path("traces", f"{part}.tok"))
        np.save(path("traces", f"{part}.len.npy"), np.asarray(lens, dtype=np.int64))
        np.save(path("traces", f"{part}.qhash.npy"), q[sel])
    drops = collections.Counter()
    for f in glob.glob(path("traces_text", "*.json")):
        s = json.load(open(f))
        drops.update({f"{s['name']}: {k}": v for k, v in s["drop"].items()})
    json.dump(dict(counts={k: dict(traces=v[0], tokens=v[1]) for k, v in sorted(counts.items())}, drops=dict(sorted(drops.items())),
                   fit_a_row=len(q), one_per_question=int(keep.sum()), available_by_kind=tot, taken_by_kind=take,
                   further_answers=int(max(0, len(train) - (len(chosen) - n_held)))),
              open(path("traces", "stats.json"), "w"), indent=1)
    say("traces chosen")


# ------------------------------------------------------------------------------------------------ merge
def docs_of(tok, lens):
    arr = np.fromfile(tok, dtype="<u2")
    lens = np.load(lens)
    assert lens.sum() == arr.size, tok
    return arr, lens


def doc_hashes(arr, lens, limit=None):
    starts = np.cumsum(lens) - lens
    return {hashlib.blake2b(arr[s:s + (min(n, limit) if limit else n)].tobytes(), digest_size=12).digest() for s, n in zip(starts, lens)}


def merge(args):
    spec, enc = load_tokenizer(NEW_TOK)
    nb = token_bytes(spec)
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---- held out: LessWrong and Scott (mix_v1's held-out documents), web rows and traces at 2 : 1 of their tokens
    ls_val = {n: docs_of(path("lwscott", f"{n}_held.tok"), path("lwscott", f"{n}_held.len.npy")) for n in ("lesswrong", "scott")}
    h_ls = sum(int(a.size) for a, _ in ls_val.values())
    held_k = len(web_files()) - 1
    tr_held, tr_held_len = docs_of(path("traces", "held.tok"), path("traces", "held.len.npy"))

    # ---- training documents. web: one copy of every document (by its tokens: Ultra-FineWeb repeats many long
    # documents across its files), files in their order until WEB_TARGET
    parts, have, files, seen, dups = [], 0, [], set(), 0     # parts: (source index, tokens, lengths)
    for k in range(held_k):
        if have >= WEB_TARGET:
            break
        if not os.path.exists(path("web", f"{k:05d}.json")):
            continue
        arr, lens = docs_of(path("web", f"{k:05d}.tok"), path("web", f"{k:05d}.len.npy"))
        starts = np.cumsum(lens) - lens
        sel = []
        for i, (a, n) in enumerate(zip(starts.tolist(), lens.tolist())):
            h = hashlib.blake2b(arr[a:a + n].tobytes(), digest_size=12).digest()
            if h in seen:
                dups += 1
                continue
            seen.add(h); sel.append(i)
            have += n
            if have >= WEB_TARGET:                           # the last file: as many documents as reach the target
                break
        sel = np.asarray(sel, np.int64)
        lens = lens[sel]
        arr = np.concatenate([arr[a:a + n] for a, n in zip(starts[sel].tolist(), lens.tolist())])
        parts.append((0, arr, lens)); files.append(k)
    assert have >= WEB_TARGET, f"only {have / 1e9:.2f}B web tokens in documents not repeated: run the web step further"
    say(f"web: {have / 1e9:.3f}B tokens from {len(files)} files; {dups} repeated documents left out")

    # ---- held-out web rows: full rows of the held-out file that are none of the training documents (and not repeated)
    harr, hl = docs_of(path("web", f"{held_k:05d}.tok"), path("web", f"{held_k:05d}.len.npy"))
    hs = np.cumsum(hl) - hl
    hh = [hashlib.blake2b(harr[a:a + n].tobytes(), digest_size=12).digest() for a, n in zip(hs.tolist(), hl.tolist())]
    cnt = collections.Counter(hh)
    free = [i for i in np.nonzero(hl == ROW)[0] if hh[i] not in seen and cnt[hh[i]] == 1]
    n_rows = round(2 * h_ls / ROW)
    say(f"held-out file: {len(hl)} documents, {len(free)} full rows that are no training document")
    pick = np.sort(rng.choice(free, n_rows, replace=False))
    val_web = np.concatenate([harr[hs[i]:hs[i] + ROW] for i in pick])
    parts.append((3,) + docs_of(path("traces", "train.tok"), path("traces", "train.len.npy")))
    for name, si in (("lesswrong", 1), ("scott", 2)):
        arr, lens = docs_of(path("lwscott", f"{name}.tok"), path("lwscott", f"{name}.len.npy"))
        parts += [(si, arr, lens)] * 3                       # the user: upsampled three times

    # ---- no held-out document among the training documents (exact token sequences; web: the first row of each)
    tr_hash = collections.defaultdict(set)
    for si, arr, lens in parts:
        if si == 0 or si == 3 or not tr_hash[si]:
            tr_hash[si] |= doc_hashes(arr, lens, ROW if si == 0 else None)
    check = dict(web=len(doc_hashes(val_web, np.full(n_rows, ROW)) & tr_hash[0]),
                 traces=len(doc_hashes(tr_held, tr_held_len) & tr_hash[3]),
                 **{n: len(doc_hashes(a, l) & tr_hash[si]) for (n, (a, l)), si in zip(ls_val.items(), (1, 2))})
    check["traces (same question)"] = int(np.isin(np.load(path("traces", "held.qhash.npy")), np.load(path("traces", "train.qhash.npy"))).sum())
    check["web (held-out file among the training files)"] = int(held_k in files)
    say("held-out documents found among the training documents:", check)
    assert not any(check.values()), "held-out documents in the training data"

    # ---- write
    counts = {s: dict(documents=0, tokens=0, bytes=0) for s in SOURCES}
    all_lens, srcs = [], []
    with open(os.path.join(OUT, "train_tokens.bin.tmp"), "wb") as fh:
        for si, arr, lens in parts:
            arr.tofile(fh)
            all_lens.append(lens); srcs.append(np.full(len(lens), si, np.uint8))
            c = counts[SOURCES[si]]
            c["documents"] += len(lens); c["tokens"] += int(arr.size); c["bytes"] += int(nb[arr].sum())
    lens = np.concatenate(all_lens)
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    os.replace(os.path.join(OUT, "train_tokens.bin.tmp"), os.path.join(OUT, "train_tokens.bin"))
    np.save(os.path.join(OUT, "train_offsets.npy"), offsets)
    np.save(os.path.join(OUT, "train_sources.npy"), np.concatenate(srcs))
    val_web.tofile(os.path.join(OUT, "val_tokens.bin"))
    for n, (a, l) in list(ls_val.items()) + [("traces", (tr_held, tr_held_len))]:
        a.tofile(os.path.join(OUT, f"val_{n}_tokens.bin"))
        np.save(os.path.join(OUT, f"val_{n}_offsets.npy"), np.concatenate([[0], np.cumsum(l)]).astype(np.int64))
    shutil.copy(NEW_TOK, os.path.join(OUT, "tokenizer.json"))

    # ---- the held-out sets' weights: their shares of the held-out set (the user: about 1 : 2 : 1), so the headline is
    # the loss over all held-out tokens (bits per byte: over all held-out bytes)
    def targets(a, l):                                       # (targets, their bytes): every token but a document's first
        mask = np.ones(a.size, bool); mask[np.cumsum(l) - l] = False
        return int(mask.sum()), int(nb[a[mask]].sum())
    held = {"web": targets(val_web, np.full(n_rows, ROW))}
    held.update({n: targets(a, l) for n, (a, l) in ls_val.items()})
    held["traces"] = targets(tr_held, tr_held_len)
    tt, tb = sum(v[0] for v in held.values()), sum(v[1] for v in held.values())
    total = int(offsets[-1])
    stats = dict(
        what="pretraining mix of 28 Nov 2026 (plans/mix_v2.md): Ultra-FineWeb English long documents (20B tokens), gpt-oss "
             "traces (5B), LessWrong and the Scott Alexander corpus three times each; its own tokenizer",
        rule="every document starts with <bos>. web: documents of at least 3,584 tokens; over 4,097 cut to their first 4,097 "
             "(one full row, no end-of-text), the others whole with end-of-text. traces: mwdf's chat template with reasoning "
             "(<bos><user>q<end_of_turn>\\n think <assistant><think>r</think>\\n a<end_of_turn>), at most 4,097 tokens, "
             "end-of-text. lesswrong, scott: whole, end-of-text",
        row_tokens=T, vocab=len(spec["tokens"]) + len(spec["special"]) + 1, special=spec["special"], bos=spec["bos"], eos=spec["eos"],
        train=dict(documents=len(lens), tokens=total, by_source=counts, web_files=files, copies=dict(web=1, traces=1, lesswrong=3, scott=3)),
        held_out={n: dict(targets=v[0], bytes=v[1]) for n, v in held.items()},
        held_out_sets=["lesswrong", "scott", "traces"], held_out_first="web",
        held_out_weights={n: dict(tokens=v[0] / tt, bytes=v[1] / tb) for n, v in held.items()},
        held_out_rule="every source has a held-out set (val_tokens.bin is the web one: rows of 4,097 tokens of Ultra-FineWeb "
                      "documents from a file no training document comes from; lesswrong and scott: mix_v1's held-out "
                      "documents). The sets are about 1 : 2 : 1 in tokens (LessWrong + Scott : web : traces), and the headline "
                      "loss is over all of them together (held_out_weights: each set's share of the held-out targets and "
                      "bytes). No held-out document is among the training documents, and no held-out trace's question.",
        overlap_check=check,
        build={k: json.load(open(path(*p))) for k, p in (("tokenizer", ("tokenizer_stats.json",)), ("traces", ("traces", "stats.json")),
                                                         ("lwscott", ("lwscott_text", "stats.json")))},
        files={"train_tokens.bin": "uint16, the training documents back to back",
               "train_offsets.npy": "int64, where each starts, plus the end",
               "train_sources.npy": "uint8, each document's source: " + ", ".join(f"{i} {s}" for i, s in enumerate(SOURCES)),
               "val_tokens.bin": f"uint16, {n_rows} held-out web rows of {ROW} tokens",
               "val_<source>_tokens.bin / _offsets.npy": "the held-out documents of lesswrong, scott and traces, whole",
               "tokenizer.json": "the tokenizer (scripts/mix2_build.py tokenizer)"})
    stats["build"]["web"] = dict({k: sum(json.load(open(path("web_text", f"{i:05d}.json"))).get(k, 0) for i in files)
                                  for k in ("documents", "short", "cjk", "kept")}, repeated_documents_left_out=dups)
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
    say(f"train: {len(lens)} documents, {total / 1e9:.3f}B tokens: " + ", ".join(f"{k} {v['tokens'] / 1e9:.3f}B" for k, v in counts.items()))
    say("held out (targets, bytes):", held)

    def sha(f):
        h = hashlib.sha256()
        with open(os.path.join(OUT, f), "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        return f, h.hexdigest()
    names_ = sorted(f for f in os.listdir(OUT) if f != "SHA256SUMS" and not f.endswith(".tmp"))
    with ThreadPoolExecutor(8) as pool:
        sums = dict(pool.map(sha, names_))
    open(os.path.join(OUT, "SHA256SUMS"), "w").write("".join(f"{sums[f]}  {f}\n" for f in names_))
    say("merge done:", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("web", "traces", "lwscott", "tokenizer", "tokenize", "select", "merge"))
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--start", type=int, default=0, help="web: the first file of this job's range")
    ap.add_argument("--stop", type=int, default=1 << 30, help="web: the end of this job's range")
    ap.add_argument("--no_held", action="store_true", help="web: not the held-out file (the VPS)")
    ap.add_argument("--more", type=float, default=0, help="web: instead of --target, this many more than when the job starts")
    ap.add_argument("--target", type=float, default=WEB_TEXT_TARGET, help="web: tokens (old count) of documents not seen before")
    ap.add_argument("--train_mb", type=float, default=1000, help="text the tokenizer learns from")
    ap.add_argument("--held_tokens", type=int, default=260_000, help="held-out trace tokens (about LessWrong + Scott held out)")
    args = ap.parse_args()
    os.environ.setdefault("HF_HOME", path("hf_home"))
    # plain HTTP: 57 MB/s per file from Olivia (28 Nov), where the xet protocol gave ~110 MB/s for 60 files at once and,
    # with three nodes, little but "CAS Client Error ... error decoding response body"
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    {"web": web, "traces": traces, "lwscott": lwscott, "tokenizer": tokenizer, "tokenize": tokenize, "merge": merge,
     "select": lambda a: traces_select(a.held_tokens)}[args.step](args)
