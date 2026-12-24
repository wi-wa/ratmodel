"""Generate paired LessWrong articles and dialogues. Run with Python 3.11+ and aiohttp."""
import argparse
import asyncio
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import sys

import aiohttp


ROOT = Path(__file__).resolve().parents[1]
# The account's folder on Birget's local disk, where the key files are. The path names a personal account,
# so it is read from the environment and not kept in the repository.
BIRGET_DATA = Path(os.environ.get("BIRGET_ROOT") or "/BIRGET_ROOT-is-not-set")
MWDF_KEY_FILE = BIRGET_DATA / "experiments/mwdf/.env"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
SPLITS = {"article": "pretrain", "dialogue": "sft"}
KEY_COLUMNS = ("post_idx", "comment_idx", "kind", "generation_idx")
MATCH_KEY = "post_idx=? AND comment_idx=? AND kind=? AND generation_idx=?"
DOCS_SCHEMA = """CREATE TABLE IF NOT EXISTS docs (
    post_idx INTEGER NOT NULL, comment_idx INTEGER NOT NULL, kind TEXT NOT NULL,
    generation_idx INTEGER NOT NULL, body TEXT NOT NULL, ready INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (post_idx, comment_idx, kind, generation_idx))"""



def read_key_file(env_file, name="OPENROUTER_API_KEY"):
    for line in env_file.read_text().splitlines():
        match = re.fullmatch(rf"\s*(?:export\s+)?{re.escape(name)}\s*=\s*(.+)", line)
        if match and (values := shlex.split(match[1], comments=True)) and values[0]:
            return values[0]
    raise ValueError(f"Missing {name} in {env_file}")


def read_key():
    if key := os.environ.get("OPENROUTER_API_KEY"):
        return key
    if MWDF_KEY_FILE.is_file():
        return read_key_file(MWDF_KEY_FILE)
    raise ValueError("Set OPENROUTER_API_KEY before generating.")


def read_records(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line in stream:
            yield json.loads(line)


@dataclass
class CommentChain:
    post_idx: int
    comment_idx: int
    post_id: str
    ids: tuple
    article: str
    texts: list


def selected_posts(labels_path, posts_path, *, subset=False):
    originals = {(r["metadata"] if "metadata" in r else r)["post_idx"]: r["id"]
                 for r in read_records(posts_path)}
    kept = set()
    with labels_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if subset and row["post_idx"] not in originals:
                continue
            if originals.pop(row["post_idx"], None) != row["post_id"]:
                raise ValueError(f"Source ID mismatch in {labels_path} at post {row['post_idx']}")
            if row["label"] == "keep":
                kept.add(row["post_id"])
            elif row["label"] not in ("exclude", "review"):
                raise ValueError(f"Unexpected label {row['label']}")
    if originals:
        raise ValueError(f"Classification is incomplete: {len(originals)} posts missing.")
    return kept


def normalized_chains(path, only_posts, pending):
    # Keep only file offsets in memory. Individual JSONL rows contain entire discussions.
    offsets = {}
    with open(path, "rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            pid = row["id"]
            if only_posts is None or pid in only_posts:
                idx = row["metadata"]["post_idx"]
                if pid in offsets or type(idx) is not int or idx < 1:
                    raise ValueError(f"Invalid canonical post identity {pid}")
                offsets[pid] = (idx, offset)
        if len({idx for idx, _ in offsets.values()}) != len(offsets):
            raise ValueError("Duplicate canonical post index")
        order = sorted(offsets, key=lambda pid: hashlib.sha256(("lwsynthgen/visit/1/"+pid).encode()).digest())
        pending_posts = {idx for idx, _ in pending}
        for partials_only in ([True, False] if pending else [False]):
            for pid in order:
                idx, offset = offsets[pid]
                if partials_only and idx not in pending_posts:
                    continue
                stream.seek(offset)
                row = json.loads(stream.readline())
                article = row["metadata"].get("original_title", row["title"]) + "\n\n" + row["body"]
                comments = {c["id"]: (c["parent_id"], c["body"]) for c in row["comments"]}
                yield from chains_for_post(idx, pid, article, comments, partials_only, pending)


def comment_chains(posts_path, nodes_path, only_posts=None, pending=None):
    if nodes_path is None:
        yield from normalized_chains(posts_path, only_posts, pending or set())
        return
    posts = {row["id"]: (row["post_idx"], row["text"]) for row in read_records(posts_path)
             if only_posts is None or row["id"] in only_posts}
    indices = [idx for idx, _ in posts.values()]
    if any(type(i) is not int or i < 1 for i in indices) or len(set(indices)) != len(indices):
        raise ValueError("Post indices must be unique positive integers")
    by_post = defaultdict(dict)
    for row in read_records(nodes_path):
        if row["kind"] == "comment" and row["post_id"] in posts:
            by_post[row["post_id"]][row["id"]] = (row["parent_id"], row["text"])

    visit_order = Path(posts_path).resolve().parent / "visit_order.jsonl.gz"
    if visit_order.is_file():
        ordered_posts = [post_id for post_id in read_records(visit_order) if post_id in posts]
        if len(ordered_posts) != len(posts) or set(ordered_posts) != posts.keys():
            raise ValueError("Visit order does not contain each selected post exactly once")
    else:
        ordered_posts = sorted(posts, key=lambda p: posts[p][0])
    pending = pending or set()
    pending_posts = {idx for idx, _ in pending}
    first = (p for p in ordered_posts if posts[p][0] in pending_posts)
    for partials_only, post_ids in ((True, first), (False, ordered_posts)):
        for post_id in post_ids:
            post_idx, article = posts[post_id]
            comments = by_post.get(post_id, {}) if partials_only else by_post.pop(post_id, {})
            yield from chains_for_post(post_idx, post_id, article, comments, partials_only, pending)


def chains_for_post(post_idx, post_id, article, comments, partials_only, pending):
    # Rank every archived comment, including any whose parent is missing.
    ordered = sorted(comments, key=lambda c: ((comments[c][1] or "").casefold(), c))
    skipped = 0
    for comment_idx, ident in enumerate(ordered, 1):
        if ((post_idx, comment_idx) in pending) != partials_only:
            continue
        chain = []
        seen = set()
        current = ident
        while current is not None and current in comments and current not in seen:
            chain.append(current)
            seen.add(current)
            current = comments[current][0]
        if current is not None:
            skipped += 1
            continue
        chain.reverse()
        yield CommentChain(post_idx, comment_idx, post_id, tuple(chain), article,
                           [comments[c][1] for c in chain])
    if skipped:
        print(f"{post_id}: skipped {skipped} comments with broken ancestry", file=sys.stderr)


def response_format(kind, turn_bounds=(16, 16)):
    if kind == "article":
        fields = {"text": {"type": "string"}}
    else:
        fields = {"turns": {"type": "array", "items": {"type": "string"},
                            "minItems": turn_bounds[0], "maxItems": turn_bounds[1]}}
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}
    return {"type": "json_schema", "json_schema": {"name": kind, "strict": True, "schema": schema}}


def extract(kind, content, turn_bounds=(16, 16)):
    data = json.loads(content)
    if kind == "article":
        text = data["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected nonempty article text")
        return {"text": text.strip()}
    turns = data["turns"]
    if not isinstance(turns, list) or not turn_bounds[0] <= len(turns) <= turn_bounds[1] or not all(
            isinstance(t, str) and t.strip() for t in turns):
        raise ValueError(f"Expected {turn_bounds[0]} to {turn_bounds[1]} nonempty dialogue turns")
    return {"messages": [{"role": "user" if i % 2 == 0 else "assistant", "content": t.strip()}
                         for i, t in enumerate(turns)]}


class OpenRouter:
    def __init__(self, session, config, prompts):
        self.session = session
        self.run = config["run"]
        knobs = config["knobs"]
        self.slots = asyncio.Semaphore(knobs["max_open_requests"])
        self.interval = 1 / knobs["max_new_requests_per_second"]
        self.clock_lock = asyncio.Lock()
        self.next_start = 0.0
        self.prompts = prompts

    async def request(self, kind, user_text, *, system_prompt=None, include_content=False, turn_bounds=(16, 16),
                      effort_level=None, model=None, provider_pin=None):
        payload = {
            "model": model or self.run["model"],
            "max_tokens": self.run["max_tokens"],
            "reasoning": {"effort": effort_level if effort_level is not None else self.run["effort_level"]},
            "response_format": response_format(kind, turn_bounds),
            "provider": {"require_parameters": True},
            "messages": [
                {"role": "system", "content": system_prompt if system_prompt is not None else self.prompts[kind]},
                {"role": "user", "content": user_text},
            ],
        }
        if provider_pin:
            payload["provider"].update(only=[provider_pin], allow_fallbacks=False)
        loop = asyncio.get_running_loop()
        for attempt in range(3):
            retry_delay = 2 ** attempt
            provider = "unknown"
            started = loop.time()
            try:
                async with self.slots:
                    async with self.clock_lock:
                        await asyncio.sleep(max(0, self.next_start - loop.time()))
                        self.next_start = loop.time() + self.interval
                    started = loop.time()
                    async with self.session.post(ENDPOINT, json=payload) as response:
                        if response.status == 429 or 500 <= response.status < 600 or response.status == 408:
                            delay = response.headers.get("Retry-After", "")
                            if delay.isdigit():
                                retry_delay = max(retry_delay, int(delay))
                            raise ConnectionError(f"OpenRouter HTTP {response.status}")
                        if response.status >= 400:
                            raise RuntimeError(f"OpenRouter HTTP {response.status}: {(await response.text())[:400]}")
                        result = await response.json(content_type=None)
                provider = result.get("provider", "unknown")
                if "error" in result:
                    raise ConnectionError(f"OpenRouter error: {result['error'].get('code')}")
                if provider_pin and provider.lower().replace(" ", "-") != provider_pin:
                    raise RuntimeError(f"Unexpected provider {provider!r} for pin {provider_pin!r}")
                choice = result["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise ValueError(f"Incomplete output ({choice.get('finish_reason')})")
                document = extract(kind, choice["message"]["content"], turn_bounds)
                print(f"{kind} attempt={attempt+1} provider={provider} seconds={loop.time()-started:.1f} ok", flush=True)
                if include_content:
                    return document, choice["message"]["content"], provider, result.get("model")
                return document
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                print(f"{kind} attempt={attempt+1} provider={provider} seconds={loop.time()-started:.1f}: {exc}", file=sys.stderr)
                if attempt == 2:
                    print(f"{kind}: rejected output after 3 attempts: {exc}", file=sys.stderr)
                    return None
            except (aiohttp.ClientError, TimeoutError, ConnectionError) as exc:
                print(f"{kind} attempt={attempt+1} provider={provider} seconds={loop.time()-started:.1f}: {exc}", file=sys.stderr)
                if attempt == 2:
                    raise RuntimeError(f"OpenRouter unavailable after 3 attempts: {exc}") from exc
            await asyncio.sleep(retry_delay)


def save_document(db, key, body, ready=0):
    body.update(zip(KEY_COLUMNS, key))
    db.execute("INSERT INTO docs(post_idx,comment_idx,kind,generation_idx,body,ready) "
               "VALUES (?,?,?,?,?,?)", (*key, json.dumps(body, ensure_ascii=False), ready))


def initialize_store(db, posts, nodes):
    columns = {col[1] for col in db.execute("PRAGMA table_info(docs)")}
    if "post" not in columns:
        db.execute(DOCS_SCHEMA)
        return
    # Older checkpoints used original LessWrong IDs. Keep partial successes, too.
    with db:
        db.execute("BEGIN")
        db.execute("ALTER TABLE docs RENAME TO legacy_docs")
        db.execute(DOCS_SCHEMA)
        originals = {(p, c) for p, c in db.execute("SELECT DISTINCT post,comment FROM legacy_docs")}
        indices = {}
        if originals:
            for chain in comment_chains(posts, nodes, {p for p, _ in originals}):
                identity = (chain.post_id, chain.ids[-1])
                if identity in originals:
                    indices[identity] = (chain.post_idx, chain.comment_idx)
        old_kinds = {split: kind for kind, split in SPLITS.items()}
        for p, c, split, body, ready in db.execute("SELECT post,comment,kind,body,ready FROM legacy_docs"):
            key = (*indices[p, c], old_kinds[split], 1)
            save_document(db, key, json.loads(body), ready)
        db.execute("DROP TABLE legacy_docs")


@contextmanager
def output_store(directory, posts, nodes):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another generator is using {directory}") from None
        with closing(sqlite3.connect(directory / "progress.sqlite3")) as db:
            initialize_store(db, posts, nodes)
            yield db


def export(db, directory):
    for kind, split in SPLITS.items():
        path = directory / f"{split}.jsonl"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            rows = db.execute("SELECT body FROM docs WHERE ready=1 AND kind=? ORDER BY post_idx, comment_idx, generation_idx", (kind,))
            for (body,) in rows:
                stream.write(body + "\n")
        tmp.replace(path)


async def generate(config, db, router, posts, nodes, dashboard=None, *, only_posts):
    targets = {k: config["run"][f"target_{split}_docs"] for k, split in SPLITS.items()}
    counts = dict.fromkeys(SPLITS, 0)
    counts.update(db.execute("SELECT kind, count(*) FROM docs WHERE ready=1 GROUP BY kind"))
    if any(counts[k] > targets[k] for k in SPLITS):
        raise ValueError("Existing output exceeds target; use a new output directory or raise the target.")

    async def process(chain, kinds, generation_idx):
        user_text = json.dumps({"article": chain.article, "comments": chain.texts}, ensure_ascii=False)

        async def save(kind):
            key = (chain.post_idx, chain.comment_idx, kind, generation_idx)
            if db.execute(f"SELECT 1 FROM docs WHERE {MATCH_KEY}", key).fetchone():
                return True
            document = await router.request(kind, user_text)
            if document is None:
                return False
            body = {"post_id": chain.post_id, "comment_id": chain.ids[-1],
                    "comment_chain_ids": chain.ids, **document}
            with db:
                save_document(db, key, body)
            return True

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(save(k)) for k in kinds]
        if not all(task.result() for task in tasks):
            return False
        with db:
            for kind in kinds:
                db.execute(f"UPDATE docs SET ready=1 WHERE {MATCH_KEY}",
                           (chain.post_idx, chain.comment_idx, kind, generation_idx))
                counts[kind] += 1
        if dashboard:
            for kind in kinds:
                row = db.execute(f"SELECT body FROM docs WHERE {MATCH_KEY}",
                                 (chain.post_idx, chain.comment_idx, kind, generation_idx)).fetchone()
                dashboard.add(json.loads(row[0]))
            dashboard.snapshot("Running")
        return True

    generation_idx = 1
    while counts != targets:
        pending = set(db.execute("SELECT DISTINCT post_idx, comment_idx FROM docs "
                                 "WHERE generation_idx=? AND ready=0", (generation_idx,)))
        chains = comment_chains(posts, nodes, only_posts=only_posts, pending=pending)
        saw_source = False
        exhausted = False
        incomplete = set()
        # Claimed counts include committed documents and outstanding reservations.
        claimed = counts.copy()
        active = {}
        async with asyncio.TaskGroup() as group:
            while counts != targets:
                while (not exhausted and len(active) < config["knobs"]["max_open_requests"]
                       and all(claimed[k] < targets[k] for k in SPLITS if counts[k] < targets[k])):
                    chain = next(chains, None)
                    if chain is None:
                        exhausted = True
                        break
                    saw_source = True
                    ready = {r[0] for r in db.execute(
                        "SELECT kind FROM docs WHERE post_idx=? AND comment_idx=? AND generation_idx=? AND ready=1",
                        (chain.post_idx, chain.comment_idx, generation_idx))}
                    kinds = [k for k in SPLITS if claimed[k] < targets[k] and k not in ready]
                    if kinds:
                        for kind in kinds:
                            claimed[kind] += 1
                        task = group.create_task(process(chain, kinds, generation_idx))
                        active[task] = kinds
                if not active:
                    break
                finished, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                for task in finished:
                    kinds = active.pop(task)
                    if not task.result():
                        incomplete.update(kinds)
                        for kind in kinds:
                            claimed[kind] -= 1
        if not saw_source:
            raise RuntimeError("No eligible comment chains found.")
        if any(counts[k] < targets[k] for k in incomplete):
            raise RuntimeError(f"Generation {generation_idx} has missing outputs after retries. "
                               "Resume to fill the missing keys.")
        generation_idx += 1
    print(f"Saved {counts['article']} pretraining documents and {counts['dialogue']} SFT dialogues.")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.json")
    parser.add_argument("--posts", type=Path, default=ROOT / "raw_data/lesswrong.jsonl")
    parser.add_argument("--nodes", type=Path, help="Explicit comment archive when reading a legacy post file")
    parser.add_argument("--labels", type=Path, help="Optional external post selection")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--dashboard-dir", type=Path, help="Dashboard data directory (default: OUTPUT_DIR/dashboard)")
    parser.add_argument("--check", nargs=4, metavar=("POST_IDX", "COMMENT_IDX", "KIND", "GENERATION_IDX"),
                        help="Look up one article or dialogue without starting generation")
    args = parser.parse_args()
    if args.check:
        post, comment, kind, generation = args.check
        if kind not in SPLITS or not all(v.isascii() and v.isdecimal() and 0 < int(v) < 2**63
                                         for v in (post, comment, generation)):
            parser.error("--check expects positive integer indices and kind article or dialogue")
        row = None
        database = args.output_dir / "progress.sqlite3"
        if database.exists():
            with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='docs'").fetchone():
                    if "generation_idx" not in {col[1] for col in db.execute("PRAGMA table_info(docs)")}:
                        parser.error("Legacy checkpoint: resume once to migrate its document keys")
                    row = db.execute(f"SELECT ready FROM docs WHERE {MATCH_KEY}",
                                     (int(post), int(comment), kind, int(generation))).fetchone()
        print(("ready" if row[0] else "generated (pair pending)") if row else "missing")
        return
    config = json.loads(args.config.read_text())
    if config["run"].get("corpus_mode") == "anthropic_articles":
        parser.exit(message="Article-only generation uses scripts/generate_articles.py.\n")
    for name in ("max_open_requests", "max_new_requests_per_second", "request_timeout"):
        if config["knobs"][name] <= 0:
            parser.error(f"{name} must be positive")
    for kind in SPLITS.values():
        target = config["run"][f"target_{kind}_docs"]
        if type(target) is not int or target < 0:
            parser.error(f"target_{kind}_docs must be a nonnegative integer")
    prompts = {k: (ROOT / "prompts" / f"{k}.txt").read_text() for k in SPLITS}
    timeout = aiohttp.ClientTimeout(total=config["knobs"]["request_timeout"], ceil_threshold=float("inf"))
    first = next(read_records(args.posts), {})
    canonical = "comments" in first and "body" in first and "metadata" in first
    if canonical and args.nodes:
        parser.error("Canonical posts include their comment trees; --nodes is for legacy inputs")
    if not canonical and not args.nodes:
        parser.error("Expected finished JSONL records with embedded comments, or --nodes for a legacy input")
    kept = selected_posts(args.labels, args.posts, subset=canonical) if args.labels else None
    headers = {"Authorization": "Bearer " + read_key()}
    with output_store(args.output_dir, args.posts, args.nodes) as db:
        from dashboard_data import Dashboard
        targets = {k: config["run"][f"target_{split}_docs"] for k, split in SPLITS.items()}
        dashboard = Dashboard(db, args.dashboard_dir or args.output_dir / "dashboard", targets)
        async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
            try:
                await generate(config, db, OpenRouter(session, config, prompts),
                               args.posts, args.nodes, dashboard, only_posts=kept)
            except BaseException:
                dashboard.snapshot("Stopped")
                raise
            else:
                dashboard.snapshot("Complete")
            finally:
                export(db, args.output_dir)


if __name__ == "__main__":
    asyncio.run(main())
