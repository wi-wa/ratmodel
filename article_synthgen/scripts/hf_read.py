"""Read a pinned public Ratmodel dataset revision, or a local copy. No HF cache or credentials."""
import hashlib
import io
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import orjson

DATASET = "Ambulare/ratmodel"
BASE = "398106d60f5546eadf243a42058cdc0bf6002be0"
REVIEWED = "qwen4-2x-continue"
OPTIONAL_GROUP = "articles_unaudited"


class Dataset:
    def __init__(self, folder=None, revision=BASE, workers=4):
        self.root = Path(folder) if folder else None
        self.workers = workers
        if workers < 1:
            raise ValueError("workers must be positive")
        if self.root:
            self.revision = "local"
            self.files = {f.relative_to(self.root).as_posix(): None
                          for f in (self.root / "data").rglob("*.jsonl")}
        else:
            from huggingface_hub import HfApi
            info = HfApi(token=False).dataset_info(DATASET, revision=revision, files_metadata=True)
            self.revision = info.sha
            self.files = {f.rfilename: (f.size, f.lfs.sha256) for f in info.siblings
                          if f.lfs and f.rfilename.startswith(("data/", "models/v0/"))}

    def read(self, path):
        if self.root:
            return (self.root / path).read_bytes()
        import requests
        size, digest = self.files[path]
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{self.revision}/{path}"
        for attempt in range(5):
            try:
                with requests.get(url, timeout=(15, 180)) as response:
                    response.raise_for_status()
                    data = response.content
                if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("shard checksum")
                return data
            except (requests.RequestException, ValueError) as exc:
                if attempt == 4:
                    raise RuntimeError(f"Could not verify {path} ({type(exc).__name__})") from None
                time.sleep(2 ** attempt)

    def paths(self, group, include_reviewed=False):
        # Keep the two incompatible schemas in separate physical collections.
        paths = sorted(p for p in self.files if p.startswith(f"data/{group}/")
                       and p.endswith(".jsonl") and
                       (group != "articles" or not Path(p).name.startswith(REVIEWED + "-")))
        if group == "articles" and include_reviewed:
            paths.extend(p for p in self.paths(OPTIONAL_GROUP)
                         if Path(p).name.startswith(REVIEWED + "-"))
        if not paths:
            raise FileNotFoundError(f"No JSONL shards under data/{group}/")
        return paths

    def shards(self, group, include_reviewed=False):
        yield from self.fetch(self.paths(group, include_reviewed))

    def fetch(self, names):
        # Bound the number of prefetched shards even when the CPU is slower than the network.
        paths = iter(names)
        with ThreadPoolExecutor(self.workers) as pool:
            pending = deque()
            for path in paths:
                pending.append((path, pool.submit(self.read, path)))
                if len(pending) == self.workers:
                    name, result = pending.popleft()
                    yield name, result.result()
            while pending:
                name, result = pending.popleft()
                yield name, result.result()

    def rows(self, group, include_reviewed=False):
        for _, blob in self.shards(group, include_reviewed):
            for line in io.BytesIO(blob):
                row = orjson.loads(line)
                if group == "articles" and row.get("run") == REVIEWED and not include_reviewed:
                    continue
                yield row


class RawIndex:
    """One canonical record per raw ID. Retain alias overrides for V1."""
    def __init__(self, dataset):
        self.records = {}
        self.held = set()
        for _, blob in dataset.shards("raw_data"):
            for line in io.BytesIO(blob):
                row = orjson.loads(line)
                cid = row["id"]
                if cid in self.records:
                    raise ValueError(f"Repeated canonical ID {cid}")
                self.records[cid] = line
                if row["metadata"]["held_out"]:
                    self.held.add(cid)

    def record(self, cid):
        return orjson.loads(self.records[cid])

    def original(self, cid, source, oid):
        row = self.record(cid)
        alias, = (a for a in row["aliases"] if a["version"] == 1 and
                  (a["source"], a["id"]) == (source, oid))
        for key in ("title", "body", "comments", "metadata"):
            if key in alias:
                row[key] = alias[key]
        row.update(source=source, id=oid)
        return row
