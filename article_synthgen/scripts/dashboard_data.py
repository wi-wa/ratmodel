"""Materialize dashboard data from committed, training-ready outputs."""
import json
from datetime import datetime, timezone


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


class Dashboard:
    def __init__(self, db, directory, targets):
        self.directory = directory
        self.sources = {}
        for kind, target in targets.items():
            (directory / kind).mkdir(parents=True, exist_ok=True)
            self.sources[kind] = {"target": target, "characters": 0, "samples": []}
        for body, in db.execute("SELECT body FROM docs WHERE ready=1 ORDER BY rowid"):
            self.add(json.loads(body))
        self.snapshot("Running")

    def add(self, doc):
        kind = doc["kind"]
        key = [doc["post_idx"], doc["comment_idx"], doc["generation_idx"]]
        filename = "-".join(map(str, key)) + ".json"
        write_json(self.directory / kind / filename, doc)
        chars = len(doc["text"]) if kind == "article" else sum(len(m["content"]) for m in doc["messages"])
        self.sources[kind]["characters"] += chars
        self.sources[kind]["samples"].append(key)

    def snapshot(self, state):
        write_json(self.directory / "summary.json", {
            "state": state, "updated": datetime.now(timezone.utc).isoformat(), "sources": self.sources,
        })
