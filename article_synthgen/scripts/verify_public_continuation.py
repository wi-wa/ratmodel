"""Recheck optional article shards and their writer messages with no private ledger."""
import argparse
import io
from pathlib import Path

import orjson as j

from continuation_data import require, sha
from export_continuation import writer_messages
from hf_read import BASE, OPTIONAL_GROUP, REVIEWED, Dataset, RawIndex

REFERENCE = Path(__file__).resolve().parents[1] / "generation_records/continuation_release.json"


def verify(args):
    release = j.loads(REFERENCE.read_bytes())
    base = Dataset(args.hf, BASE, args.workers)
    raw = RawIndex(base)
    data = Dataset(args.staged or args.hf, args.revision, args.workers)
    paths = data.paths(OPTIONAL_GROUP)
    require(paths == [f["path"] for f in release["files"]], "Unexpected continuation shards")
    seen, tokens, two = set(), 0, 0
    for (path, blob), item in zip(data.fetch(paths), release["files"], strict=True):
        require(len(blob) == item["bytes"] and sha(blob) == item["sha256"], f"Changed shard {path}")
        count = 0
        for line in io.BytesIO(blob):
            row = j.loads(line)
            require(row["id"] not in seen and row["run"] == REVIEWED, "Bad article identity")
            require(row["training_default"] is False and row["model_reviewed"] is True and
                    row["independent_review_pending"] is True, "Bad audit marker")
            seen.add(row["id"])
            messages = writer_messages(row, raw)
            require(sha(j.dumps(messages)) == row["writer_sha256"], f"Changed writer input {row['id']}")
            tokens += row["token_count"]
            two += int(len(row["sources"]) == 2)
            count += 1
        require(count == item["rows"], f"Wrong row count {path}")
        print(path, count, flush=True)
    require(len(seen) == release["rows"] and tokens == release["tokens"] and
            two == release["two_parent_rows"], "Totals differ")
    print("Verified rows, stored text tokens, two-parent rows", len(seen), tokens, two)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, help="Dataset root including data/raw_data")
    parser.add_argument("--staged", type=Path, help="Optional local release root with data/articles_unaudited")
    parser.add_argument("--revision", default="main", help="HF revision containing the optional shards")
    parser.add_argument("--workers", type=int, default=4)
    verify(parser.parse_args())
