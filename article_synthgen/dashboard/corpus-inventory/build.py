"""Build dashboard inventory statistics from the finished JSONL corpus."""
import argparse
import csv
import json
from pathlib import Path

def summarize_source(path):
    count = 0
    comments = 0
    article_chars = 0
    comment_chars = 0

    with path.open("rb") as f:
        for line in f:
            row = json.loads(line)
            count += 1
            article_chars += len(row["title"]) + len(row["body"])
            for comment in row["comments"]:
                comment_chars += len(comment["body"])
            comments += len(row["comments"])
    return dict(source=path.stem, records=count, comments=comments, article_chars=article_chars,
                comment_chars=comment_chars)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_data", type=Path)
    parser.add_argument("output", type=Path, help="New directory outside the repository")
    args = parser.parse_args()
    files = sorted(args.raw_data.glob("*.jsonl"))
    if not files:
        parser.error("No JSONL sources found")
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [summarize_source(p) for p in files]
    (args.output / "inventory.json").write_text(json.dumps(sources, separators=(",", ":")))
    with (args.output / "sources.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["file", "records", "attached_comments", "estimated_tokens", "mean_tokens_per_record"])
        for s in sources:
            tokens = (s["article_chars"] + s["comment_chars"]) / 4
            writer.writerow(["raw_data/" + s["source"] + ".jsonl", s["records"], s["comments"],
                             tokens, round(tokens / s["records"], 2) if s["records"] else 0])
    print(f"{len(sources)} sources, {sum(s['records'] for s in sources):,} records")


if __name__ == "__main__":
    main()
