"""Public aggregate diagnostics. No titles, content, identifiers, local paths or credentials."""

from common import *


def generate(out, target):
    checked = read(out / ("READY.json" if (out / "READY.json").exists() else "preview.json"))
    counts = read(out / "counts.json")
    before = {f.stem for f in (D / "raw_data").glob("*.jsonl")}
    idx = {**read(C / "web_index.json"), **read(C / "extra_index.json")}
    stats = []
    for s in sorted(set(counts) | set(idx)):
        c = counts.get(s, {})
        category = (
            "Original"
            if s in before
            else "Forums"
            if s.startswith(("lw_", "ea_"))
            else "Stampy"
            if s.startswith("stampy_")
            else "Mail"
            if s in {"cypherpunks", "sl4", "agi_mail", "everything_list", "extropians", "extropy_chat"}
            else "Research"
            if s in ("arxiv", "research_reports", "openreview")
            else "Web"
        )
        x = {
            k: c.get(k, 0)
            for k in [
                "input",
                "merged",
                "canonical",
                "comments",
                "review",
                "eligible",
                "prior_articles",
                "branch",
                "standalone",
                "shortform",
                "tail",
                "document",
            ]
        }
        assert x["input"] == x["merged"] + x["canonical"]
        x["candidates"] = sum(x[k] for k in ("branch", "standalone", "shortform", "tail", "document"))
        x.update(key=s, category=category)
        report = (out if (out / "extraction").exists() else C) / "extraction" / (s + ".json")
        if report.exists():
            statuses = Counter(read(report).values())
            x["discovered"] = sum(statuses.values())
            x["acquired"] = x["discovered"] - statuses["not acquired"]
            x["missing"] = statuses["not acquired"]
        data = out / "sources" / (s + ".jsonl")
        x["bytes"] = data.stat().st_size if data.is_file() else 0
        if data.is_file():
            x["text_bytes"] = sum(
                len(r["title"].encode())
                + len(r["body"].encode())
                + sum(len(c["body"].encode()) for c in r["comments"])
                for r in lines(data)
            )
        else:
            x["text_bytes"] = 0
        stats.append(x)
    assert (
        sum(x["canonical"] for x in stats) == checked["records"]
        and sum(x["prior_articles"] for x in stats) == checked["history"]["pretrain"]
    )
    atom(
        target,
        dict(
            rows=stats,
            matched=checked["history"]["pretrain"],
            dialogues=checked["history"]["sft"],
            records=checked["records"],
            new_comments=checked["new_comments"],
            candidates=checked["candidates"],
            original=checked["originals"],
            date="18 Dec 2026",
        ),
    )


if __name__ == "__main__":
    generate(V / sys.argv[1], Path(sys.argv[2]))
