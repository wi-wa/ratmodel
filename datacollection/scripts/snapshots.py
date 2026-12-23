from net import *

sets = {"ea": "x65617379/eaforum_260506", "nhop": "nhop/OpenReview"}
for n in ("papers", "arxiv", "papers-reviews", "reviews"):
    sets["or_" + n] = "ulab-ai/ResearchArcade-openreview-" + n


def download(key):
    d = sets[key]
    info = orjson.loads(get("probes", "https://huggingface.co/api/datasets/" + d))
    sha = info["sha"]
    folder = C / "snapshots" / key
    folder.mkdir(parents=True, exist_ok=True)
    urls = [
        "https://huggingface.co/datasets/" + d + "/resolve/" + sha + "/" + p["rfilename"]
        for p in info["siblings"]
        if p["rfilename"].endswith(".parquet")
    ]
    atom(
        folder / "receipt.json",
        {"urls": urls, "revision": sha, "license": info.get("cardData", {}).get("license")},
    )
    for i, u in enumerate(urls):
        p = folder / (str(i) + ".parquet")
        if p.exists():
            continue
        try:
            with requests.get(u, stream=True, timeout=180) as r, p.with_suffix(".part").open("wb") as f:
                if r.status_code != 200:
                    print(key, i, r.status_code)
                    continue
                for b in r.iter_content(2**20):
                    f.write(b)
            import pyarrow.parquet as pq

            q = pq.ParquetFile(p.with_suffix(".part"))
            print(key, i, q.metadata.num_rows, q.schema.names[:14])
            p.with_suffix(".part").replace(p)
        except Exception as e:
            print(key, i, type(e).__name__)


if __name__ == "__main__":
    list(parallel(download, sys.argv[1:] or list(sets), 3))
