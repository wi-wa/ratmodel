from net import *


def stampy():
    name = "StampyAI/alignment-research-dataset"
    rev = orjson.loads(get("discovery", "https://huggingface.co/api/datasets/" + name))["sha"]
    idx = orjson.loads(get("discovery", "https://huggingface.co/api/datasets/" + name + "/tree/" + rev))
    result = batch(
        "stampy",
        [
            "https://huggingface.co/datasets/" + name + "/resolve/" + rev + "/" + d["path"]
            for d in idx
            if d["path"].endswith(".jsonl")
        ],
        4,
    )


def ext():
    idx = orjson.loads(
        get("discovery", "https://api.github.com/repos/macterra/extropians/contents/archives")
    )
    batch("extropians", [r["download_url"] for r in idx], 4)


def chat():
    base = "https://lists.extropy.org/pipermail/extropy-chat/"
    idx = get("discovery", base).decode("latin1")
    batch(
        "extropy_chat",
        [base + u for u in re.findall(r'(?i)href="([0-9]+-[A-Za-z]+\.txt(?:\.gz)?)"', idx)],
        2,
    )


def sl():
    base = "http://sl4.org/archive/"
    dirs = sorted(set(re.findall(r"[0-9]{4}/index.html", get("discovery", base).decode("latin1"))))
    indexes = batch("sl4idx", [base + d for d in dirs], 2)
    urls = []
    for url, n, *_ in indexes:
        if not n:
            continue
        urls.extend(
            urljoin(url, x)
            for x in re.findall(r'(?i)href="(\d+\.html)"', get("sl4idx", url).decode("latin1"))
        )
    batch("sl4", urls, 2)


def model():
    name = "sentence-transformers/all-MiniLM-L6-v2"
    info = orjson.loads(get("discovery", "https://huggingface.co/api/models/" + name))
    atom(C / "encoder.json", {"name": name, "sha": info["sha"]})
    for fn in ("tokenizer.json", "onnx/model_quint8_avx2.onnx"):
        url = "https://huggingface.co/" + name + "/resolve/" + info["sha"] + "/" + fn
        atom(C / "encoder" / fn.split("/")[-1], get("encoder_cache", url, timeout=140))
    print("model ok", flush=True)


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(6) as pool:
        jobs = [
            pool.submit(f)
            for f in [stampy, ext, chat, sl, model]
            if len(sys.argv) == 1 or f.__name__ in sys.argv
        ]
        for job in cf.as_completed(jobs):
            if job.exception():
                print(str(job.exception())[:180], flush=True)
