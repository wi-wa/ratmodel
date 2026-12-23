from net import *
import csv, html
from collections import Counter


def crypto():
    repo = "cryptoanarchywiki/mailing-list-archive"
    rev = orjson.loads(get("discovery", "https://api.github.com/repos/" + repo + "/commits/master"))[
        "sha"
    ]
    u = "https://codeload.github.com/" + repo + "/zip/" + rev
    out = C / "cypherpunks.zip"
    if not out.exists():
        with requests.get(u, timeout=180, stream=True) as r, out.with_suffix(".part").open("wb") as f:
            r.raise_for_status()
            for b in r.iter_content(1048576):
                f.write(b)
        out.with_suffix(".part").replace(out)
    atom(C / "cypherpunks.json", {"url": u, "bytes": out.stat().st_size})
    print("crypto", out.stat().st_size)


def mail():
    rows = list(csv.reader(open(D / "configs/inventory.csv", encoding="utf-8-sig")))[1:]
    idx = {}
    names = ["agi_topicbox", "agi_relay", "agi_listbox", "everything_list"]
    for name, i in zip(names, [9, 13, 25, 3]):
        r = rows[i]
        assert "mail-archive.com" in r[-1], r[0]
        base = r[-1]
        url = base
        seen = set()
        messages = {}
        while url and url not in seen:
            seen.add(url)
            try:
                b = get("mail_idx", url).decode("utf8", "replace")
            except Exception as e:
                print(name, str(e)[:170])
                break
            for key, title in re.findall(r'(?i)href="(msg\d+\.html)">(.*?)</a>', b):
                title = html.unescape(title)
                if name == "everything_list" and not re.search(
                    r"\b(AI|AGI|Bayes\w*|intelligence|conscious\w*|rational\w*|anthropic\w*|measure problem|reason\w*|many worlds|decision theory|free will|comput\w*|simulation\w*|identity|probability|Gödel|sentien\w*|quantum mind|singularity|prediction markets?|Yudkowsky|Bostrom|Turing|alignment|argument|doomsday|epistem\w*|utility|multiverse|observer\w*|functionalism|philosophy|qualia)\b",
                    title,
                    re.I,
                ):
                    continue
                messages[urljoin(url, key)] = title
            m = re.search('(?i)href="(mail[0-9]+.html)"[^>]*>Earlier messages', b)
            url = urljoin(base, m[1]) if m else None
        idx[name] = messages
        atom(C / "mail_index.json", idx)
        print(name, len(seen), len(messages))
        if name == "agi_listbox":
            batch("agi_mail", [u for n in names[:3] for u in idx[n]], 2)
    batch("everything_mail", idx["everything_list"], 2)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
