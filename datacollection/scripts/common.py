from net import *
import html, unicodedata
from lxml import html as lh
from collections import defaultdict, Counter

N = C / "normalized"
N.mkdir(parents=True, exist_ok=True)


def squash(text):
    return re.sub(
        r"\n(?:[ \t]*\n)+", "\n\n", re.sub("[ \t\u00a0]+", " ", text.replace("\r", ""))
    ).strip()


def norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def plain(node):
    for bad in node.xpath(
        ".//script|.//style|.//noscript|.//svg|.//form|.//button|.//nav|.//footer|.//iframe|.//template"
    ):
        bad.drop_tree()
    for item in node.xpath(".//img[@alt]"):
        item.tail = (" " + item.get("alt", "") + " ") + (item.tail or "")
    for item in node.xpath(".//p|.//br|.//div|.//li|.//pre|.//tr|.//blockquote|.//h1|.//h2|.//h3|.//h4"):
        item.tail = "\n" + (item.tail or "")
    for item in node.xpath(".//td|.//th"):
        item.tail = " | " + (item.tail or "")
    return squash(node.text_content())


def text(s):
    if not s or not s.strip():
        return ""
    try:
        return plain(lh.fragment_fromstring(s, create_parent="div"))
    except (ValueError, TypeError):
        return squash(html.unescape(re.sub("<[^>]*>", " ", s)))


def rec(key, title, body, comments=None, **meta):
    return dict(
        id=str(key),
        title=(title or "").strip(),
        body=body.strip(),
        comments=comments or [],
        metadata={k: v for k, v in meta.items() if v is not None},
    )


def save(name, rows):
    p = N / (name + ".jsonl")
    seen = set()
    stats = Counter()
    with p.with_suffix(".tmp").open("wb") as o:
        for r in rows:
            if not r:
                stats["empty"] += 1
                continue
            i = r["id"]
            if i in seen:
                stats["duplicate id"] += 1
                i += ":" + dig(r["body"])[:16]
                if i in seen:
                    continue
                r["id"] = i
            seen.add(i)
            put(o, r)
            stats["rows"] += 1
            stats["comments"] += len(r["comments"])
            stats["chars"] += len(r["body"])
    p.with_suffix(".tmp").replace(p)
    atom(C / "normalized_counts" / (name + ".json"), stats)
    print(name, dict(stats), flush=True)
