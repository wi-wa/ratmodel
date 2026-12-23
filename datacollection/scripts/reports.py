from common import *
from urllib.parse import unquote


def reports():
    sources = {
        "forecasting_research",
        "xpt",
        "govai",
        "cais",
        "ai_safety_camp",
        "mats",
        "uk_aisi",
        "far_ai",
        "nick_bostrom",
        "center_long_term_risk",
        "greenblatt",
        "redwood_expansion",
        "transluce",
        "fhi",
        "chai",
        "eleutherai",
        "epoch_newsletter",
        "metr_expansion",
        "coefficient_giving",
    }
    links = defaultdict(list)
    arxiv = defaultdict(list)
    idx = read(C / "web_index.json")
    for s in sorted(sources):
        for u in idx[s]:
            p = file("web", u)
            if not p.exists() or p.read_bytes().startswith(b"%PDF"):
                continue
            try:
                t = lh.fromstring(p.read_bytes())
            except Exception:
                continue
            for el in t.xpath("//a[@href]"):
                link = urljoin(u, el.get("href", "").strip().split("#")[0])
                if not link.startswith("https://"):
                    continue
                a = urlsplit(link)
                title = el.text_content().strip()[:180]
                pid = re.search("arxiv.org/(?:abs|pdf|html)/(\\d{4}\\.\\d{4,5})", link)
                if pid:
                    if s != "coefficient_giving" and (
                        pid[1] in u
                        or re.search(
                            "(?i)arxiv|read (?:our|the|full)|paper|pdf|publication|research", title
                        )
                    ):
                        arxiv[pid[1]].append([s, u, title])
                elif (
                    a.path.lower().endswith(".pdf")
                    and a.hostname
                    and re.fullmatch("[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}", a.hostname)
                ):
                    if s == "coefficient_giving" and not re.search(
                        "(?i)AI[- ]|intelligence|cognit|forecast|decision|predict|machine.learning|alignment|foundation.model|rational|catastrophic|conscious|future.of.human",
                        u + " " + title + " " + link,
                    ):
                        continue
                    if re.search(r"(?i)/privacy|/terms-of|cookie-policy|/annual-accounts", link):
                        continue
                    links[link].append([s, u, title])
    atom(C / "report_links.json", links)
    atom(C / "report_arxiv.json", arxiv)
    print("report URLs", len(links), "papers", len(arxiv.keys() - set(read(C / "paper_ids.json"))))
    batch("web", links, 6)


def more_arxiv():
    keys = read(C / "paper_ids.json")
    known = set(read(C / "existing_papers.json"))
    for r in lines(N / "stampy_arxiv.jsonl"):
        m = re.search(r"\d{4}\.\d{4,5}", r["metadata"].get("url", ""))
        if m:
            known.add(m[0])
    extra = sorted(read(C / "report_arxiv.json").keys() - set(keys) - known)
    atom(C / "more_paper_ids.json", extra)
    batch("arxiv", ["https://arxiv.org/pdf/" + k for k in keys + extra], 1)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
