"""Collect the inventory's publisher and personal sites via their own indexes."""

from net import *
from urllib.parse import urlparse
import itertools, csv
from bs4 import BeautifulSoup
from collections import defaultdict, Counter

rows = list(csv.reader(open(D / "configs/inventory.csv", encoding="utf-8-sig")))[1:]
sources = {
    17: "jeff_kaufman",
    27: "scott_aaronson",
    30: "chai",
    31: "coefficient_giving",
    32: "acx_expansion",
    33: "ssc_expansion",
    34: "meteuphoric",
    35: "import_ai_wp",
    36: "zvi_substack",
    37: "hours_80000",
    38: "future_of_life",
    40: "mats",
    42: "paul_graham",
    43: "far_events",
    44: "putanumonit",
    46: "dwarkesh",
    48: "uk_aisi",
    49: "govai",
    50: "alignment_newsletter",
    51: "import_ai",
    52: "center_long_term_risk",
    54: "zvi_wp",
    55: "far_ai",
    56: "ai_safety_camp",
    57: "nick_bostrom",
    58: "cold_takes",
    59: "thinking_complete",
    60: "hear_this_idea",
    61: "bounded_regret",
    62: "minding_our_way",
    63: "neel_nanda",
    64: "axrp",
    65: "eleutherai",
    66: "joe_carlsmith",
    67: "carlsmith_substack",
    68: "greenblatt",
    69: "reflective_disequilibrium",
    70: "cais",
    72: "fhi",
    74: "distill",
    75: "transluce",
    77: "forecasting_research",
    78: "metr_expansion",
    79: "planned_obsolescence",
    80: "narrative_ark",
    81: "ml_safety_newsletter",
    82: "yudkowsky",
    83: "generative_ink",
    85: "agent_models",
    86: "after_hours",
    88: "ai_futures_expansion",
    89: "rohin_shah",
    90: "epoch_newsletter",
    91: "redwood_expansion",
    95: "xpt",
    102: "mind_the_future",
}
filters = {
    17: r"^/p/.+",
    27: r"\?p=\d+",
    31: r"^/research/.+",
    33: r"^/20\d\d/\d\d/\d\d/",
    37: r"/episodes/",
    38: r"^/podcast/.+",
    40: r"^/research/.+",
    42: r"^[a-zA-Z0-9_-]+\.html$",
    43: r"^/event-recordings/",
    48: r"^/(blog|research)/.+",
    49: r"/research-paper/",
    50: r"mailchi\.mp/|list-manage.com/track",
    52: r"/research/.+",
    55: r"^/(research|blog)/",
    56: r"^/research-outputs/",
    57: r"\.(pdf|html?)$|^/(papers|ethics|views|fable|astronomical)/.+",
    63: r"^/(blog|mechanistic-interpretability)/.+",
    64: r"^/episode/",
    65: r"^/(?!tags|categories|archive)[^/]+/$",
    68: r"^/blog/",
    70: r"/blog/[^/]+",
    72: r"\.pdf$",
    74: r"^/?20\d\d/",
    75: r"^/(investigations/blog/|docent/blog/|[a-z0-9-]+$)",
    77: r"^/research/.+",
    78: r"/blog/20",
    82: r"^/(rational|singularity|other)/.+",
    83: r"^/posts/.+",
    85: r"^/chapters/.+",
    86: r"/episodes/",
    102: r"^/p/|^/posts/",
}
for i in (32, 36, 46, 51, 67, 79, 80, 81, 88, 90, 91):
    filters[i] = r"^/p/.+"
for i in (34, 35, 44, 54, 59, 66, 69):
    filters[i] = r"^/20\d\d/"
papers = []
fail = {}


def listing(i):
    name = sources[i]
    url = rows[i][-1]
    out = []

    def one(u):
        b = get("site_index", u)
        t = b.decode("utf8", "replace")
        if "<urlset" in t:
            return re.findall(r"<loc>(.*?)</loc>", t)
        if i == 60:
            return re.findall(r"<item[ >].*?<link>(.*?)</link>", t, re.S)
        return [a.get("href", "") for a in BeautifulSoup(b, "lxml").select("a[href]")]

    try:
        links = one(url)
        if i == 49:
            links += one(url + "?2130c8d6_page=2")
        if i == 70:
            links += one("https://www.safe.ai/sitemap.xml")
        if i == 42:
            links = links[links.index("greatwork.html") :] if "greatwork.html" in links else links
        if i == 95:
            return [url]
        if i == 75:
            links = (
                links[links.index("/eu-ai-office-harmful-manipulation") :]
                if "/eu-ai-office-harmful-manipulation" in links
                else links
            )
        for key in links:
            key = key.split("#")[0].strip()
            link = urljoin(url, key)
            p = urlparse(link)
            if not key or p.scheme not in ["http", "https"]:
                continue
            if re.search(r"(^|\.)arxiv.org$", p.hostname or ""):
                papers.append(dict(url=link, source=name))
                continue
            if i == 30:
                if (
                    p.hostname
                    in (
                        "openreview.net",
                        "proceedings.mlr.press",
                        "papers.nips.cc",
                        "proceedings.neurips.cc",
                        "aclanthology.org",
                        "dl.acm.org",
                        "link.springer.com",
                        "doi.org",
                        "www.ijcai.org",
                        "aaai.org",
                    )
                    and len(p.path) > 8
                ):
                    out.append(link)
                continue
            if i not in (50, 60, 72) and p.netloc.removeprefix("www.") != urlparse(
                url
            ).netloc.removeprefix("www."):
                continue
            if (
                i == 50
                and p.hostname not in ("mailchi.mp", "us17.campaign-archive.com")
                and not (p.hostname or "").endswith("list-manage.com")
            ):
                continue
            if i == 72 and not (p.hostname or "").endswith("futureofhumanityinstitute.org"):
                continue
            if i == 60 and not (p.hostname or "").endswith("hearthisidea.com"):
                continue
            if i in (42, 50):
                target = key
            else:
                target = p.path + ("?" + p.query if p.query else "")
            if not re.search(filters.get(i, ".+"), target, re.I):
                continue
            if i == 75 and p.path in ("/donate", "/responsible-disclosure-policy", "/2025-fundraiser"):
                continue
            out.append(link)
    except Exception as e:
        fail[name] = str(e)[:170]
    return list(dict.fromkeys(out))


def run():
    idx = {sources[i]: urls for i, urls in zip(sources, parallel(listing, list(sources), 15))}
    atom(C / "web_index.json", idx)
    atom(C / "web_papers.json", papers)
    atom(C / "web_errors.json", fail)
    print("index", sum(map(len, idx.values())), len(papers), fail, [k for k, v in idx.items() if not v])

    def fetch(name):
        urls = idx[name]
        log = []
        for url in urls:
            try:
                b = get("web", url)
                log.append((url, len(b)))
            except Exception as e:
                log.append((url, 0, str(e)[:140]))
                if (
                    len(log) >= 4
                    and not any(x[1] for x in log[-4:])
                    and all("429" in x[2] or "403" in x[2] or "Connection" in x[2] for x in log[-4:])
                ):
                    break
        atom(C / "web_status" / (name + ".json"), log)
        print(name, len(urls), len(log), sum(bool(x[1]) for x in log), flush=True)

    list(parallel(fetch, sorted(idx, key=lambda k: -len(idx[k])), 32))


if __name__ == "__main__":
    run()
