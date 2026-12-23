"""Extract source documents from cached pages and research PDFs without executing site code."""

from common import *
import multiprocessing as mp, warnings


def valid_text(value):
    # Some PDFs contain unpaired UTF-16 surrogate code points in metadata.
    if not re.search(r"[\ud800-\udfff]", value):
        return value
    return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def pdf(b, u):
    import pymupdf as fitz

    fitz.TOOLS.mupdf_display_errors(False)
    fitz.TOOLS.mupdf_display_warnings(False)
    with fitz.open(stream=b, filetype="pdf") as doc:
        if doc.needs_pass:
            return
        title = valid_text((doc.metadata or {}).get("title") or "")
        pages = [valid_text(p.get_text(sort=True)) for p in doc]
    if not pages:
        return
    fallback = False
    if len("".join(pages).strip()) < 500:
        # Some older DVI papers have no text in MuPDF's layout-sorted mode.
        import pypdfium2 as pdfium

        with pdfium.PdfDocument(b) as alt:
            alternative = [valid_text(p.get_textpage().get_text_bounded()) for p in alt]
        if sum(map(len, alternative)) > sum(map(len, pages)):
            pages = alternative
            fallback = True
    damaged = sum(len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", p)) for p in pages)
    body = squash(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "�", "\n\n".join(pages)))
    if not title or re.search(r"(?i)untitled|microsoft word|\.(?:pdf|dvi)$|^arxiv:", title):
        title = next(
            (
                x.strip()
                for page in pages[:3]
                for x in page.splitlines()
                if len(x.strip()) >= 14
                and "arxiv" not in x.lower()
                and not re.search(r"(?i)submitted .+published|^journal of", x)
            ),
            "",
        )[:300]
    if len(body) < 500 or not title:
        return
    i = u.rsplit("/", 1)[1] if u.startswith("https://arxiv.org/pdf/") else dig(u)
    return rec(
        i,
        title,
        body,
        url=u,
        source_type="paper",
        pages=len(pages),
        pdf_reader="pdfium" if fallback else "mupdf",
        damaged_characters=damaged,
        arxiv_id=i if u.startswith("https://arxiv.org/pdf/") else None,
    )


def field(t, expr):
    return str(t.xpath("string(" + expr + ")")).strip()


def substack(t):
    s = field(t, '//script[@id="preloads-json"]')
    if not s:
        return {}
    return orjson.loads(s).get("post") or {}


def sub_comments(p):
    if not p.exists():
        return []
    out = []

    def visit(c, parent):
        i = "acx:comment:" + str(c["id"])
        b = c.get("body")
        if b and not c.get("deleted") and not c.get("suppressed"):
            out.append(
                dict(
                    id=i,
                    parent_id=parent,
                    author=c.get("name"),
                    body=b,
                    postedAt=c.get("date"),
                    karma=c.get("score"),
                )
            )
        for child in c.get("children") or []:
            visit(child, i)

    for c in read(p)["comments"]:
        visit(c, None)
    return out


def wordpress(t, s):
    out = []

    def key(li):
        if li is None:
            return None
        k = li.get("id", "").split("-")[-1]
        return "ssc:comment:comment-" + k if s == "ssc_expansion" else "wordpress:" + k

    for li in t.xpath('//li[starts-with(@id,"li-comment-") or starts-with(@id,"comment-")]'):
        if not li.get("id", "").split("-")[-1].isdigit():
            continue
        ancestor = next((x for x in li.iterancestors("li") if "comment-" in x.get("id", "")), None)
        author = field(li, './cite|./div/*/cite|./div/*/*[@class="fn"]|./div/*[@class="fn"]')
        parts = li.xpath(
            './p|./blockquote|./div/p|./div/*[@class="comment-body"]|./div/*[@class="comment-content"]|./article/*[@class="comment-content"]'
        )
        b = "\n".join(plain(x) for x in parts).strip()
        if b:
            out.append(dict(id=key(li), parent_id=key(ancestor), author=author, body=b))
    return out


def page(s, u, b):
    if b"%PDF-" in b[:128]:
        return pdf(b, u)
    if b"<html" not in b[:30000].lower() and b"<body" not in b.lower():
        return
    t = lh.fromstring(b.decode("utf8", "replace") if b"utf-8" in b[:6000].lower() else b)
    post = substack(t)
    if post and post.get("audience") not in (None, "everyone", "free"):
        return
    title = (
        post.get("title")
        or field(t, '//meta[@property="og:title"]/@content')
        or field(t, "//h1")
        or field(t, "//title")
    )[:500]
    if not title or re.search(
        "(?i)^just a moment|^403 |^404 |page not found|checking your browser|^access denied|^attention required|^enable javascript|^request blocked",
        title,
    ):
        return
    comments = []
    if s == "acx_expansion":
        comments = sub_comments(file("sub_comments", u))
    if not post:
        comments = wordpress(t, s)
    for x in t.xpath(
        '//*[@id="comments" or @id="respond" or @class="commentlist" or @class="postmetadata" or @class="sharedaddy" or @class="entry-footer" or @class="related-posts"]'
    ):
        x.drop_tree()
    xpaths = [
        '//*[@class="body markup"]',
        '//*[@class="pjgm-postcontent"]',
        '//*[@class="entry-content"]',
        '//*[@class="entry"]',
        '//*[@class="post-content e-content"]',
        '//*[@class="pt"]',
        "//d-article",
        '//*[@id="transcript"]',
        "//article",
    ]
    body = ""
    for query in xpaths:
        nodes = t.xpath(query)
        if len(nodes) == 1 and len(nodes[0].text_content()) > 120:
            body = plain(nodes[0])
            break
    if not body or len(body) < 300:
        import trafilatura

        candidate = (
            trafilatura.extract(
                b,
                url=u,
                include_comments=False,
                include_tables=True,
                include_links=False,
                output_format="txt",
            )
            or ""
        )
        if len(candidate) > len(body):
            body = candidate
    if len(body) < 150 and not comments:
        return
    if re.search(
        r"(?i)subscribe to (?:read|continue)|this post is for paid subscribers|upgrade to paid to read",
        body[-400:],
    ):
        return
    author = field(t, '//meta[@name="author"]/@content')
    date = post.get("post_date") or field(
        t, '//meta[@property="article:published_time"]/@content|//time/@datetime'
    )
    return rec(
        dig(u),
        title,
        body,
        comments,
        url=u,
        postedAt=date,
        author=author,
        source_type="transcript"
        if s in ("axrp", "hours_80000", "dwarkesh", "hear_this_idea", "future_of_life", "after_hours")
        else "web",
        publisher_id=post.get("id"),
    )


def parse(args):
    s, u = args
    group = "arxiv" if s == "arxiv" else "web"
    p = file(group, u)
    if not p.exists():
        return None, "not acquired"
    dst = file("extracted", s + " " + u)
    if dst.exists() and dst.stat().st_mtime >= max(
        p.stat().st_mtime,
        Path(__file__).stat().st_mtime,
        file("sub_comments", u).stat().st_mtime
        if s == "acx_expansion" and file("sub_comments", u).exists()
        else 0,
    ):
        return read(dst)
    try:
        r = page(s, u, p.read_bytes())
        res = [r, "ok" if r else "unusable"]
        if r:
            r["metadata"]["snapshot_sha256"] = dig(p.read_bytes())
    except Exception as e:
        res = [None, type(e).__name__ + " " + valid_text(str(e)[:110])]
    atom(dst, res)
    return res


def run(only):
    idx = {
        **read(C / "web_index.json"),
        **read(C / "extra_index.json"),
        "arxiv": ["https://arxiv.org/pdf/" + i for i in read(C / "paper_ids.json")],
    }
    if (C / "report_links.json").exists():
        idx["research_reports"] = list(read(C / "report_links.json"))
    if (C / "more_paper_ids.json").exists():
        idx["arxiv"].extend("https://arxiv.org/pdf/" + i for i in read(C / "more_paper_ids.json"))
    with mp.Pool(8, maxtasksperchild=240) as pool:
        for s, urls in sorted(idx.items(), key=lambda kv: -len(kv[1])):
            if only and s not in only:
                continue
            log = {}

            def gen():
                for u, (r, status) in zip(urls, pool.imap(parse, [(s, u) for u in urls], chunksize=4)):
                    log[u] = status
                    if r:
                        yield r

            save(s, gen())
            atom(C / "extraction" / f"{s}.json", log)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    run(sys.argv[1:])
