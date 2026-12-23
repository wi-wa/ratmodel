"""Public-list readers. Thread only on explicit references; never infer parents by subject."""

from common import *
import zipfile, email, email.utils, email.header, gzip, multiprocessing as mp
from datetime import timezone

BOUND = re.compile(
    rb"(?m)^From [^\n]{1,180}(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) [A-Za-z]{3} [ 0-9]{2} [0-9:]{7,8} [^\n]*\d{4}[^\n]*\n"
)
ADDR = re.compile(r"(?i)[\w.\-+%]+(?:@| at )[\w.-]+(?:\.| dot )[a-z]{2,}\b")
FOCUS = re.compile(
    r"(?i)\b(?:AGI|AI (?:safety|risk|alignment)|artificial intelligence|rationality|Yudkowsky|Bostrom|intelligence explosion|singularity|idea futures|prediction markets?|extropian\w*|futarchy|decision theory|economics of attention|transhuman\w*|Bayesian\w*)\b"
)


def clean(s):
    s = re.split(
        r"(?im)^ *(?:-- ?$|_{8,}|-{3,} ?(?:original message|forwarded message)|To unsubscribe|Next part|An HTML attachment|AGI \| Topicbox|Delivery options:|View this message at|Unsubscribe:|-----BEGIN PGP SIGNATURE-----)",
        s.replace("\r", ""),
    )[0]
    s = re.sub(
        r"(?im)^\s*(?:[>│|].*|(?:On .{1,240}|.{1,80}) (?:wrote|writes):\s*$|(?:From|Sent|Subject|To|Cc|Date): .*|\[email.protected\])",
        "",
        s,
    )
    return squash(ADDR.sub("[address]", s))


def decode(b, enc=None):
    if not isinstance(b, bytes):
        return b or ""
    for e in [enc, "utf-8", "windows-1252", "latin-1"]:
        if e:
            try:
                return b.decode(e)
            except (LookupError, UnicodeError):
                pass
    return b.decode(errors="replace")


def header(x):
    try:
        return "".join(decode(b, e) for b, e in email.header.decode_header(x or ""))
    except Exception:
        return str(x or "")


def mid(s):
    s = re.sub(r"\s+at\s+", "@", s.strip().strip("<>")).strip().lower()
    return dig(s) if s else None


def entry(key, ref, subj, body, date, url, author):
    try:
        dt = email.utils.parsedate_to_datetime(date)
        if dt.tzinfo:
            dt = dt.astimezone(timezone.utc)
        dt = dt.isoformat()
    except Exception:
        dt = None
    author = ADDR.sub("", author).strip(' "<>()')
    title = ADDR.sub(
        "[address]",
        re.sub(r"(?i)^(?:(?:re|fwd?):\s*|\[(?:sl4|exi|agi|extropians)\]\s*)+", "", subj.strip()),
    ).strip()
    body = clean(body)
    i = mid(key) or dig(str((url, date, title, body)))
    return i, mid(ref), title, body, dt, url, author if "@" not in author else ""


def parse(b, url):
    m = email.message_from_bytes(b)
    key = re.search("<([^>]+)>", m.get("Message-ID", ""))
    refs = re.findall("<([^>]+)>", m.get("In-Reply-To", "") + " " + m.get("References", ""))
    part = next(
        (
            p
            for p in m.walk()
            if p.get_content_type() == "text/plain" and p.get_content_disposition() != "attachment"
        ),
        None,
    )
    if part is None:
        part = next((p for p in m.walk() if p.get_content_type() == "text/html"), None)
    if part is None:
        return
    txt = decode(part.get_payload(decode=True), part.get_content_charset())
    if part.get_content_type() == "text/html":
        txt = text(txt)
    author = email.utils.parseaddr(header(m.get("From")))[0]
    return entry(
        key[1] if key else "",
        refs[-1] if refs else "",
        header(m.get("Subject")),
        txt,
        m.get("Date", ""),
        url,
        author,
    )


def mbox(args):
    name, (url, n, *_) = args
    b = file(name, url).read_bytes()
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    parts = BOUND.split(b)
    if len(parts) == 1:
        raise ValueError(url)
    result = []
    for part in parts[1:]:
        try:
            result.append(parse(part, url))
        except Exception as e:
            result.append(None)
    return result


def crypto():
    z = zipfile.ZipFile(C / "cypherpunks.zip")
    for name in z.namelist():
        if not re.search("/archive/\d+/\d+/[\da-f]{64}/index.html$", name):
            continue
        b = z.read(name)
        h = b.split(b'<pre class="highlight"><code>')[-1].split(b"</code>")[0]
        t = html.unescape(h.decode("utf8", "replace"))
        if not FOCUS.search(t):
            continue
        yield parse(
            t.encode(), "https://mailing-list-archive.cryptoanarchy.wiki/" + name.split("/", 1)[1][:-10]
        )


def sl():
    for u, n, *_ in read(C / "sl4idx.json"):
        for key in re.findall(r'(?i)href="(\d+\.html)"', file("sl4idx", u).read_text(errors="replace")):
            url = urljoin(u, key)
            p = file("sl4", url)
            if not p.exists():
                continue
            s = decode(p.read_bytes())
            m = dict(re.findall(r'<!-- (\w+)="(.*?)" -->', s))
            if 'body="start"' not in s:
                continue
            b = text(s.split('body="start" -->')[-1].split('<!-- body="end"')[0])
            yield entry(
                m.get("id", ""),
                m.get("inreplyto", ""),
                html.unescape(m.get("subject", "")),
                b,
                m.get("sent", ""),
                url,
                html.unescape(m.get("name", "")),
            )


INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def mail_body(raw):
    tree = lh.fromstring(INVALID_XML.sub("", raw))
    nodes = tree.xpath('//div[@class="msgBody"]')
    if not nodes:
        return tree, ""
    body = nodes[0]
    # Numeric entities can introduce more control characters after parsing.
    for node in body.iter():
        for field in ("text", "tail"):
            value = getattr(node, field)
            if value and INVALID_XML.search(value):
                setattr(node, field, INVALID_XML.sub("", value))
    for el in body.xpath('.//blockquote|.//*[@class="__cf_email__"]'):
        el.drop_tree()
    return tree, plain(body)


def mailarchive(name):
    everything = name.startswith("everything")
    idx = read(C / "mail_index.json")
    urls = [u for k, v in idx.items() if (k == "everything_list") == everything for u in v]
    sources = [("everything_mail" if everything else "agi_mail", urls)]
    if (C / "mail_additions.json").exists():
        sources.append(
            (
                "list_extra",
                [
                    u
                    for u, v in read(C / "mail_additions.json").items()
                    if (v == "everything_list") == everything
                ],
            )
        )
    for folder, urls in sources:
        for url in urls:
            p = file(folder, url)
            if not p.exists():
                continue
            raw = p.read_bytes().decode("utf8", "replace")
            t, body = mail_body(raw)
            if not body:
                continue

            def field(expr):
                return str(t.xpath("string(" + expr + ")")).strip()

            title = field('//span[@class="subject"]')
            if everything and not re.search(
                r"(?i)\b(?:AGI|AI|conscious\w*|intelligence|philosoph\w*|anthropic|mind|decision|theory|comput\w*|identity|logic|free will|belief|epistem\w*|theorem|quantum|rational\w*|Bayes\w*|physics|observer\w*|multiverse|qualia|simulation|prediction|doomsday|probab\w*)\b",
                title + " " + body[:400],
            ):
                continue
            parent = field(
                '//li[contains(@class,"tSliceCur")]/parent::ul/parent::li/preceding-sibling::li[1][contains(@class,"icons-email")]/span[@class="subject"]/a/@href',
            )
            ref = urljoin(url, parent) if re.fullmatch(r"msg[0-9]+[.]html", parent) else ""
            yield entry(
                url,
                ref,
                title,
                body,
                field('//span[@class="date"]'),
                url,
                field('//span[contains(@class,"sender")]'),
            )


def threads(name, items):
    counted = Counter()
    byid = {}
    for e in items:
        counted["entries"] += 1
        if not e:
            counted["unparsed"] += 1
            continue
        if len(e[3]) < 20:
            counted["empty_or_quote"] += 1
            continue
        if e[0] in byid:
            counted["same_id"] += 1
        if e[0] not in byid or len(e[3]) > len(byid[e[0]][3]):
            byid[e[0]] = e
    print(name, counted, flush=True)
    groups = defaultdict(list)
    for k, e in byid.items():
        root = k
        seen = set()
        while byid[root][1] in byid:
            if root in seen:
                root = min(seen)
                break
            seen.add(root)
            root = byid[root][1]
        if root != k:
            groups[root].append(k)
        else:
            groups[root]
    for i, keys in groups.items():
        e = byid[i]
        comments = []
        for k in sorted(keys, key=lambda k: (byid[k][4] or "", k)):
            _, ref, subj, b, dt, u, author = byid[k]
            comments.append(
                dict(id=k, parent_id=None if ref == i else ref, body=b, author=author, postedAt=dt)
            )
        yield rec(
            i,
            e[2],
            e[3],
            comments,
            postedAt=e[4],
            url=e[5],
            author=e[6],
            missing_parent=bool(e[1] and e[1] not in byid),
            source_type="mail",
        )


def run(name):
    if name in ["extropians", "extropy_chat"]:
        with mp.Pool(8) as pool:
            it = pool.imap(mbox, [(name, x) for x in read(C / (name + ".json")) if x[1]])
            save(name, threads(name, (x for part in it for x in part)))
    else:
        save(
            name,
            threads(
                name, sl() if name == "sl4" else crypto() if name == "cypherpunks" else mailarchive(name)
            ),
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
