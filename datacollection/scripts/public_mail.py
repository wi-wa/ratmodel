"""Enumerate historical archives from the public monthly index. Search fragments are not documents."""

from mail import *
from urllib.parse import urlencode
from datetime import datetime

LISTS = {
    "everything_list": ("everything-list@googlegroups.com", 1997, 2026),
    "agi_topicbox": ("agi@agi.topicbox.com", 2017, 2026),
    "agi_relay": ("agi@listbox.com.email.enqueue.archive.listbox.com", 2010, 2018),
    "agi_listbox": ("agi@listbox.com", 1998, 2011),
}
RELEVANT = re.compile(
    r"(?i)\b(?:AI|AGI|Bayes\w*|intelligence|conscious\w*|rational\w*|anthropic\w*|measure problem|reason\w*|many worlds|decision theory|free will|computation\w*|simulation\w*|personal identity|probability|Gödel|sentien\w*|quantum mind|singularity|prediction markets?|Yudkowsky|Bostrom|Turing|alignment|doomsday|epistem\w*|utility|multiverse|observer\w*|functionalism|philosophy|qualia|mind upload\w*)\b"
)


def index(name):
    address, a, b = LISTS[name]
    out = {}
    errors = []
    total = 0
    for year in range(b, a - 1, -1):
        for month in range(1, 13):
            offset = 0
            while True:
                params = {"l": address, "q": f"date:{year}{month:02d}*", "o": "newest", "start": offset}
                u = "https://www.mail-archive.com/search?" + urlencode(params)
                try:
                    t = lh.fromstring(get("mail_pages", u).decode("utf8", "replace"))
                except Exception as e:
                    errors.append([u, type(e).__name__])
                    if len(errors) > 4:
                        atom(C / (name + "_errors.json"), errors)
                        return out
                    break
                refs = t.xpath('//h3/span[@class="subject"]/a[@href]')
                for ref in refs:
                    uri = urljoin(u, ref.get("href"))
                    title = ref.text_content().strip()
                    if "/" + address + "/msg" in uri:
                        out[uri] = title
                offset += len(refs)
                if len(refs) < 100 or offset >= 10000:
                    break
        atom(C / (name + "_all.json"), out)
        print(name, year, len(out))
    atom(C / (name + "_errors.json"), errors)
    return out


def gather():
    out = {}
    chosen = {}
    for name in LISTS:
        data = index(name)
        out[name] = len(data)
        for url, title in data.items():
            if name == "everything_list" and not RELEVANT.search(title):
                continue
            if not file("agi_mail", url).exists() and not file("everything_mail", url).exists():
                chosen[url] = name
    atom(C / "mail_totals.json", out)
    atom(C / "mail_additions.json", chosen)
    print(out, Counter(chosen.values()))
    batch("list_extra", chosen, 2)


if __name__ == "__main__":
    gather()
