"""Create an immutable, checksummed corpus snapshot, then switch the relative 'current' link."""

from net import *
import subprocess, sqlite3


def run(script, *args):
    subprocess.run([sys.executable, "-B", "-u", str(D / "scripts" / script), *args], check=True, cwd=D)


def release(name):
    if not re.fullmatch("[a-z0-9][a-z0-9._-]*", name) or name == "current":
        raise ValueError(name)
    out = V / name
    if (out / "READY.json").exists():
        raise FileExistsError(name)
    out.mkdir(exist_ok=True)
    inp = out / "inputs"
    inp.mkdir(exist_ok=True)
    for p in (C / "normalized").glob("*.jsonl"):
        dest = inp / p.name
        if dest.exists():
            if not p.samefile(dest):
                raise ValueError("Inputs have changed. Use a fresh version.")
        else:
            os.link(p, dest)
    for n in ["normalized_counts", "extraction"]:
        for p in (C / n).glob("*.json"):
            atom(out / n / p.name, p.read_bytes())
    for name_in in [
        "encoder.json",
        "mail_totals.json",
        "paper_ids.json",
        "more_paper_ids.json",
        "report_links.json",
        "report_arxiv.json",
        "extropians.json",
        "extropy_chat.json",
        "stampy.json",
        "cypherpunks.json",
        "sl4.json",
        "agi_mail.json",
        "everything_mail.json",
        "list_extra.json",
        "arxiv.json",
        "or_pdf.json",
        "or_discussions.json",
    ]:
        src = C / name_in
        if src.exists():
            atom(out / "receipts" / name_in, src.read_bytes())
    for src in (C / "snapshots").glob("*/receipt.json"):
        atom(out / "receipts" / ("snapshot_" + src.parent.name + ".json"), src.read_bytes())
    run("freeze.py")
    run("build.py", name)
    run("embed.py")
    run("neighbors.py", name)
    run("relations.py", name)
    for p in inp.glob("*.jsonl"):
        assert p.samefile(C / "normalized" / p.name)
    run("verify.py", name)
    run("coverage_report.py", name, str(D / "reports" / (name + ".json")))
    run("lookup.py", "lesswrong", "1", "--version", name)
    run("lookup.py", "lesswrong", "1", "--version", name, "--kind", "sft")
    link = V / ("." + name + "-publish")
    link.symlink_to(name, target_is_directory=True)
    link.replace(V / "current")
    print("published", name)


if __name__ == "__main__":
    release(sys.argv[1])
