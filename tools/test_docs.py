"""The guide set under docs/: the hub reaches every guide, and every relative link and heading anchor resolves."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
GUIDES = ["quickstart.md", "architecture.md", "engine-compatibility.md", "xkv-bridge-long-context.md",
          "neural-conductor.md", "benchmarking-and-parity.md", "troubleshooting.md"]
LINK = re.compile(r"\]\(([^)#\s]*)(?:#([^)\s]*))?\)")


def anchors(path):
    """GitHub's heading slugs: lowercase, punctuation dropped, spaces to hyphens."""
    found = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if heading := re.match(r"#{1,6}\s+(.*)", line):
            text = re.sub(r"[`*_]", "", heading[1].strip().lower())
            found.add(re.sub(r"[^\w\- ]", "", text).replace(" ", "-"))
    return found


def test_hub_links_every_guide_and_every_guide_links_back():
    hub = (DOCS / "README.md").read_text(encoding="utf-8")
    assert [page for page in GUIDES if f"]({page})" not in hub] == []
    assert [page for page in GUIDES if "](README.md)" not in (DOCS / page).read_text(encoding="utf-8")] == []


def test_every_relative_link_and_anchor_in_the_guide_set_resolves():
    names = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    tracked = {(ROOT / name).resolve() for name in names}
    folders = {parent for path in tracked for parent in path.parents}
    broken = []
    for page in [DOCS / "README.md", *(DOCS / name for name in GUIDES)]:
        for target, anchor in LINK.findall(page.read_text(encoding="utf-8")):
            if "://" in target:
                continue
            dest = (page.parent / target).resolve() if target else page.resolve()
            if dest not in tracked and dest not in folders:
                broken.append(f"{page.name}: {target}")
            elif anchor and dest.suffix == ".md" and anchor not in anchors(dest):
                broken.append(f"{page.name}: {target}#{anchor}")
    assert broken == []
