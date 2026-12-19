"""Read Hugging Face drafter relations. Only the supervisor can verify a speedup."""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HUB = "https://huggingface.co/api/models"
METHODS = {"dflash2": "draft-dflash2", "eagle3": "draft-eagle3"}
PENDING_PROBE = "pending probe"
_REPO = re.compile(r"[\w][\w.-]*/[\w][\w.-]*", re.ASCII)


def _repo(value: Any) -> str:
    if not isinstance(value, str) or ".." in value or "--" in value or not _REPO.fullmatch(value):
        return ""
    return value


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [s for s in value if isinstance(s, str)] if isinstance(value, list) else []


def _frontmatter(path: Path) -> dict[str, Any]:
    """The three top-level card fields we use, as scalars, flow lists or block lists."""
    try:
        with path.open(encoding="utf-8") as f:
            lines = f.read(65536).splitlines()
    except (OSError, UnicodeError):
        return {}
    if not lines or lines[0].strip() != "---":
        return {}
    card: dict[str, Any] = {}
    key = ""
    for line in lines[1:]:
        text = line.strip()
        if text in ("---", "..."):
            return card
        if not text or text.startswith("#"):
            continue
        if text.startswith("- ") and key and isinstance(card[key], list):
            card[key].append(text[2:].strip().strip("\"'"))
            continue
        key, sep, raw = line.partition(":")
        if not sep or key not in ("base_model_relation", "base_model", "tags"):
            key = ""
            continue
        value = raw.strip()
        if value.startswith("[") and value.endswith("]"):
            card[key] = [v.strip().strip("\"'") for v in value[1:-1].split(",")]
        else:
            card[key] = value.strip("\"'") if value else []
    return {}


def _parent(card: dict) -> str:
    bases = _strings(card.get("base_model"))
    relation = card.get("base_model_relation")
    mirror = not relation and {"gguf", "quantized"}.intersection(_strings(card.get("tags")))
    return _repo(bases[0]) if len(bases) == 1 and (relation == "quantized" or mirror) else ""


def _target(model: str | Path) -> str:
    path = Path(model).expanduser().absolute()
    if not path.exists():
        return _repo(str(model))
    folder = path if path.is_dir() else path.parent
    for directory in (folder, *folder.parents):
        if directory.parent.name == "snapshots" and directory.parent.parent.name.startswith("models--"):
            name = directory.parent.parent.name.removeprefix("models--").replace("--", "/")
            return _parent(_frontmatter(directory / "README.md")) or _repo(name)
    if path.is_file() and (base := _parent(_frontmatter(path.with_suffix(".md")))):
        return base
    return _parent(_frontmatter(folder / "README.md"))


def _method(card: dict, target: str, tags: Any = None) -> str:
    if card.get("base_model_relation") != "drafter" or target not in _strings(card.get("base_model")):
        return ""
    methods = {s.lower().replace("-", "") for s in _strings(tags) + _strings(card.get("tags"))}
    recognized = methods.intersection(METHODS)
    return METHODS[recognized.pop()] if len(recognized) == 1 else ""


def _hub_drafters(target: str) -> dict[str, tuple[str, str]]:
    query = urllib.parse.urlencode({"filter": f"base_model:drafter:{target}", "cardData": "true", "full": "true"})
    try:
        with urllib.request.urlopen(f"{HUB}?{query}", timeout=3) as response:
            hits = json.loads(response.read(2_000_000))
    except (OSError, ValueError):
        return {}
    found = {}
    for hit in hits if isinstance(hits, list) else ():
        if not isinstance(hit, dict) or not isinstance(card := hit.get("cardData"), dict):
            continue
        repo = _repo(hit.get("id"))
        if repo and (spec := _method(card, target, hit.get("tags"))):
            found[repo] = spec, hit.get("sha", "")
    return found


def _cache_root() -> Path:
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    return Path(cache or Path(home) / "hub").expanduser().resolve()


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve(strict=True).is_relative_to(root)
    except (OSError, RuntimeError):
        return False


def discover(model: str | Path, *, hf_repo: str = "") -> list[dict[str, str]]:
    """Return local contenders and metadata-only matches, never downloaded weights."""
    target = _repo(hf_repo) if hf_repo else _target(model)
    if not target:
        return []
    root = _cache_root()
    snapshots = []
    methods = {}
    for folder in sorted(root.glob("models--*--*/snapshots/*")):
        repo = _repo(folder.parent.parent.name.removeprefix("models--").replace("--", "/"))
        if not repo or not _inside(folder, root):
            continue
        readme = folder / "README.md"
        card = _frontmatter(readme) if _inside(readme, root) else {}
        spec = _method(card, target)
        snapshots.append((repo, folder, spec, _parent(card), not card))
        if spec:
            methods[repo] = spec

    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "yes", "true", "on"}
    need_hub = not methods or any(missing for _, _, _, _, missing in snapshots)
    remote = _hub_drafters(target) if not offline and need_hub else {}
    methods.update({repo: spec for repo, (spec, _) in remote.items()})
    rows = []
    local = set()
    for repo, folder, spec, parent, missing in snapshots:
        # A Hub result must never bless an unrelated revision already in the cache.
        if missing and repo in remote and remote[repo][1] == folder.name:
            spec = remote[repo][0]
        if not spec and parent in methods:
            spec = methods[parent]
        if not spec:
            continue
        for path in sorted(folder.rglob("*.gguf")):
            if path.is_file() and _inside(path, root):
                local.add(repo)
                rows.append(dict(repo=repo, spec=spec, gguf=str(path), state=PENDING_PROBE,
                                 source="Hub" if repo in remote else "local card", lineage=parent))
    for repo in sorted(methods.keys() - local):
        rows.append(dict(repo=repo, spec=methods[repo], gguf="", state="needs GGUF",
                         source="Hub" if repo in remote else "local card", lineage=""))
    return rows
