"""Read Hugging Face drafter relations. Only the supervisor can verify a speedup."""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

HUB = "https://huggingface.co/api/models"
METHODS = {"dflash2": "draft-dflash2", "dspark": "draft-dspark", "eagle3": "draft-eagle3"}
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


def _field(raw: str) -> list[str] | str:
    value = raw.strip()
    if value.startswith("[") and value.endswith("]"):
        return [v.strip().strip("\"'") for v in value[1:-1].split(",")]
    return value.strip("\"'") if value else []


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
        card[key] = _field(raw)
    return {}


def _parent(card: dict) -> str:
    bases = _strings(card.get("base_model"))
    relation = card.get("base_model_relation")
    mirror = not relation and {"gguf", "quantized"}.intersection(_strings(card.get("tags")))
    return _repo(bases[0]) if len(bases) == 1 and (relation == "quantized" or mirror) else ""


def _hub_json(url: str) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            return json.loads(response.read(2_000_000))
    except (OSError, ValueError, http.client.HTTPException):
        return None


def _pinned_parent(repo: str, revision: str) -> str:
    if not repo or not re.fullmatch("[0-9a-f]{40}", revision):
        return ""
    data = _hub_json(f"{HUB}/{repo}/revision/{revision}?expand=cardData&expand=tags&expand=sha")
    if not isinstance(data, dict) or data.get("id") != repo or data.get("sha") != revision:
        return ""
    card = data.get("cardData")
    if not isinstance(card, dict):
        return ""
    bases = _strings(card.get("base_model"))
    if len(bases) == 1 and f"base_model:quantized:{bases[0]}" in _strings(data.get("tags")):
        return _repo(bases[0])
    return _parent(card)


def _target(model: str | Path, offline: bool) -> str:
    path = Path(model).expanduser().absolute()
    if not path.exists():
        return _repo(str(model))
    folder = path if path.is_dir() else path.parent
    for directory in (folder, *folder.parents):
        if directory.parent.name == "snapshots" and directory.parent.parent.name.startswith("models--"):
            repo = _repo(directory.parent.parent.name.removeprefix("models--").replace("--", "/"))
            parent = _parent(_frontmatter(directory / "README.md"))
            if not parent and not offline and path.suffix.lower() == ".gguf":
                parent = _pinned_parent(repo, directory.name)
            return parent or repo
    if path.is_file() and (base := _parent(_frontmatter(path.with_suffix(".md")))):
        return base
    return _parent(_frontmatter(folder / "README.md"))


def _method(card: dict, target: str, tags: Any = None) -> str:
    if card.get("base_model_relation") != "drafter" or target not in _strings(card.get("base_model")):
        return ""
    methods = {s.lower().replace("-", "") for s in _strings(tags) + _strings(card.get("tags"))}
    recognized = methods.intersection(METHODS)
    return METHODS[recognized.pop()] if len(recognized) == 1 else ""


def _hub_method(card: dict, target: str, tags: Any) -> str:
    """The method of a Hub search hit. The Hub's own drafter tag for `target` also counts: it follows a
    renamed base repo and a relation the card leaves out (Inferact/GLM-5.4-DFlash2 does both)."""
    if f"base_model:drafter:{target}" in _strings(tags):
        card = {**card, "base_model_relation": "drafter", "base_model": target}
    return _method(card, target, tags)


def _vllm_state(repo: str, revision: str) -> str:
    """How vLLM loads a DFlash2 drafter in the Speculators format, or "" when this is not one."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        return ""
    config = _hub_json(f"https://huggingface.co/{repo}/resolve/{revision}/config.json")
    if not isinstance(config, dict) or config.get("speculators_model_type") != "dflash2":
        return ""
    spec = config.get("speculators_config")
    methods = spec.get("proposal_methods") if isinstance(spec, dict) else None
    tokens = methods[0].get("speculative_tokens") if isinstance(methods, list) and methods and isinstance(
        methods[0], dict) else None
    if type(tokens) is not int or tokens < 1:
        return ""
    launch = json.dumps({"method": "dflash", "model": repo, "num_speculative_tokens": tokens})
    return f"vLLM: --speculative-config '{launch}'"


def _hub_drafters(target: str) -> dict[str, tuple[str, str]]:
    query = urllib.parse.urlencode({"filter": f"base_model:drafter:{target}", "cardData": "true", "full": "true"})
    hits = _hub_json(f"{HUB}?{query}")
    found = {}
    for hit in hits if isinstance(hits, list) else ():
        if not isinstance(hit, dict) or not isinstance(card := hit.get("cardData"), dict):
            continue
        repo = _repo(hit.get("id"))
        if repo and (spec := _hub_method(card, target, hit.get("tags"))):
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


class _Snapshot(NamedTuple):
    repo: str
    folder: Path
    spec: str
    parent: str
    missing_card: bool


def _snapshots(root: Path, target: str) -> Iterator[_Snapshot]:
    for folder in sorted(root.glob("models--*--*/snapshots/*")):
        repo = _repo(folder.parent.parent.name.removeprefix("models--").replace("--", "/"))
        if not repo or not _inside(folder, root):
            continue
        readme = folder / "README.md"
        card = _frontmatter(readme) if _inside(readme, root) else {}
        yield _Snapshot(repo, folder, _method(card, target), _parent(card), not card)


def discover(model: str | Path, *, hf_repo: str = "") -> list[dict[str, str]]:
    """Return local contenders and metadata-only matches, never downloaded weights."""
    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "yes", "true", "on"}
    target = _repo(hf_repo) if hf_repo else _target(model, offline)
    if not target:
        return []
    root = _cache_root()
    snapshots = list(_snapshots(root, target))
    methods = {s.repo: s.spec for s in snapshots if s.spec}
    need_hub = not methods or any(s.missing_card for s in snapshots)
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
    gguf_target = Path(model).suffix.lower() == ".gguf"
    for repo in sorted(methods.keys() - local):
        vllm = "" if gguf_target or repo not in remote else _vllm_state(repo, remote[repo][1])
        rows.append(dict(repo=repo, spec=methods[repo], gguf="", state=vllm or "needs GGUF",
                         source="Hub" if repo in remote else "local card", lineage=""))
    return rows
