"""Hugging Face Hub concerns: canonical ids and the shared download cache.

Why this module exists
----------------------
The Hub cache is keyed on the **exact repo id, case included**. Passing
`google/gemma-4-12b-it` and later `google/gemma-4-12B-it` therefore produces two
cache directories and downloads the same weights twice, even though the Hub
serves both spellings. Measured on this machine: two directories of
23,951,747,323 bytes each, about 24 GB of pure duplication, invisible until an
explicit audit.

The Hub already knows the answer: the canonical spelling is what the API returns
for the repo, and every other spelling redirects to it. So the durable fix is not
to be careful about spelling, it is to **ask once and use the canonical id as the
single key** for the cache, the export command and the provenance record. Then no
caller can create a duplicate, no matter how the id was typed or where it came
from.

Being offline is not an error: an unresolvable id is returned unchanged, so a
pull still works and only loses the normalisation.

Examples:
    >>> canonical_repo_id("") == ""
    True

    >>> local_model_name("google/gemma-4-12B-it")
    'gemma-4-12b-it'

    >>> local_model_name("qwen3:1.7b")
    'qwen3-1.7b'
"""

from __future__ import annotations

import os
from pathlib import Path

# Resolved ids are memoised for the process lifetime: one Hub round trip per
# distinct id, never one per call site.
_CANONICAL_CACHE: dict[str, str] = {}


def canonical_repo_id(repo_id: str) -> str:
    """Return the Hub's canonical spelling of a repo id.

    Asks the Hub once per id. Any failure (offline, gated, unknown, rate limit)
    returns the input unchanged, because normalisation is an optimisation and
    must never block a pull.

    Args:
        repo_id: Repository id as supplied by the caller, any spelling.

    Returns:
        The canonical id when the Hub can be reached, otherwise `repo_id` itself.

    Examples:
        >>> canonical_repo_id("") == ""
        True
    """
    given = (repo_id or "").strip()
    if not given:
        return given
    if given in _CANONICAL_CACHE:
        return _CANONICAL_CACHE[given]

    resolved = given
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(given)
        candidate = getattr(info, "id", None)
        if isinstance(candidate, str) and candidate:
            resolved = candidate
    except Exception:  # noqa: BLE001  (offline, gated, unknown: all non-fatal)
        resolved = given

    _CANONICAL_CACHE[given] = resolved
    return resolved


def hub_cache_dir() -> Path:
    """Root of the Hub download cache used by the export toolchain.

    Mirrors the `HF_HOME` the CLI exports (`$HOME/.cache/hf-export`), so an audit
    looks at the directory the pulls actually fill.
    """
    home = os.environ.get("HF_HOME", "").strip()
    root = Path(home) if home else Path.home() / ".cache" / "hf-export"
    return root / "hub"


def cache_entry_name(repo_id: str) -> str:
    """Directory name the Hub uses for a repo id (`models--<org>--<name>`)."""
    return "models--" + repo_id.replace("/", "--")


def duplicate_cache_entries(repo_id: str) -> list[Path]:
    """Cache directories that hold the same repo id under a different spelling.

    This is the repair half of the fix. Prevention is `canonical_repo_id`; this
    finds the damage a previous pull already did, so it can be reported and
    removed instead of silently doubling every download.

    Args:
        repo_id: Repo id, ideally already canonical.

    Returns:
        Existing cache directories whose name matches the repo id
        case-insensitively but is not the canonical spelling.

    Examples:
        >>> duplicate_cache_entries("") == []
        True
    """
    target = (repo_id or "").strip()
    if not target:
        return []
    canonical = cache_entry_name(target).lower()
    root = hub_cache_dir()
    if not root.is_dir():
        return []

    canonical_exact = cache_entry_name(target)
    found: list[Path] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("models--"):
            continue
        if entry.name.lower() == canonical and entry.name != canonical_exact:
            found.append(entry)
    return found


def local_model_name(arg: str) -> str:
    """Local model directory name for a CLI argument or repo id.

    Derivation is case-insensitive and separator-normalising, so every spelling
    of the same model lands in ONE local directory. Only the Hub cache is
    case-sensitive, which is why normalisation there is the load-bearing part.

    Args:
        arg: A short model name (`qwen3:1.7b`) or a repo id (`org/Name`).

    Returns:
        A lowercase, dash-separated directory name.

    Examples:
        >>> local_model_name("Qwen/Qwen3-1.7B")
        'qwen3-1.7b'

        >>> local_model_name("qwen3:1.7b")
        'qwen3-1.7b'
    """
    if "/" in arg:
        return arg.split("/")[-1].lower().replace("_", "-")
    return arg.lower().replace(":", "-")
