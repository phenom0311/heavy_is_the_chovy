"""Prefer a complete local HF snapshot, even if refs/main moved to a missing file."""
import os
from pathlib import Path


def cached_snapshot(repo: str, *files: str) -> Path | None:
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    root = hub / ("models--" + repo.replace("/", "--"))
    snapshots = root / "snapshots"
    if not snapshots.is_dir():
        return None
    ref = root / "refs" / "main"
    revision = ref.read_text(encoding="ascii").strip() if ref.is_file() else ""
    candidates = [p for p in snapshots.iterdir() if p.is_dir()]
    candidates.sort(key=lambda p: (p.name == revision, p.stat().st_mtime_ns), reverse=True)
    for folder in candidates:
        if all((folder / f).is_file() and (folder / f).stat().st_size > 0 for f in files):
            return folder
    return None
