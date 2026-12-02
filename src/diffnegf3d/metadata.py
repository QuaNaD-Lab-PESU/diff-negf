"""Experiment metadata capture (git commit, environment, platform)."""

from __future__ import annotations

import datetime as _dt
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def _git(*args: str, cwd: Path) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover - git absent
        return "unavailable"


def collect(repo_root: Path | None = None, **extra: Any) -> dict[str, Any]:
    """Return a JSON-serialisable metadata dictionary for an experiment run."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    import numpy
    import scipy

    try:
        import torch

        torch_v = torch.__version__
        cuda = bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover
        torch_v, cuda = "not installed", False
    status = _git("status", "--porcelain", cwd=root)
    meta = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git("rev-parse", "HEAD", cwd=root),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD", cwd=root),
        "git_dirty": bool(status) if status != "unavailable" else None,
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "torch": torch_v,
        "cuda_available": cuda,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "command": " ".join(sys.argv),
    }
    meta.update(extra)
    return meta
