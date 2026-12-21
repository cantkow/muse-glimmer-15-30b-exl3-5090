"""Download pinned Hugging Face snapshots for Muse-Glimmer-1.5-30B EXL3 and DFlash2."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .config import Settings

REQUIRED_MODEL_FILES = ("config.json", "tokenizer.json", "model.safetensors.index.json")
DRAFTER_FILES = ("config.json", "model.safetensors")


def _hf_cmd() -> str:
    for cand in ("hf", "huggingface-cli"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("neither `hf` nor `huggingface-cli` found on PATH (pip install -U huggingface_hub)")


def _snapshot_path(s: Settings, repo: str, revision: str) -> Path:
    return s.hf_cache_dir / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def _hf_download(s: Settings, repo: str, revision: str, include: list[str] | None = None) -> Path:
    tool = _hf_cmd()
    env = os.environ.copy()
    env["HF_HOME"] = str(s.hf_cache_dir)
    cmd = [tool, "download", repo, "--revision", revision]
    if include:
        cmd.extend(include)
    subprocess.run(cmd, env=env, check=True, text=True, capture_output=False)
    snap = _snapshot_path(s, repo, revision)
    if not snap.is_dir():
        raise RuntimeError(f"expected Hugging Face snapshot at {snap} after download")
    return snap


def ensure_drafter(s: Settings, *, download: bool = True) -> Path | None:
    if not s.effective_drafts:
        return None
    if s.drafter_dir:
        p = s.path(s.drafter_dir)
        for name in DRAFTER_FILES:
            if not (p / name).is_file():
                raise RuntimeError(f"drafter_dir missing {name}: {p}")
        return p

    snap = _snapshot_path(s, s.drafter_repo, s.drafter_revision)
    if not all((snap / name).is_file() for name in DRAFTER_FILES):
        if not download:
            raise RuntimeError(f"drafter snapshot missing at {snap}; run `python3 -m cuda download`")
        snap = _hf_download(s, s.drafter_repo, s.drafter_revision)
    return snap


def ensure_staged(s: Settings, *, download: bool = True) -> Path:
    ensure_drafter(s, download=download)
    if s.model_dir:
        p = s.path(s.model_dir)
        for name in REQUIRED_MODEL_FILES:
            if not (p / name).is_file():
                raise RuntimeError(f"model_dir missing {name}: {p}")
        return p

    snap = _snapshot_path(s, s.repo, s.revision)
    if not all((snap / name).is_file() for name in REQUIRED_MODEL_FILES):
        if not download:
            raise RuntimeError(f"target snapshot missing at {snap}; run `python3 -m cuda download`")
        snap = _hf_download(s, s.repo, s.revision)
    return snap
