# src/backend/setup/hf_models.py
"""Downloadable model snapshots from Hugging Face (flat repos such as the
CTranslate2 Whisper conversions that faster-whisper loads from a local folder).

The file list comes from the public Hugging Face API, sizes are verified after
download, and the component only counts as installed once the required files
are present."""
import json
import shutil
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

from .components import Component, InstallContext
from .download import UA, download_file

HF_BASE = "https://huggingface.co/"
SKIP = {".gitattributes", "README.md"}


def list_repo_files(repo: str, hf_base: str = HF_BASE) -> List[Tuple[str, int]]:
    req = urllib.request.Request(f"{hf_base}api/models/{repo}/tree/main", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    return [(e["path"], int(e.get("size") or (e.get("lfs") or {}).get("size") or 0))
            for e in entries if e.get("type") == "file" and e["path"] not in SKIP]


def list_repo_files_recursive(repo: str, hf_base: str = HF_BASE) -> List[Tuple[str, int]]:
    """Like list_repo_files, but includes files in sub-folders (path is relative to the repo root)."""
    req = urllib.request.Request(f"{hf_base}api/models/{repo}/tree/main?recursive=true", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    return [(e["path"], int(e.get("size") or (e.get("lfs") or {}).get("size") or 0))
            for e in entries if e.get("type") == "file" and e["path"].split("/")[-1] not in SKIP]


def download_repo_snapshot(ctx: InstallContext, repo: str, target: Path, lo: float, hi: float,
                           hf_base: str = HF_BASE) -> List[str]:
    """Download every file of a Hugging Face repo into `target`, reporting progress in [lo, hi].
    Each file's size is checked against what the Hub API announced. Returns the relative paths."""
    files = list_repo_files_recursive(repo, hf_base)
    if not files:
        raise RuntimeError(f"Repository {repo} is empty or not reachable.")
    target.mkdir(parents=True, exist_ok=True)
    total = max(sum(s for _, s in files), 1)
    done = 0
    for name, size in files:
        base, span = done / total, size / total
        dest = target / name
        download_file(f"{hf_base}{repo}/resolve/main/{name}", dest,
                      lambda f, m, b=base, s=span: ctx.report(lo + (hi - lo) * (b + s * f), m), name, min_bytes=1, retries=6)
        if size and dest.stat().st_size != size:
            raise RuntimeError(f"{name}: size mismatch ({dest.stat().st_size} instead of {size} bytes).")
        done += size
        ctx.log(f"{name} ok")
    return [n for n, _ in files]


class HFSnapshotComponent(Component):
    """A model repository downloaded into components/<id>/model."""

    def __init__(self, id: str, title: str, description: str, repo: str, size_label: str,
                 license_note: str = "", required: Tuple[str, ...] = ("model.bin", "config.json"),
                 hf_base: str = HF_BASE):
        self.id, self.title, self.description = id, title, description
        self.repo, self.size_label, self.license_note = repo, size_label, license_note
        self.required, self.hf_base = required, hf_base

    @property
    def model_dir(self) -> Path:
        return self.dir / "model"

    def verify(self, runtime: dict) -> bool:
        d = Path(runtime.get("model_path", ""))
        return d.is_dir() and all((d / name).exists() for name in self.required)

    def install(self, ctx: InstallContext) -> dict:
        ctx.report(0.01, "Lese Dateiliste ...")
        files = list_repo_files(self.repo, self.hf_base)
        names = {n for n, _ in files}
        missing = [r for r in self.required if r not in names]
        if missing:
            raise RuntimeError(f"Im Repository {self.repo} fehlen: {', '.join(missing)}")
        shutil.rmtree(self.dir, ignore_errors=True)
        self.model_dir.mkdir(parents=True)
        total = max(sum(s for _, s in files), 1)
        done = 0
        for name, size in files:
            base = done / total
            span = size / total
            target = self.model_dir / name
            download_file(f"{self.hf_base}{self.repo}/resolve/main/{name}", target,
                          lambda f, m, b=base, s=span: ctx.report(0.02 + 0.97 * (b + s * f), m), name, min_bytes=1)
            if size and target.stat().st_size != size:
                raise RuntimeError(f"{name}: Größe stimmt nicht ({target.stat().st_size} statt {size} Bytes).")
            done += size
            ctx.log(f"{name} ok")
        ctx.report(1.0, "Fertig")
        return {"model_path": str(self.model_dir), "repo": self.repo}
