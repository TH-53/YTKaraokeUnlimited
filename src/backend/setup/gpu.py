# src/backend/setup/gpu.py
"""Which GPU does this computer have, and which ONNX Runtime build can use it? (stdlib only)

  NVIDIA (any OS)            -> onnxruntime-gpu       (CUDA)
  AMD / Intel on Windows     -> onnxruntime-directml  (DirectX 12, works on every modern Radeon/Arc/Iris)
  everything else            -> onnxruntime           (CPU)

The result is cached for a day in config/gpu.json: detection can cost a second (PowerShell), and
it must not slow down every start.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import paths

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CACHE_FILE = paths.CONFIG_DIR / "gpu.json" if hasattr(paths, "CONFIG_DIR") else paths.ROOT / "config" / "gpu.json"
CACHE_SECONDS = 24 * 3600
PCI_VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
VIRTUAL = ("microsoft basic", "remote", "parsec", "virtual", "vmware", "virtualbox", "hyper-v", "displaylink", "indirect")
PRIORITY = {"nvidia": 0, "amd": 1, "apple": 2, "intel": 3}


def vendor_from_name(name: str) -> str:
    n = name.lower()
    if any(v in n for v in VIRTUAL):
        return ""
    if "nvidia" in n or "geforce" in n or "quadro" in n or "rtx" in n:
        return "nvidia"
    if "amd" in n or "radeon" in n or "advanced micro" in n:
        return "amd"
    if "intel" in n:
        return "intel"
    if "apple" in n:
        return "apple"
    return ""


def _run(cmd: List[str], timeout: int = 12) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
        return out.stdout if out.returncode == 0 else ""
    except Exception:
        return ""


def parse_names(text: str) -> List[Dict[str, str]]:
    gpus = []
    for line in text.splitlines():
        line = line.strip()
        vendor = vendor_from_name(line) if line else ""
        if vendor:
            gpus.append({"vendor": vendor, "name": line})
    return gpus


def _detect_uncached() -> List[Dict[str, str]]:
    gpus: List[Dict[str, str]] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        for line in _run([smi, "--query-gpu=name", "--format=csv,noheader"]).splitlines():
            if line.strip():
                gpus.append({"vendor": "nvidia", "name": line.strip()})
    if sys.platform == "win32":
        if not gpus:                                            # skip the slow PowerShell call when NVIDIA is known
            gpus += parse_names(_run(["powershell", "-NoProfile", "-Command",
                                      "(Get-CimInstance Win32_VideoController).Name"]))
    elif sys.platform == "darwin":
        import platform
        if platform.machine() == "arm64":
            gpus.append({"vendor": "apple", "name": "Apple Silicon GPU"})
    else:
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*/device/vendor")):
            try:
                vendor = PCI_VENDORS.get(card.read_text().strip().lower())
            except OSError:
                continue
            if vendor and not any(g["vendor"] == vendor for g in gpus):
                gpus.append({"vendor": vendor, "name": {"nvidia": "NVIDIA GPU", "amd": "AMD Radeon GPU", "intel": "Intel GPU"}[vendor]})
    return gpus


def detect(force: bool = False) -> List[Dict[str, str]]:
    """All usable GPUs, best first. Cached for 24 h."""
    if not force:
        try:
            data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if time.time() - data["time"] < CACHE_SECONDS:
                return data["gpus"]
        except Exception:
            pass
    gpus = sorted(_detect_uncached(), key=lambda g: PRIORITY.get(g["vendor"], 9))
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps({"time": time.time(), "gpus": gpus}), encoding="utf-8")
    except OSError:
        pass
    return gpus


def best(gpus: Optional[List[Dict[str, str]]] = None) -> Dict[str, str]:
    gpus = detect() if gpus is None else gpus
    return gpus[0] if gpus else {"vendor": "", "name": ""}


def onnx_dist(vendor: str, platform: str = sys.platform) -> str:
    """The onnxruntime distribution that can use this GPU vendor on this OS."""
    if vendor == "nvidia":
        return "onnxruntime-gpu"
    if platform == "win32" and vendor in ("amd", "intel"):
        return "onnxruntime-directml"
    return "onnxruntime"
