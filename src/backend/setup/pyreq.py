# src/backend/setup/pyreq.py
"""Helpers shared by the add-on installers that bring in third-party projects (SOFA-like tools).

Two problems come up every time we install somebody else's research code:

  1. Its requirements.txt pins or drags in packages we must never touch (torch, onnxruntime-gpu ...).
     `filter_requirements` keeps only what is missing and safe; `install_missing` installs those.
  2. Its requirements.txt is incomplete or out of date. `run_with_repair` runs the self-test, and when
     it dies with "No module named 'x'" installs exactly that package and tries again.
"""
import re
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from .core import missing_packages, pip_install
from .i18n import tr

#: Distributions that the app owns. Never installed or replaced by an add-on.
PROTECTED = {
    "torch", "torchaudio", "torchvision", "torchcodec", "numpy", "scipy", "librosa", "soundfile",
    "onnxruntime", "onnxruntime-gpu", "onnxruntime-directml", "onnxruntime-silicon",
}
#: Big, GPU-server or UI packages that research repos list but inference never needs.
SKIP = {
    "vllm", "tensorrt", "tensorrt-llm", "tensorrt_llm", "tritonclient", "triton", "deepspeed", "flash-attn",
    "flash_attn", "xformers", "bitsandbytes", "gradio", "modelscope", "pytest", "black", "flake8",
    "tensorboard", "tensorboardx", "wandb", "lightning", "pytorch-lightning", "pytorch_lightning",
}
#: import name -> pip distribution, where they differ
IMPORT_TO_DIST = {
    "yaml": "PyYAML", "cv2": "opencv-python-headless", "sklearn": "scikit-learn", "PIL": "Pillow",
    "textgrid": "TextGrid", "google": "protobuf", "bs4": "beautifulsoup4", "dateutil": "python-dateutil",
}
#: any one of these satisfies the requirement named by the key
ALTERNATIVES = {
    "onnxruntime": ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml"),
    "onnxruntime-gpu": ("onnxruntime-gpu", "onnxruntime", "onnxruntime-directml"),
}
_MODULE_MISSING = re.compile(r"No module named ['\"]([A-Za-z0-9_.\-]+)['\"]")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def filter_requirements(text: str, extra: Sequence[str] = ()) -> List[str]:
    """Distribution names (no pins) from a requirements file, minus protected / skipped ones. Lines that
    are options (-r, -e, --index-url ...), URLs or have an environment marker that excludes this
    platform are dropped."""
    names: List[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "git+", "http")) or "@" in line.split(";")[0]:
            continue
        m = re.match(r"[A-Za-z0-9_.\-]+", line)
        if not m:
            continue
        if ";" in line and not _marker_applies(line.split(";", 1)[1]):
            continue
        name = m.group(0)
        if _norm(name) in {_norm(p) for p in PROTECTED | SKIP}:
            continue
        if name not in names:
            names.append(name)
    for e in extra:
        if e not in names:
            names.append(e)
    return names


def _marker_applies(marker: str) -> bool:
    """Very small subset of PEP 508 markers: only `sys_platform` / `platform_system` comparisons matter
    for the projects we install; anything else counts as applicable."""
    import platform
    import sys
    env = {"sys_platform": sys.platform, "platform_system": platform.system(),
           "python_version": "%d.%d" % sys.version_info[:2]}
    m = re.search(r"(sys_platform|platform_system)\s*(==|!=)\s*['\"]([^'\"]+)['\"]", marker)
    if not m:
        return True
    equal = env[m.group(1)].lower() == m.group(3).lower()
    return equal if m.group(2) == "==" else not equal


def install_missing(ctx, names: Iterable[str], span: Tuple[float, float] = (0.1, 0.25)) -> List[str]:
    """pip-install whatever of `names` is absent from ctx.python's environment; returns what was installed."""
    names = list(names)
    missing = missing_packages(ctx.python, names, ALTERNATIVES) if names else []
    lo, hi = span
    for i, pkg in enumerate(missing):
        ctx.report(lo + (hi - lo) * (i / max(len(missing), 1)), tr(f"Installiere {pkg} ...", f"Installing {pkg} ..."))
        if not pip_install(ctx.python, [pkg], ctx.log):
            raise RuntimeError(tr(f"Paket '{pkg}' konnte nicht installiert werden (siehe Log).",
                                  f"Package '{pkg}' could not be installed (see log)."))
    return missing


def missing_module(lines: Sequence[str]) -> Optional[str]:
    """The pip distribution to install for the last 'No module named x' in `lines`, if any."""
    for line in reversed(list(lines)):
        m = _MODULE_MISSING.search(line)
        if m:
            root = m.group(1).split(".")[0]
            return IMPORT_TO_DIST.get(root, root.replace("_", "-"))
    return None


def run_with_repair(ctx, run_once: Callable[[], Tuple[bool, List[str]]], rounds: int = 8,
                    span: Tuple[float, float] = (0.9, 0.97)) -> Tuple[bool, List[str]]:
    """Run `run_once() -> (ok, output lines)`. While it fails because a module is missing, install that
    module and run again (each package at most once). Returns the last result."""
    tried: List[str] = []
    ok, lines = run_once()
    while not ok and len(tried) < rounds:
        dist = missing_module(lines)
        if not dist or _norm(dist) in {_norm(t) for t in tried}:
            break
        if _norm(dist) in {_norm(p) for p in PROTECTED}:
            ctx.log(f"self-test needs protected package {dist}; not touching it")
            break
        tried.append(dist)
        ctx.report(span[0] + (span[1] - span[0]) * len(tried) / rounds,
                   tr(f"Installiere fehlendes Paket {dist} ...", f"Installing missing package {dist} ..."))
        if not pip_install(ctx.python, [dist], ctx.log):
            break
        ok, lines = run_once()
    return ok, lines
