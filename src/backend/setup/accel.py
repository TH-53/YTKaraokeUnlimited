# src/backend/setup/accel.py
"""GPU runtime plumbing for ONNX Runtime (stdlib only, safe to import from the launcher).

Why this exists: `onnxruntime-gpu` ships only the CUDA *provider*; the CUDA libraries it links
against (cuBLAS, cuDNN, cuRAND, ...) must be loadable too. PyTorch's wheels bring most of them
but not all (e.g. libcurand), so ONNX Runtime silently fell back to the CPU. Two parts:

  * setup time   - inspect_ort() asks the target Python what ONNX Runtime can really load,
                   missing_cuda_packages() maps missing libraries to pip packages;
  * runtime      - preload_cuda_libs() loads the pip-installed NVIDIA libraries before the
                   first ONNX session is opened, so no LD_LIBRARY_PATH tweaking is needed.

AMD / Intel on Windows use onnxruntime-directml (nothing to install beyond the wheel).
AMD / Intel on Linux have no pip-installable ONNX Runtime GPU build: they run on the CPU.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

EXPECTED_PROVIDER = {
    "onnxruntime-gpu": "CUDAExecutionProvider",
    "onnxruntime-directml": "DmlExecutionProvider",
}

# soname stem -> pip package stem. Loaded in this order (dependencies first).
CUDA_LIBS = (
    ("libcudart", "cuda-runtime"),
    ("libnvJitLink", "nvjitlink"),
    ("libnvrtc", "cuda-nvrtc"),
    ("libcublasLt", "cublas"),
    ("libcublas", "cublas"),
    ("libcufft", "cufft"),
    ("libcurand", "curand"),
    ("libcusparse", "cusparse"),
    ("libcusolver", "cusolver"),
    ("libcudnn", "cudnn"),
)
_LIB_RE = re.compile(r"^(lib[A-Za-z]+?(?:Lt|Link)?)\.so(?:\.\d+)*$")

# Runs inside the *target* Python (it may be a different interpreter than the launcher's).
_INSPECT_SCRIPT = r'''
import json, os, re, subprocess, sys
out = {"ok": False, "providers": [], "version": "", "cuda": "", "missing": [], "present": []}
try:
    import onnxruntime as ort
    out.update(ok=True, providers=ort.get_available_providers(), version=ort.__version__)
    try:
        from onnxruntime.capi import build_and_package_info as b
        out["cuda"] = str(getattr(b, "cuda_version", "") or "")
    except Exception:
        pass
    lib = os.path.join(os.path.dirname(ort.__file__), "capi", "libonnxruntime_providers_cuda.so")
    if sys.platform.startswith("linux") and os.path.exists(lib):
        try:
            text = subprocess.run(["ldd", lib], capture_output=True, text=True, timeout=30).stdout
            names = re.findall(r"^\s*(\S+)\s+=>\s+not found", text, re.M)
        except Exception:
            names = []
        have = set()
        try:
            import importlib.util as u
            spec = u.find_spec("nvidia")
            for root in (list(spec.submodule_search_locations or []) if spec else []):
                for dp, dn, fn in os.walk(root):
                    if os.path.basename(dp) == "lib":
                        have.update(f for f in fn if ".so" in f)
        except Exception:
            pass
        out["missing"] = [n for n in names if n not in have]
        out["present"] = [n for n in names if n in have]      # fixable by preload_cuda_libs()
except Exception as exc:
    out["error"] = str(exc)[-300:]
print("@@" + json.dumps(out))
'''


def inspect_ort(python: str) -> Dict:
    """What ONNX Runtime in `python` offers: providers, CUDA major build, missing CUDA libraries."""
    try:
        res = subprocess.run([python, "-c", _INSPECT_SCRIPT], capture_output=True, text=True,
                             timeout=90, creationflags=NO_WINDOW)
        line = [ln for ln in res.stdout.splitlines() if ln.startswith("@@")][-1]
        return json.loads(line[2:])
    except Exception as exc:                                          # noqa: BLE001
        return {"ok": False, "providers": [], "version": "", "cuda": "", "missing": [],
                "present": [], "error": str(exc)[-300:]}


def cuda_major(cuda_version: str) -> str:
    m = re.match(r"\s*(\d+)", cuda_version or "")
    return m.group(1) if m else ""


def missing_cuda_packages(sonames: Iterable[str], major: str) -> List[str]:
    """pip packages that provide the given missing libraries for a CUDA `major` build.
    CUDA 13 wheels are named nvidia-<lib> (cuDNN: nvidia-cudnn-cu13); CUDA 11/12 use an -cuNN suffix."""
    if major not in ("11", "12", "13"):
        return []
    stems = dict(CUDA_LIBS)
    pkgs: List[str] = []
    for name in sonames:
        m = _LIB_RE.match(name)
        stem = stems.get(m.group(1)) if m else None
        if not stem:
            continue
        pkg = f"nvidia-{stem}" + (f"-cu{major}" if (major != "13" or stem == "cudnn") else "")
        if pkg not in pkgs:
            pkgs.append(pkg)
    return pkgs


# ------------------------------------------------------------------ runtime (in-process)
def nvidia_dirs(kind: str) -> List[Path]:
    """Directories named `kind` ('lib' or 'bin') inside the pip-installed `nvidia` namespace."""
    import importlib.util
    try:
        spec = importlib.util.find_spec("nvidia")
    except Exception:
        return []
    roots = list(getattr(spec, "submodule_search_locations", None) or [])
    found: List[Path] = []
    for root in roots:
        for dirpath, _dirs, _files in os.walk(root):
            if os.path.basename(dirpath) == kind:
                found.append(Path(dirpath))
    return found


def preload_cuda_libs() -> List[str]:
    """Make pip-installed NVIDIA libraries visible to ONNX Runtime's CUDA provider.
    Linux: dlopen them with RTLD_GLOBAL (so the provider's DT_NEEDED entries resolve to them).
    Windows: add their bin folders to the DLL search path. Never raises; returns what it loaded."""
    loaded: List[str] = []
    try:
        if sys.platform == "win32":
            for d in nvidia_dirs("bin"):
                try:
                    os.add_dll_directory(str(d))
                    loaded.append(str(d))
                except OSError:
                    pass
            return loaded
        if not sys.platform.startswith("linux"):
            return loaded
        import ctypes
        files: List[Path] = []
        for d in nvidia_dirs("lib"):
            files += [p for p in d.iterdir() if _LIB_RE.match(p.name)]
        for stem, _pkg in CUDA_LIBS:
            for p in sorted(files):
                m = _LIB_RE.match(p.name)
                if m and m.group(1) == stem:
                    try:
                        ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                        loaded.append(p.name)
                    except OSError:
                        pass
    except Exception:                                                 # noqa: BLE001
        pass
    return loaded
