# src/backend/setup/core.py
"""Everything the app needs to run at all, installed automatically:

  1. Python packages from requirements.txt   (only what is missing -- an
     existing torch / onnxruntime is never replaced)
  2. ffmpeg (+ ffprobe on Windows)             (downloaded into bin/tools)
  3. the default separator model              (bin/models/Primary/mdx_net.onnx)

`CoreSetup.ensure_all()` is idempotent and cheap when everything is present.
Run by the launcher before the app starts and by "Repair" in the Setup dialog.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from . import accel
from . import gpu as gpu_mod
from . import paths
from .download import download_file, extract_zip
from .i18n import tr

Report = Callable[[float, str], None]
LogFn = Callable[[str], None]

SEPARATOR_MODEL_URL = ("https://huggingface.co/Politrees/UVR_resources/resolve/"
                       "83719e1e624d07842f914d856722af6f463e88cb/models/MDXNet/Kim_Inst.onnx")
FFMPEG_WIN_URLS = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
)
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"

# Any one of these distributions satisfies the requirement.
ALTERNATIVES = {"onnxruntime-gpu": ("onnxruntime-gpu", "onnxruntime", "onnxruntime-directml")}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
GPU_MARKER = paths.CONFIG_DIR / "gpu_runtime.json"


def parse_requirements(path: Path = paths.REQUIREMENTS) -> List[str]:
    """Distribution names (no version pins, no comments)."""
    names = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"[A-Za-z0-9_.\-]+", line)
        if m:
            names.append(m.group(0))
    return names


def requirement_specs(path: Path = paths.REQUIREMENTS) -> dict:
    """name -> full requirement string (with its version bounds), e.g.
    'audio-separator' -> 'audio-separator>=0.47.0,<0.48.0'."""
    specs = {}
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"[A-Za-z0-9_.\-]+", line)
        if m:
            specs[m.group(0)] = line.replace(" ", "")
    return specs


_CHECK_SCRIPT = (
    "import json,sys\n"
    "from importlib import metadata\n"
    "alts=json.loads(sys.argv[2]); missing=[]\n"
    "for n in json.loads(sys.argv[1]):\n"
    "    for c in alts.get(n,[n]):\n"
    "        try:\n"
    "            metadata.version(c); break\n"
    "        except metadata.PackageNotFoundError:\n"
    "            pass\n"
    "    else:\n"
    "        missing.append(n)\n"
    "print(json.dumps(missing))\n"
)


def missing_packages(python: str, names: Optional[List[str]] = None, alternatives: Optional[dict] = None) -> List[str]:
    """Which requirement distributions are absent from `python`'s environment."""
    names = names if names is not None else parse_requirements()
    out = subprocess.run([python, "-c", _CHECK_SCRIPT, json.dumps(names), json.dumps(alternatives or ALTERNATIVES)],
                         capture_output=True, text=True, creationflags=NO_WINDOW)
    if out.returncode != 0:
        raise RuntimeError(f"could not inspect packages: {out.stderr[-300:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def has_nvidia_gpu() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=8,
                              creationflags=NO_WINDOW).returncode == 0
    except Exception:
        return False


def nvidia_gpu_name() -> str:
    """Name + memory of the first NVIDIA GPU, or '' (no GPU / no driver)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=8, creationflags=NO_WINDOW)
        return out.stdout.strip().splitlines()[0].strip() if out.returncode == 0 and out.stdout.strip() else ""
    except Exception:
        return ""


def resolve_spec(name: str, spec: str, vendor: str, platform: str = sys.platform) -> str:
    """requirements.txt lists the placeholder `onnxruntime-gpu`; swap in the build that fits the hardware:
    CUDA for NVIDIA, DirectML for AMD/Intel on Windows, plain CPU otherwise."""
    if name == "onnxruntime-gpu":
        return spec.replace("onnxruntime-gpu", gpu_mod.onnx_dist(vendor, platform), 1)
    return spec


def required_alternatives(vendor: str, platform: str = sys.platform) -> dict:
    """Which distributions count as 'installed' for the placeholder. With a GPU that has a dedicated
    build only that build counts -- otherwise the CPU package faster-whisper drags in would hide
    the missing GPU build (and an interrupted first setup could never repair itself)."""
    dist = gpu_mod.onnx_dist(vendor, platform)
    return {"onnxruntime-gpu": (dist,)} if dist != "onnxruntime" else dict(ALTERNATIVES)


def onnx_accelerator() -> str:
    """What the running app can really use for ONNX models: CUDA, DirectML or CPU."""
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return "?"
    for key, label in (("CUDAExecutionProvider", "CUDA"), ("DmlExecutionProvider", "DirectML")):
        if key in avail:
            return label
    return "CPU"


def free_disk_gb(path: Path = paths.ROOT) -> float:
    try:
        return shutil.disk_usage(str(path)).free / 1e9
    except OSError:
        return -1.0


def system_info() -> dict:
    """What Settings -> Basics shows: where the app lives and what hardware it found."""
    return {
        "python": sys.version.split()[0],
        "python_path": sys.executable,
        "platform": sys.platform,
        "gpu": gpu_mod.best()["name"],
        "gpu_vendor": gpu_mod.best()["vendor"],
        "accelerator": onnx_accelerator(),
        "free_gb": round(free_disk_gb(), 1),
        "root": str(paths.ROOT),
        "log_dir": str(paths.LOG_DIR),
    }


def run_logged(cmd: List[str], log: LogFn, cwd: Optional[Path] = None, timeout: Optional[int] = None) -> int:
    proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace", creationflags=NO_WINDOW)
    try:
        for line in proc.stdout:                                   # type: ignore[union-attr]
            line = line.rstrip()
            if line:
                log(line)
        return proc.wait(timeout=timeout)
    except Exception:
        proc.kill()
        raise


def pip_install(python: str, packages: List[str], log: LogFn, index_url: Optional[str] = None) -> bool:
    cmd = [python, "-m", "pip", "install", "--disable-pip-version-check"] + packages
    if index_url:
        cmd += ["--index-url", index_url]
    return run_logged(cmd, log) == 0


class CoreSetup:
    def __init__(self, python: str = sys.executable, report: Optional[Report] = None,
                 log: Optional[LogFn] = None, requirements: Path = paths.REQUIREMENTS):
        self.python = python
        self.report = report or (lambda f, m: None)
        self.log = log or (lambda m: None)
        self.requirements = requirements

    # ---- status (no side effects) -------------------------------------------------
    def status(self) -> dict:
        try:
            missing = missing_packages(self.python, parse_requirements(self.requirements), self._alts())
        except Exception as exc:
            missing = [f"(check failed: {exc})"]
        return {
            "packages": {"ok": not missing, "missing": missing},
            "ffmpeg": {"ok": self._ffmpeg_ok()},
            "separator_model": {"ok": paths.SEPARATOR_MODEL.exists()},
        }

    @staticmethod
    def _alts() -> dict:
        return required_alternatives(gpu_mod.best()["vendor"])

    def needs_work(self) -> bool:
        s = self.status()
        return not (s["packages"]["ok"] and s["ffmpeg"]["ok"] and s["separator_model"]["ok"]) \
            or self.gpu_runtime_pending()

    # ---- GPU runtime (CUDA libraries / DirectML) ------------------------------------
    @staticmethod
    def _gpu_fingerprint() -> str:
        vendor = gpu_mod.best()["vendor"]
        return f"{vendor}|{gpu_mod.onnx_dist(vendor, sys.platform)}|{sys.platform}"

    def gpu_runtime_pending(self) -> bool:
        """True when the GPU runtime has not been checked yet for this hardware. A failed attempt
        is remembered too, so a problem that cannot be fixed automatically does not re-run the
        setup window on every start (Settings -> Repair tries again)."""
        if gpu_mod.onnx_dist(gpu_mod.best()["vendor"], sys.platform) == "onnxruntime":
            return False
        try:
            return json.loads(GPU_MARKER.read_text(encoding="utf-8")).get("fingerprint") != self._gpu_fingerprint()
        except Exception:
            return True

    def _write_gpu_marker(self, result: str) -> None:
        try:
            GPU_MARKER.parent.mkdir(parents=True, exist_ok=True)
            GPU_MARKER.write_text(json.dumps({"fingerprint": self._gpu_fingerprint(), "result": result}),
                                  encoding="utf-8")
        except OSError:
            pass

    def ensure_gpu_runtime(self) -> None:
        """Make the installed ONNX Runtime really able to use the GPU. Best effort, never fatal:
        the app falls back to the CPU on its own.
          NVIDIA          : CUDA provider present + every CUDA library it needs can be found
          AMD/Intel (Win) : DirectML build present (another onnxruntime package may have overwritten it)
          AMD/Intel (Lin) : no pip GPU build exists -> CPU (said in the log, nothing to do)"""
        gpu = gpu_mod.best()
        dist = gpu_mod.onnx_dist(gpu["vendor"], sys.platform)
        if dist == "onnxruntime":
            if gpu["vendor"] in ("amd", "intel") and sys.platform.startswith("linux"):
                self.log(tr(f"{gpu['name']}: Für diese Grafikkarte gibt es unter Linux keinen per pip installierbaren "
                            "ONNX-Runtime-GPU-Treiber – die Stem-Trennung läuft auf dem Prozessor.",
                            f"{gpu['name']}: ONNX Runtime has no pip-installable GPU build for this card on Linux - "
                            "stem separation runs on the CPU."))
            return
        self.report(0.9, tr("Prüfe GPU-Beschleunigung ...", "Checking GPU acceleration ..."))
        expected = accel.EXPECTED_PROVIDER[dist]
        info = accel.inspect_ort(self.python)
        if info.get("ok") and expected not in info.get("providers", []):
            self.log(tr(f"{expected} fehlt (ein anderes onnxruntime-Paket hat {dist} überschrieben) – installiere neu",
                        f"{expected} is missing (another onnxruntime package overwrote {dist}) - reinstalling"))
            pip_install(self.python, ["--force-reinstall", "--no-deps", resolve_spec(
                "onnxruntime-gpu", requirement_specs(self.requirements).get("onnxruntime-gpu", "onnxruntime-gpu"),
                gpu["vendor"], sys.platform)], self.log)
            info = accel.inspect_ort(self.python)
        result = "ok" if expected in info.get("providers", []) else "provider-missing"
        if dist == "onnxruntime-gpu" and info.get("missing"):
            pkgs = accel.missing_cuda_packages(info["missing"], accel.cuda_major(info.get("cuda", "")))
            self.log(tr(f"Fehlende CUDA-Bibliotheken: {', '.join(info['missing'])}",
                        f"Missing CUDA libraries: {', '.join(info['missing'])}"))
            result = "cuda-libs-missing"
            if pkgs:
                self.report(0.93, tr("Installiere CUDA-Bibliotheken ...", "Installing CUDA libraries ..."))
                if pip_install(self.python, pkgs, self.log):
                    info = accel.inspect_ort(self.python)
                    result = "ok" if not info.get("missing") and expected in info.get("providers", []) else result
        if result == "ok":
            self.log(tr("GPU-Beschleunigung bereit.", "GPU acceleration ready."))
        else:
            self.log(tr(f"GPU-Beschleunigung nicht verfügbar ({result}); die App läuft auf dem Prozessor.",
                        f"GPU acceleration unavailable ({result}); the app will run on the CPU."))
        self._write_gpu_marker(result)

    @staticmethod
    def _ffmpeg_ok() -> bool:
        name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        return (paths.TOOLS_DIR / name).exists() or shutil.which("ffmpeg") is not None

    # ---- actions ------------------------------------------------------------------
    def ensure_all(self) -> None:
        self.report(0.0, tr("Prüfe Installation ...", "Checking installation ..."))
        self.ensure_packages()
        self.ensure_ffmpeg()
        self.ensure_separator_model()
        try:
            self.ensure_gpu_runtime()
        except Exception as exc:                                    # noqa: BLE001  (optional speed-up)
            self.log(tr(f"GPU-Prüfung übersprungen: {exc}", f"GPU check skipped: {exc}"))
        self.report(1.0, tr("Alles bereit.", "All set."))

    def ensure_packages(self) -> None:
        specs = requirement_specs(self.requirements)
        missing = missing_packages(self.python, list(specs), self._alts())
        if not missing:
            return
        self.log(tr(f"Fehlende Pakete: {', '.join(missing)}", f"Missing packages: {', '.join(missing)}"))
        vendor = gpu_mod.best()["vendor"]
        gpu = vendor == "nvidia"
        self.log(tr(f"Erkannte Grafikkarte: {gpu_mod.best()['name'] or 'keine'} -> {gpu_mod.onnx_dist(vendor)}",
                    f"Detected graphics card: {gpu_mod.best()['name'] or 'none'} -> {gpu_mod.onnx_dist(vendor)}"))
        specs = {n: resolve_spec(n, s, vendor) for n, s in specs.items()}
        torch_pkgs = [specs[m] for m in missing if m in ("torch", "torchaudio")]
        rest = [specs[m] for m in missing if m not in ("torch", "torchaudio")]
        total = max(len(missing), 1)
        done = 0
        if torch_pkgs:
            self.report(0.05, tr("Installiere PyTorch (groß, kann dauern) ...",
                                 "Installing PyTorch (large, this can take a while) ..."))
            ok = False
            if gpu and os.name == "nt":
                self.log(tr("NVIDIA-GPU erkannt: versuche CUDA-Build von PyTorch",
                            "NVIDIA GPU found: trying the CUDA build of PyTorch"))
                ok = pip_install(self.python, torch_pkgs, self.log, TORCH_CUDA_INDEX)
                if not ok:
                    self.log(tr("CUDA-Build nicht verfügbar, nehme Standard-Build",
                                "CUDA build not available, using the standard build"))
            cpu_index = TORCH_CPU_INDEX if (sys.platform.startswith("linux") and not gpu) else None
            if not ok and not pip_install(self.python, torch_pkgs, self.log, cpu_index):
                raise RuntimeError(tr("PyTorch konnte nicht installiert werden (siehe Log).",
                                      "PyTorch could not be installed (see log)."))
            done += len(torch_pkgs)
        for pkg in rest:                                            # one by one: clear progress + clear errors
            self.report(0.05 + 0.55 * (done / total), tr(f"Installiere {pkg} ...", f"Installing {pkg} ..."))
            if not pip_install(self.python, [pkg], self.log):
                raise RuntimeError(tr(f"Paket '{pkg}' konnte nicht installiert werden (siehe Log).",
                                      f"Package '{pkg}' could not be installed (see log)."))
            done += 1
        self._ensure_linux_gui()

    def _ensure_linux_gui(self) -> None:
        """pywebview on Linux needs GTK or Qt. pip can provide Qt, so nobody has to apt-get anything."""
        if not sys.platform.startswith("linux"):
            return
        probe = ("import importlib.util as u,sys;"
                 "sys.exit(0 if (u.find_spec('gi') or u.find_spec('qtpy')) else 1)")
        if subprocess.run([self.python, "-c", probe], creationflags=NO_WINDOW).returncode == 0:
            return
        self.report(0.58, tr("Installiere Fenster-Komponente (Qt) ...", "Installing window component (Qt) ..."))
        if not pip_install(self.python, ["pywebview[qt]>=6.2.1"], self.log):
            self.log(tr("Qt konnte nicht installiert werden; die App öffnet sich dann im Browser.",
                        "Qt could not be installed; the app will open in your browser instead."))

    def ensure_ffmpeg(self) -> None:
        if self._ffmpeg_ok():
            return
        paths.TOOLS_DIR.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            self._ffmpeg_from_pip()
            return
        zip_path = paths.TOOLS_DIR / "ffmpeg_download.zip"
        last: Optional[Exception] = None
        for url in FFMPEG_WIN_URLS:
            try:
                download_file(url, zip_path, lambda f, m: self.report(0.6 + 0.2 * f, m), "ffmpeg", min_bytes=10_000_000)
                break
            except Exception as exc:
                last = exc
                self.log(tr(f"ffmpeg-Quelle fehlgeschlagen: {exc}", f"ffmpeg source failed: {exc}"))
        else:
            raise RuntimeError(tr(f"ffmpeg konnte nicht geladen werden: {last}", f"ffmpeg could not be downloaded: {last}"))
        self.report(0.8, tr("Entpacke ffmpeg ...", "Unpacking ffmpeg ..."))
        import zipfile
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                base = member.rsplit("/", 1)[-1].lower()
                if base in ("ffmpeg.exe", "ffprobe.exe"):
                    with zf.open(member) as src, open(paths.TOOLS_DIR / base, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)
        if not (paths.TOOLS_DIR / "ffmpeg.exe").exists():
            raise RuntimeError(tr("ffmpeg.exe wurde im Download nicht gefunden.", "ffmpeg.exe was not found in the download."))

    def _ffmpeg_from_pip(self) -> None:
        """Linux/macOS: the `imageio-ffmpeg` wheel carries a static ffmpeg for every platform."""
        self.report(0.62, tr("Installiere ffmpeg ...", "Installing ffmpeg ..."))
        if not pip_install(self.python, ["imageio-ffmpeg"], self.log):
            raise RuntimeError(tr("ffmpeg konnte nicht installiert werden. Bitte per Paketmanager installieren "
                                  "(Linux: sudo apt install ffmpeg, macOS: brew install ffmpeg).",
                                  "ffmpeg could not be installed. Please install it with your package manager "
                                  "(Linux: sudo apt install ffmpeg, macOS: brew install ffmpeg)."))
        out = subprocess.run([self.python, "-c", "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"],
                             capture_output=True, text=True, creationflags=NO_WINDOW)
        src = Path(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else None
        if not src or not src.exists():
            raise RuntimeError(tr("ffmpeg wurde nach der Installation nicht gefunden.", "ffmpeg was not found after installation."))
        target = paths.TOOLS_DIR / "ffmpeg"
        shutil.copyfile(src, target)
        target.chmod(0o755)

    def ensure_separator_model(self) -> None:
        if paths.SEPARATOR_MODEL.exists():
            return
        download_file(SEPARATOR_MODEL_URL, paths.SEPARATOR_MODEL,
                      lambda f, m: self.report(0.85 + 0.14 * f, m),
                      tr("Separator-Modell", "Separation model"), min_bytes=10_000_000)
