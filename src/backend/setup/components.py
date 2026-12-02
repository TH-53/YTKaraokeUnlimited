# src/backend/setup/components.py
"""Optional add-ons, installed with one click from the Setup dialog.

A component knows how to install itself (download, dependencies, self-test)
and then records a small "runtime" dict (paths it needs). Engines read that
dict via `manager.runtime("sofa")` -- no environment variables, no manual
configuration. A component only counts as installed after its self-test passed.
"""
import json
import logging
import os
import shutil
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import paths
from .i18n import tr

logger = logging.getLogger(__name__)


def console_python() -> str:
    """Interpreter for helper subprocesses (python.exe even when we run under pythonw.exe)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


@dataclass
class InstallContext:
    report: Callable[[float, str], None]
    log: Callable[[str], None]
    python: str = field(default_factory=console_python)


class Component(ABC):
    id = ""
    title = ""
    description = ""
    size_label = ""
    license_note = ""
    available = True
    unavailable_reason = ""

    @property
    def dir(self) -> Path:
        return paths.COMPONENTS_DIR / self.id

    @abstractmethod
    def install(self, ctx: InstallContext) -> dict:
        """Do everything incl. self-test. Return the runtime dict to persist. Raise on failure."""

    def verify(self, runtime: dict) -> bool:
        """Cheap check that a recorded install is still intact."""
        return all(Path(p).exists() for k, p in runtime.items() if k.endswith("_path"))

    def detect(self) -> Optional[dict]:
        """A runtime dict if this component is already present without our manifest (e.g. a
        package that older versions installed as a core requirement), else None."""
        return None

    def uninstall(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


class UnavailableComponent(Component):
    """Listed so users see it exists, but cannot be installed (yet)."""
    available = False

    def __init__(self, id, title, description, reason, size_label=""):
        self.id, self.title, self.description = id, title, description
        self.unavailable_reason, self.size_label = reason, size_label

    def install(self, ctx):                                     # pragma: no cover
        raise RuntimeError(self.unavailable_reason)


class PipPackagesComponent(Component):
    """One or more Python packages installed into the app's own environment with pip.

    Counts as installed when every distribution is importable-by-metadata, no matter who
    installed it. Used for heavy, optional libraries that most people never need."""

    def __init__(self, id: str, title: str, description: str, packages: List[str],
                 size_label: str = "", license_note: str = ""):
        self.id, self.title, self.description = id, title, description
        self.packages, self.size_label, self.license_note = packages, size_label, license_note

    @staticmethod
    def _dist_name(spec: str) -> str:
        import re
        return re.match(r"[A-Za-z0-9_.\-]+", spec).group(0)

    def _present(self) -> bool:
        from importlib import metadata
        try:
            for spec in self.packages:
                metadata.version(self._dist_name(spec))
            return True
        except metadata.PackageNotFoundError:
            return False

    def detect(self) -> Optional[dict]:
        return {"packages": list(self.packages)} if self._present() else None

    def verify(self, runtime: dict) -> bool:
        return self._present()

    def install(self, ctx: InstallContext) -> dict:
        from .core import pip_install
        for i, spec in enumerate(self.packages):
            ctx.report(0.05 + 0.9 * i / len(self.packages),
                       tr(f"Installiere {self._dist_name(spec)} ...", f"Installing {self._dist_name(spec)} ..."))
            if not pip_install(ctx.python, [spec], ctx.log):
                raise RuntimeError(tr(f"Paket '{spec}' konnte nicht installiert werden (siehe Log).",
                                      f"Package '{spec}' could not be installed (see log)."))
        import importlib
        importlib.invalidate_caches()                      # make the new package importable without a restart
        if not self._present():
            raise RuntimeError(tr("Installation lief durch, aber das Paket wird nicht gefunden.",
                                  "Installation finished, but the package cannot be found."))
        ctx.report(1.0, tr("Fertig", "Done"))
        return {"packages": list(self.packages)}

    def uninstall(self) -> None:
        import subprocess
        names = [self._dist_name(p) for p in self.packages]
        subprocess.run([console_python(), "-m", "pip", "uninstall", "-y", *names],
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        import importlib
        importlib.invalidate_caches()


@dataclass
class Job:
    state: str = "idle"          # idle | installing | failed | done
    fraction: float = 0.0
    message: str = ""
    log: List[str] = field(default_factory=list)
    error: str = ""


class ComponentManager:
    def __init__(self, components: List[Component], manifest: Path = paths.COMPONENTS_FILE):
        self.components: Dict[str, Component] = {c.id: c for c in components}
        self.manifest = Path(manifest)
        self._lock = threading.RLock()
        self._jobs: Dict[str, Job] = {}

    # ---- persistence ----------------------------------------------------------------
    def _read(self) -> dict:
        try:
            return json.loads(self.manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write(self, data: dict) -> None:
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.manifest)

    # ---- queries --------------------------------------------------------------------
    def runtime(self, cid: str) -> Optional[dict]:
        """Runtime dict of an installed, intact component, else None."""
        comp = self.components.get(cid)
        if comp is None:
            return None
        data = self._read()
        rec = data.get(cid)
        if rec and comp.verify(rec):
            return rec
        moved = self._relocate(rec) if rec else None
        if moved and comp.verify(moved):
            # The project folder was moved or copied: the manifest still pointed at the old place.
            with self._lock:
                data = self._read()
                data[cid] = moved
                self._write(data)
            return moved
        return comp.detect()

    _ROOT_MARKERS = ("components", ".venv", "venv", "bin", "runtime")

    @classmethod
    def _relocate(cls, rec: dict) -> Optional[dict]:
        """Copy of a runtime record with absolute paths that no longer exist re-based onto this
        project root (e.g. E:/old/YTK/components/sofa/... -> <root>/components/sofa/...)."""
        out, changed = dict(rec), False
        for key, value in rec.items():
            if not isinstance(value, str) or not (key.endswith("_path") or key == "python"):
                continue
            old = Path(value)
            if not old.is_absolute() or old.exists():
                continue
            parts = old.parts
            idx = next((i for i, part in enumerate(parts) if part.lower() in cls._ROOT_MARKERS), None)
            candidate = paths.ROOT.joinpath(*parts[idx:]) if idx is not None else None
            if candidate is not None and candidate.exists():
                out[key], changed = str(candidate), True
            elif key == "python":
                out[key], changed = sys.executable, True          # the interpreter running the app
            else:
                return None
        return out if changed else None

    def status(self) -> List[dict]:
        out = []
        with self._lock:
            for comp in self.components.values():
                job = self._jobs.get(comp.id, Job())
                installed = self.runtime(comp.id) is not None
                state = ("unavailable" if not comp.available else
                         "installing" if job.state == "installing" else
                         "installed" if installed else
                         "failed" if job.state == "failed" else "not_installed")
                out.append({
                    "id": comp.id, "title": comp.title, "description": comp.description,
                    "size": comp.size_label, "license": comp.license_note, "state": state,
                    "reason": comp.unavailable_reason if not comp.available else "",
                    "fraction": round(job.fraction, 3), "message": job.message,
                    "error": job.error, "log": job.log[-12:],
                })
        return out

    def busy(self) -> bool:
        with self._lock:
            return any(j.state == "installing" for j in self._jobs.values())

    # ---- actions --------------------------------------------------------------------
    def install(self, cid: str, background: bool = True) -> bool:
        comp = self.components.get(cid)
        if comp is None or not comp.available:
            return False
        with self._lock:
            if self.busy():
                return False
            self._jobs[cid] = Job(state="installing", message=tr("Starte ...", "Starting ..."))
        if background:
            threading.Thread(target=self._run, args=(comp,), daemon=True, name=f"install-{cid}").start()
        else:
            self._run(comp)
        return True

    def _run(self, comp: Component) -> None:
        job = self._jobs[comp.id]

        def report(fraction: float, message: str) -> None:
            job.fraction, job.message = max(0.0, min(1.0, fraction)), message

        def log(line: str) -> None:
            job.log.append(line)
            logger.info(f"[{comp.id}] {line}")

        try:
            runtime = comp.install(InstallContext(report=report, log=log))
            data = self._read()
            data[comp.id] = {**runtime, "installed_at": int(time.time())}
            self._write(data)
            job.state, job.fraction, job.message = "done", 1.0, tr("Installiert", "Installed")
        except Exception as exc:
            logger.exception(f"component {comp.id} failed")
            job.state, job.error = "failed", str(exc)
            job.message = tr("Fehlgeschlagen", "Failed")
            shutil.rmtree(comp.dir, ignore_errors=True)         # no half-installed leftovers

    def remove(self, cid: str) -> bool:
        comp = self.components.get(cid)
        if comp is None or self.busy():
            return False
        comp.uninstall()
        data = self._read()
        data.pop(cid, None)
        self._write(data)
        with self._lock:
            self._jobs.pop(cid, None)
        return True


_manager: Optional[ComponentManager] = None


def get_manager() -> ComponentManager:
    global _manager
    if _manager is None:
        from .firered import FireRedComponent
        from .hf_models import HFSnapshotComponent
        from .hubertfa import HubertFAComponent
        from .sofa import SofaComponent
        _manager = ComponentManager([
            PipPackagesComponent(
                "audio-separator", tr("Weitere Stimmtrennungs-Modelle", "More vocal-separation models"),
                tr("Schaltet im Qualitäts-Menü zusätzliche Trennmodelle und Presets frei (z. B. Karaoke- und "
                   "Instrumental-Ensembles). Die Modelle selbst lädt die App beim ersten Benutzen.",
                   "Unlocks extra separation models and presets (e.g. karaoke and instrumental ensembles). "
                   "The models themselves are downloaded the first time you use them."),
                ["audio-separator>=0.47.0,<0.48.0"], tr("ca. 300 MB", "approx. 300 MB"), "MIT"),
            SofaComponent(),
            HFSnapshotComponent(
                "whisper-large-v3-turbo", tr("Whisper large-v3 turbo (Transkription)", "Whisper large-v3 turbo (transcription)"),
                tr("Sehr genaue Transkription bei moderatem Tempo; empfohlen für die Prüfung der Lyrics gegen das Audio.",
                   "Very accurate transcription at moderate speed; recommended for checking lyrics against the audio."),
                "deepdml/faster-whisper-large-v3-turbo-ct2", tr("ca. 1,6 GB", "approx. 1.6 GB"), "MIT"),
            HFSnapshotComponent(
                "whisper-large-v3", tr("Whisper large-v3 (genaueste Transkription)", "Whisper large-v3 (most accurate transcription)"),
                tr("Größtes Whisper-Modell: beste Erkennung bei schwierigem Gesang, braucht viel GPU-Speicher.",
                   "Largest Whisper model: best recognition for difficult vocals, needs a lot of GPU memory."),
                "Systran/faster-whisper-large-v3", tr("ca. 3 GB", "approx. 3 GB"), "MIT"),
            HFSnapshotComponent(
                "whisper-distil-large-v3", tr("Distil-Whisper large-v3 (schnell, nur Englisch)", "Distil-Whisper large-v3 (fast, English only)"),
                tr("Fast so genau wie large-v3, aber deutlich schneller. Nur für englische Songs.",
                   "Nearly as accurate as large-v3 but much faster. English songs only."),
                "Systran/faster-distil-whisper-large-v3", tr("ca. 1,5 GB", "approx. 1.5 GB"), "MIT"),
            HubertFAComponent(),
            FireRedComponent(),
        ])
    return _manager
