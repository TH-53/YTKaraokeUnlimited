# src/backend/cleanup.py
"""Automatic cleanup of content/generated/_raw_temp.

`_raw_temp` only ever holds the raw yt-dlp downloads that the pipeline copies/separates into the
real song folders, so its contents are disposable once no job is using them. Rules that keep this
safe:

  * only the *contents* of <generated>/_raw_temp are touched, never the folder itself, never
    anything outside it, never a finished song folder;
  * symbolic links are unlinked, not followed;
  * every filesystem error (missing dir, permission denied, file locked on Windows) is caught,
    counted and logged -- cleanup never raises into the pipeline;
  * `JobGate` makes sure a run never deletes a download that another running job still needs:
    cleanup after a job only happens when that job was the last one running, and a new job
    cannot start while a cleanup is in progress.
"""
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import applog

RAW_TEMP_NAME = "_raw_temp"
MAX_LISTED_PATHS = 12


@dataclass
class CleanupResult:
    existed: bool = True
    files: int = 0
    dirs: int = 0
    bytes: int = 0
    skipped: int = 0                              # too young (min_age_s) or locked
    errors: List[str] = field(default_factory=list)
    paths: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {"existed": self.existed, "files": self.files, "dirs": self.dirs, "bytes": self.bytes,
                "skipped": self.skipped, "errors": self.errors[:5], "paths": self.paths}


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


class RawTempCleaner:
    def __init__(self, generated_dir: Path, clock: Callable[[], float] = time.time):
        self.generated_dir = Path(generated_dir)
        self.raw_dir = self.generated_dir / RAW_TEMP_NAME
        self._clock = clock
        self.last_result: Optional[CleanupResult] = None

    # -- safety ---------------------------------------------------------------
    def _is_safe_target(self) -> bool:
        """The folder must be exactly <generated>/_raw_temp and a real directory (not a link to
        somewhere else), otherwise nothing is touched."""
        try:
            if self.raw_dir.is_symlink() or self.raw_dir.name != RAW_TEMP_NAME:
                return False
            return self.raw_dir.resolve().parent == self.generated_dir.resolve()
        except OSError:
            return False

    # -- main entry -------------------------------------------------------------
    def run(self, reason: str = "manual", min_age_s: float = 0.0) -> CleanupResult:
        """Delete everything inside _raw_temp that is at least `min_age_s` old. Never raises."""
        result = CleanupResult()
        try:
            if not self.raw_dir.exists():
                result.existed = False
                applog.debug("cleanup", "_raw_temp does not exist yet; nothing to clean (%s)", reason)
                self.last_result = result
                return result
            if not self._is_safe_target():
                result.errors.append("refusing to clean: _raw_temp is not a plain folder inside generated/")
                applog.warn("cleanup", "Refusing to clean %s (%s): not a plain folder inside generated/",
                            self.raw_dir, reason)
                self.last_result = result
                return result
            self._clean_dir(self.raw_dir, result, min_age_s, is_root=True)
        except Exception as exc:                                # defensive: cleanup must never break callers
            result.errors.append(f"{type(exc).__name__}: {exc}")
        self._report(result, reason)
        self.last_result = result
        return result

    def _clean_dir(self, directory: Path, result: CleanupResult, min_age_s: float, is_root: bool) -> bool:
        """Returns True when the directory ended up empty (so the parent may remove it)."""
        try:
            entries = list(os.scandir(directory))
        except OSError as exc:
            result.errors.append(f"{directory.name}: {exc.strerror or exc}")
            return False
        remaining = 0
        now = self._clock()
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_symlink():                          # unlink the link, never follow it
                    os.unlink(entry.path)
                    result.files += 1
                    self._note(result, path)
                elif entry.is_dir(follow_symlinks=False):
                    if self._clean_dir(path, result, min_age_s, is_root=False):
                        os.rmdir(entry.path)
                        result.dirs += 1
                        self._note(result, path)
                    else:
                        remaining += 1
                else:
                    st = entry.stat(follow_symlinks=False)
                    if min_age_s > 0 and now - st.st_mtime < min_age_s:
                        result.skipped += 1
                        remaining += 1
                        continue
                    os.unlink(entry.path)
                    result.files += 1
                    result.bytes += st.st_size
                    self._note(result, path)
            except FileNotFoundError:
                continue                                        # another process got there first
            except OSError as exc:
                remaining += 1
                result.skipped += 1
                result.errors.append(f"{path.name}: {exc.strerror or exc}")
        return remaining == 0 and not is_root

    def _note(self, result: CleanupResult, path: Path) -> None:
        if len(result.paths) < MAX_LISTED_PATHS:
            try:
                result.paths.append(str(path.relative_to(self.raw_dir)))
            except ValueError:
                result.paths.append(path.name)

    @staticmethod
    def _report(result: CleanupResult, reason: str) -> None:
        if result.errors:
            applog.warn("cleanup", "_raw_temp cleanup (%s): removed %d file(s)/%d folder(s) (%s), "
                        "%d item(s) left; first problem: %s", reason, result.files, result.dirs,
                        human_bytes(result.bytes), result.skipped, result.errors[0])
        elif result.files or result.dirs:
            shown = ", ".join(result.paths[:4]) + (" ..." if len(result.paths) > 4 else "")
            applog.info("cleanup", "_raw_temp cleanup (%s): removed %d file(s), %d folder(s), freed %s [%s]",
                        reason, result.files, result.dirs, human_bytes(result.bytes), shown)
        else:
            applog.debug("cleanup", "_raw_temp cleanup (%s): nothing to remove%s", reason,
                         f" ({result.skipped} recent item(s) kept)" if result.skipped else "")


class JobGate:
    """Counts running pipeline jobs and runs the cleanup when the last one ends -- on success
    *and* on error. Entering a job waits for a running cleanup, so a fresh download can never be
    deleted underneath its own job."""

    def __init__(self, cleaner: RawTempCleaner):
        self.cleaner = cleaner
        self._lock = threading.Lock()
        self._active: List[str] = []

    @contextmanager
    def job(self, label: str):
        with self._lock:
            self._active.append(label)
        try:
            yield
        finally:
            with self._lock:                                   # held during cleanup: new jobs wait
                try:
                    self._active.remove(label)
                except ValueError:
                    pass
                if not self._active:
                    self.cleaner.run(reason=f"after '{label}'")
                else:
                    applog.debug("cleanup", "Cleanup deferred: %d other job(s) still running", len(self._active))

    def active_labels(self) -> List[str]:
        with self._lock:
            return list(self._active)

    def is_busy_with(self, label: str) -> bool:
        wanted = label.casefold()
        return any(a.casefold() == wanted for a in self.active_labels())
