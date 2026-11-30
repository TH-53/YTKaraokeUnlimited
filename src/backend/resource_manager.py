# src/backend/resource_manager.py
"""
Centralized resource awareness for the karaoke pipeline.

Two problems this solves:

1. "How many heavy jobs can I run right now?" -- stem separation, forced
   alignment and Whisper transcription are GPU/CPU/RAM hungry. Running two
   of them at once on a single consumer GPU usually makes both slower (or
   OOMs one of them) rather than finishing sooner. `ResourceMonitor` measures
   what's actually free *right now* -- not a number fixed at startup -- and
   `ResourceGate` hands out a small number of slots for that heavy work,
   while search / downloads / lyrics-provider HTTP calls stay effectively
   unlimited since they're network-bound, not compute-bound.

2. "Free it when we don't need it." -- ONNX sessions, the Whisper model and
   the MMS forced-aligner all pin GPU/CPU memory for as long as the Python
   object holding them is alive. `LazyResource` loads on first use and an
   `IdleUnloadSweeper` unloads it again after a configurable idle window, so
   separating one song and then just playing/searching for an hour doesn't
   sit on GBs of VRAM nothing is using anymore.

Usage sketch (see MIGRATION_NOTES.md for the concrete wiring):

    from backend.resource_manager import monitor, gpu_gate, sweeper, LazyResource

    with gpu_gate.slot():
        separator.separate_vocals(...)

    whisper = LazyResource("whisper", lambda: WhisperAligner(...), unloader=lambda w: None)
    sweeper.register(whisper, idle_timeout=600)
    whisper.get().transcribe_with_timestamps(...)
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Generic, Optional, TypeVar

import psutil

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _torch():
    import torch
    return torch


@dataclass
class ResourceSnapshot:
    cpu_count: int
    ram_available_gb: float
    ram_total_gb: float
    gpu_available: bool
    vram_free_gb: float = 0.0
    vram_total_gb: float = 0.0


class ResourceMonitor:
    """Cheap, repeatable probing of what's currently free on this machine.
    Every method re-measures rather than caching, so answers track reality
    as VRAM/RAM fill up or free during the session."""

    def __init__(self, reserve_vram_gb: float = 0.5, reserve_ram_gb: float = 1.0,
                 per_job_vram_gb: float = 2.5):
        # Small safety margins so we never plan to use 100% of what's free --
        # the OS/desktop/browser needs headroom too.
        self.reserve_vram_gb = reserve_vram_gb
        self.reserve_ram_gb = reserve_ram_gb
        # ~2.5GB is a safe per-job budget across the app's tiers (fast/primary
        # ONNX nets, MMS forced-aligner, faster-whisper small/medium) when two
        # might overlap briefly during handoff between pipeline stages.
        self.per_job_vram_gb = per_job_vram_gb
        self._gpu_ok: Optional[bool] = None

    def _gpu_available(self) -> bool:
        if self._gpu_ok is None:
            try:
                self._gpu_ok = _torch().cuda.is_available()
            except Exception:
                self._gpu_ok = False
        return self._gpu_ok

    def snapshot(self) -> ResourceSnapshot:
        vm = psutil.virtual_memory()
        snap = ResourceSnapshot(
            cpu_count=psutil.cpu_count(logical=True) or 4,
            ram_available_gb=vm.available / (1024 ** 3),
            ram_total_gb=vm.total / (1024 ** 3),
            gpu_available=self._gpu_available(),
        )
        if snap.gpu_available:
            try:
                free_b, total_b = _torch().cuda.mem_get_info()
                snap.vram_free_gb = free_b / (1024 ** 3)
                snap.vram_total_gb = total_b / (1024 ** 3)
            except Exception as exc:
                logger.debug("VRAM probe failed: %s", exc)
                snap.gpu_available = False
        return snap

    def max_gpu_jobs(self) -> int:
        """How many concurrent GPU-heavy jobs (separation / whisper / forced
        alignment) to allow right now."""
        snap = self.snapshot()
        if not snap.gpu_available:
            # CPU fallback: leave headroom for the UI/audio thread instead of
            # saturating every core with inference work.
            return max(1, snap.cpu_count // 4)
        usable = max(0.0, snap.vram_free_gb - self.reserve_vram_gb)
        return max(1, int(usable // self.per_job_vram_gb))

    def max_io_workers(self) -> int:
        """Search / download / lyrics-provider calls are network-bound, not
        compute-bound -- scale generously with CPU count."""
        snap = self.snapshot()
        return max(4, min(16, snap.cpu_count * 2))

    def recommended_whisper_model(self, device: str) -> str:
        """Pick the most accurate Whisper size the current headroom can
        actually afford, instead of a hardcoded size. Falls back toward
        smaller/faster models under memory pressure so this never makes
        things worse on constrained hardware."""
        if device != "cuda":
            return "base"
        vram_free_gb = self.snapshot().vram_free_gb
        if vram_free_gb >= 6:
            # large-v3-turbo: large-v3 accuracy at roughly medium's cost. Only used
            # for the no-lyrics-anywhere tier and the Whisper-text fallback.
            return "large-v3-turbo"
        if vram_free_gb >= 3:
            return "small"
        return "base"


class ResourceGate:
    """A semaphore whose size is re-derived from live resource numbers
    instead of being fixed at startup. Wrap any GPU/CPU-heavy stage in
    `slot()`; unrelated work (HTTP handling, playback, search, downloads)
    never touches this and is unaffected."""

    def __init__(self, monitor: ResourceMonitor, sizer: Callable[[ResourceMonitor], int]):
        self._monitor = monitor
        self._sizer = sizer
        self._cond = threading.Condition()
        self._in_use = 0

    def _limit(self) -> int:
        return max(1, self._sizer(self._monitor))

    @contextmanager
    def slot(self, timeout: Optional[float] = None):
        if not self._acquire(timeout):
            raise TimeoutError("Timed out waiting for a free compute slot.")
        try:
            yield
        finally:
            self._release()

    def _acquire(self, timeout: Optional[float]) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._in_use >= self._limit():
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(remaining)
            self._in_use += 1
            return True

    def _release(self) -> None:
        with self._cond:
            self._in_use = max(0, self._in_use - 1)
            self._cond.notify()

    @property
    def in_use(self) -> int:
        """How many slot() holders are active right now. Exposed so a
        caller inside a held slot (e.g. the local separator sizing its own
        batch) can tell whether it's sharing the GPU with sibling jobs this
        gate let in concurrently, instead of assuming it has all currently-
        free VRAM to itself."""
        with self._cond:
            return self._in_use


class LazyResource(Generic[T]):
    """Loads `factory()` on first use, tracks last-use time, and can be
    force-unloaded (by the idle sweeper, or manually) to free the memory it
    holds. Thread-safe: two callers racing to use it only trigger one load."""

    def __init__(self, name: str, factory: Callable[[], T],
                 unloader: Optional[Callable[[T], None]] = None):
        self.name = name
        self._factory = factory
        self._unloader = unloader
        self._value: Optional[T] = None
        self._lock = threading.Lock()
        self._last_used = time.monotonic()

    @property
    def loaded(self) -> bool:
        return self._value is not None

    def get(self) -> T:
        with self._lock:
            if self._value is None:
                logger.info("Loading resource '%s' (was idle/unloaded).", self.name)
                self._value = self._factory()
            self._last_used = time.monotonic()
            return self._value

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_used

    def unload(self) -> None:
        with self._lock:
            if self._value is None:
                return
            value, self._value = self._value, None
        logger.info("Unloading idle resource '%s' to free memory.", self.name)
        try:
            if self._unloader:
                self._unloader(value)
        except Exception as exc:
            logger.warning("Error unloading '%s': %s", self.name, exc)
        finally:
            del value
            try:
                _torch().cuda.empty_cache()
            except Exception:
                pass


class IdleUnloadSweeper:
    """Background daemon that periodically unloads any registered
    LazyResource that has been idle past its own threshold."""

    def __init__(self, check_interval: float = 60.0):
        self.check_interval = check_interval
        self._entries: list[tuple[LazyResource, float]] = []
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def register(self, resource: LazyResource, idle_timeout: float) -> None:
        with self._lock:
            self._entries.append((resource, idle_timeout))
        self._ensure_started()

    def _ensure_started(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, daemon=True, name="idle-unload-sweeper")
            self._thread.start()

    def _loop(self) -> None:
        while True:
            time.sleep(self.check_interval)
            with self._lock:
                entries = list(self._entries)
            for resource, timeout in entries:
                if resource.loaded and resource.idle_seconds() >= timeout:
                    resource.unload()


# Process-wide singletons -- one resource picture, one sweeper, shared by
# every part of the pipeline that needs to ask "how much can I use right
# now?" or "unload me when idle".
monitor = ResourceMonitor()
gpu_gate = ResourceGate(monitor, ResourceMonitor.max_gpu_jobs)
sweeper = IdleUnloadSweeper()