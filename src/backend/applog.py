# src/backend/applog.py
"""In-app program log.

A bounded ring buffer that listens to the normal `logging` tree, so every existing
`logging.info(...)` call shows up in the UI for free, plus a tiny structured API for the new
events (`applog.event("INFO", "cache", "...")`).

Each entry:  {id, ts (epoch ms), level (DEBUG|INFO|WARN|ERROR), cat, msg, src}

Categories: generation, cache, sync, align, lyrics, cleanup, playback, fetch, library,
settings, setup, app.  Existing messages that start with a tag such as "[sync] ..." or
"[lyrics] ..." are categorised by that tag; everything else is "app".

DEBUG entries are only produced by loggers below the `ytk` namespace (root stays at INFO so
third-party libraries cannot flood the buffer); `set_verbose(True)` lowers that namespace to
DEBUG at runtime.
"""
import itertools
import logging
import re
import threading
from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional

LEVELS = ("DEBUG", "INFO", "WARN", "ERROR")
_RANK = {name: i for i, name in enumerate(LEVELS)}
_FROM_PY = {logging.DEBUG: "DEBUG", logging.INFO: "INFO", logging.WARNING: "WARN",
            logging.ERROR: "ERROR", logging.CRITICAL: "ERROR"}
_TO_PY = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARN": logging.WARNING, "ERROR": logging.ERROR}

CATEGORIES = ("generation", "cache", "sync", "align", "lyrics", "cleanup", "playback",
              "fetch", "library", "settings", "setup", "app")
_ALIASES = {"karaoke": "generation", "separator": "generation", "download": "fetch"}
_TAG_RE = re.compile(r"^\[([A-Za-z][A-Za-z0-9_-]{1,15})\]")
MAX_MESSAGE = 4000

ROOT_NAME = "ytk"


def normalize_level(level: Optional[str], default: str = "INFO") -> str:
    value = str(level or "").strip().upper()
    if value == "WARNING":
        value = "WARN"
    if value == "CRITICAL":
        value = "ERROR"
    return value if value in _RANK else default


def normalize_category(cat: Optional[str]) -> str:
    value = str(cat or "").strip().lower()
    value = _ALIASES.get(value, value)
    return value if value in CATEGORIES else "app"


class LogBuffer(logging.Handler):
    def __init__(self, capacity: int = 2000):
        super().__init__(level=logging.DEBUG)
        self.capacity = capacity
        self._entries: Deque[Dict] = deque(maxlen=capacity)
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.epoch = 1                      # bumped by clear() so polling clients can reset

    # -- logging.Handler ------------------------------------------------------
    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                message += f" ({record.exc_info[0].__name__}: {record.exc_info[1]})"
            cat = getattr(record, "cat", None)
            if not cat:
                m = _TAG_RE.match(message)
                cat = m.group(1) if m else None
            self.add(_FROM_PY.get(record.levelno, "INFO"), normalize_category(cat), message, record.name,
                     ts=int(record.created * 1000))
        except Exception:                                   # a log handler must never raise
            self.handleError(record)

    # -- API ----------------------------------------------------------------
    def add(self, level: str, cat: str, message: str, src: str = "", ts: Optional[int] = None) -> Dict:
        import time
        entry = {"ts": ts if ts is not None else int(time.time() * 1000), "level": level, "cat": cat,
                 "msg": str(message)[:MAX_MESSAGE], "src": src}
        with self._lock:
            entry["id"] = next(self._ids)
            self._entries.append(entry)
        return entry

    def entries(self, since: int = 0, min_level: str = "DEBUG", category: Optional[str] = None,
                limit: int = 500) -> List[Dict]:
        floor = _RANK[normalize_level(min_level, "DEBUG")]
        cat = normalize_category(category) if category and category != "all" else None
        with self._lock:
            snapshot = list(self._entries)
        out = [e for e in snapshot
               if e["id"] > since and _RANK[e["level"]] >= floor and (cat is None or e["cat"] == cat)]
        return out[-limit:] if limit and limit > 0 else out

    def last_id(self) -> int:
        with self._lock:
            return self._entries[-1]["id"] if self._entries else 0

    def clear(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            self.epoch += 1
        return n

    def counts(self) -> Dict[str, int]:
        with self._lock:
            snapshot = list(self._entries)
        out = {lvl: 0 for lvl in LEVELS}
        for e in snapshot:
            out[e["level"]] += 1
        return out

    def export_text(self, min_level: str = "DEBUG", category: Optional[str] = None) -> str:
        return "\n".join(format_entry(e) for e in self.entries(0, min_level, category, limit=0)) + "\n"


def format_entry(e: Dict) -> str:
    stamp = datetime.fromtimestamp(e["ts"] / 1000).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return f"{stamp} [{e['level']:<5}] [{e['cat']}] {e['msg']}"


BUFFER = LogBuffer()
_installed = False


def install(root: Optional[logging.Logger] = None) -> LogBuffer:
    """Attach the buffer to the root logger (idempotent) and give the `ytk` namespace its own
    level so DEBUG can be switched on without touching third-party loggers."""
    global _installed
    root = root or logging.getLogger()
    if not _installed or BUFFER not in root.handlers:
        root.addHandler(BUFFER)
        _installed = True
    logging.getLogger(ROOT_NAME).setLevel(logging.INFO)
    return BUFFER


def set_verbose(on: bool) -> None:
    logging.getLogger(ROOT_NAME).setLevel(logging.DEBUG if on else logging.INFO)


def is_verbose() -> bool:
    return logging.getLogger(ROOT_NAME).level <= logging.DEBUG


def event(level: str, cat: str, message: str, *args) -> None:
    """Structured log call: goes to the buffer *and* the normal handlers (file / console)."""
    lvl = normalize_level(level)
    logging.getLogger(f"{ROOT_NAME}.{normalize_category(cat)}").log(
        _TO_PY[lvl], message, *args, extra={"cat": normalize_category(cat)})


def debug(cat: str, message: str, *args) -> None:
    event("DEBUG", cat, message, *args)


def info(cat: str, message: str, *args) -> None:
    event("INFO", cat, message, *args)


def warn(cat: str, message: str, *args) -> None:
    event("WARN", cat, message, *args)


def error(cat: str, message: str, *args) -> None:
    event("ERROR", cat, message, *args)
