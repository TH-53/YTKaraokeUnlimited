# src/backend/ui_settings.py
"""Persistent UI / generation preferences.

The browser's localStorage is not a safe home for these: the local server picks the first free
port (8000, 8001, ...) and a browser origin includes the port, and an embedded webview may run in
private mode -- either way the settings would silently reset. They live in config/settings.json
(under the "ui" key, next to the backend preferences) instead, behind GET/POST /api/ui-settings.

Every field has a type, a range and a default. A missing, mistyped or out-of-range value falls
back to that field's default on its own (the rest of the stored settings survive), unknown keys
are dropped, and a non-dict "ui" value (corrupted file) resets to the defaults.
"""
from typing import Any, Callable, Dict, Tuple

from . import applog
from .setup.store import settings as _store

UI_KEY = "ui"
UI_VERSION = 1


def _bool(default: bool) -> Callable[[Any], bool]:
    def conv(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        raise ValueError("not a bool")
    return conv


def _num(lo: float, hi: float, integer: bool = False, nullable: bool = False) -> Callable[[Any], Any]:
    def conv(v: Any) -> Any:
        if v is None and nullable:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise ValueError("not a number")
        n = float(v)
        if n != n or n in (float("inf"), float("-inf")):
            raise ValueError("not finite")
        n = min(hi, max(lo, n))
        return int(round(n)) if integer else round(n, 3)
    return conv


def _enum(*choices: str) -> Callable[[Any], str]:
    def conv(v: Any) -> str:
        if v in choices:
            return v
        raise ValueError("not an allowed value")
    return conv


def _text(max_len: int) -> Callable[[Any], str]:
    def conv(v: Any) -> str:
        if isinstance(v, str) and 0 < len(v) <= max_len:
            return v
        raise ValueError("bad text")
    return conv


# name -> (converter, default)
SCHEMA: Dict[str, Tuple[Callable[[Any], Any], Any]] = {
    # playback / existing lyric options
    "speed": (_num(0.5, 1.5), 1.0),
    "pitch": (_num(-12, 12, integer=True), 0),
    "lyricsMode": (_enum("word", "line", "plain", "off"), "word"),
    "lyricsAutoscroll": (_bool(True), True),
    "lyricsStyle": (_enum("stage", "party", "overload", "stream"), "stage"),
    "showBackground": (_bool(True), True),
    "reactiveBg": (_bool(True), True),
    "accuracyTier": (_num(0, 2, integer=True), 1),
    "vocalsAudible": (_bool(False), False),
    "vocalVolume": (_num(0, 1), 0.5),
    "ovLevel": (_num(1, 5, integer=True), 5),
    "ovShake": (_bool(True), True),
    "ovText": (_bool(True), True),
    "ovStrobe": (_bool(False), False),
    # line placement
    "lineAnchor": (_num(10, 90, integer=True), 50),                  # % from top; 50 = built-in position
    "lineContextBefore": (_num(0, 10, integer=True, nullable=True), None),   # None = automatic per style
    "lineContextAfter": (_num(0, 10, integer=True, nullable=True), None),
    "lineSpacing": (_num(0.4, 2.5), 1.0),                            # multiplier on the line gap
    "lineMaxWidth": (_num(40, 100, integer=True), 100),              # % of the lyric area
    "lineTransitionMs": (_num(0, 1500, integer=True), 400),          # scroll / fade duration
    # romanisation + letter sync
    "forceRomanization": (_bool(False), False),
    "romanizationMode": (_enum("alongside", "replace"), "alongside"),
    "letterSync": (_bool(False), False),
    "letterSyncStyle": (_enum("glide", "snap"), "glide"),
    # generation / layout preferences
    "separator": (_text(200), "local:primary"),
    "searchMode": (_enum("top", "title", "artist"), "top"),
    "sidebarCollapsed": (_bool(False), False),
    # program log panel
    "logLevel": (_enum("DEBUG", "INFO", "WARN", "ERROR"), "INFO"),
    "logVerbose": (_bool(False), False),
}


def defaults() -> Dict[str, Any]:
    return {k: d for k, (_, d) in SCHEMA.items()}


def sanitize(raw: Any, base: Dict[str, Any] = None) -> Tuple[Dict[str, Any], list]:
    """Valid settings dict built from `raw` on top of `base` (or the defaults). Returns
    (settings, names of fields that had to be reset to a default)."""
    out = dict(base) if base is not None else defaults()
    bad = []
    if not isinstance(raw, dict):
        return out, (["<all>"] if raw is not None else [])
    for name, (conv, default) in SCHEMA.items():
        if name not in raw:
            continue
        try:
            out[name] = conv(raw[name])
        except (ValueError, TypeError):
            bad.append(name)
            out[name] = default if base is None else out.get(name, default)
    return out, bad


def is_stored() -> bool:
    """True once settings were saved at least once (False on a fresh install)."""
    try:
        return isinstance(_store.get(UI_KEY), dict)
    except Exception:
        return False


def load() -> Dict[str, Any]:
    """Stored settings, each field validated; never raises."""
    try:
        stored = _store.get(UI_KEY)
    except Exception:                                           # settings file unreadable
        stored = None
    values, bad = sanitize(stored)
    if bad:
        applog.warn("settings", "Stored UI settings had invalid value(s) for %s; defaults used for those.",
                    ", ".join(bad))
    return values


def update(patch: Any) -> Dict[str, Any]:
    """Merge a (partial) patch into the stored settings and return the full result."""
    current = load()
    merged, bad = sanitize(patch, base=current)
    if bad:
        applog.warn("settings", "Ignored invalid UI setting(s): %s", ", ".join(bad))
    changed = [k for k in SCHEMA if merged.get(k) != current.get(k)]
    if changed:
        _store.set(UI_KEY, merged)
        applog.debug("settings", "UI settings saved: %s", ", ".join(changed))
    return merged
