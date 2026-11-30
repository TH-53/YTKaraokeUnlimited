# src/backend/setup/store.py
"""Tiny thread-safe JSON key/value store (atomic writes).

Holds user-level settings such as the Spotify cookie. The file lives in
<project>/config/ and is never sent anywhere."""
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

from .paths import SETTINGS_FILE


class JsonStore:
    def __init__(self, path: Path = SETTINGS_FILE):
        self.path = Path(path)
        self._lock = threading.RLock()

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except OSError:                            # missing / locked / unreadable: not proof of corruption
            return {}
        except ValueError:                         # invalid JSON
            self._quarantine()
            return {}
        if not isinstance(data, dict):             # valid JSON but not a settings object
            self._quarantine()
            return {}
        return data

    def _quarantine(self) -> None:
        """A corrupted settings file would be overwritten by the next save. Keep a copy
        (settings.json.corrupt) so the user's Spotify cookie etc. can still be recovered by hand."""
        try:
            if self.path.exists():
                os.replace(self.path, self.path.with_suffix(self.path.suffix + ".corrupt"))
                logging.getLogger("ytk.settings").warning(
                    "%s was unreadable; moved to %s and started from defaults.", self.path.name,
                    self.path.name + ".corrupt", extra={"cat": "settings"})
        except OSError:
            pass

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._read().get(key, default)

    def all(self) -> dict:
        with self._lock:
            return self._read()

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            data = self._read()
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
            self._write(data)

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


settings = JsonStore()


def spotify_cookie() -> Optional[str]:
    return settings.get("spotify_sp_dc") or None
