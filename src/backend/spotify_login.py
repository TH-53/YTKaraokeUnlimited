# src/backend/spotify_login.py
"""One-click Spotify connection: open Spotify's own login page in an app window,
wait until the `sp_dc` session cookie appears, save it, close the window.

No password ever passes through this app -- the login happens on spotify.com
inside the embedded browser, and only the resulting cookie is kept (in
config/settings.json on this computer)."""
import logging
import threading
import time
from typing import Optional

from .setup.store import settings

LOGIN_URL = "https://accounts.spotify.com/login?continue=https%3A%2F%2Fopen.spotify.com%2F"
COOKIE_NAME = "sp_dc"

_state = {"state": "idle", "message": ""}          # idle | waiting | done | failed
_lock = threading.Lock()


def status() -> dict:
    return {"connected": bool(settings.get("spotify_sp_dc")), **_state}


def save_cookie(value: str) -> None:
    settings.set("spotify_sp_dc", value.strip() or None)
    _state.update(state="done" if value.strip() else "idle", message="")


def disconnect() -> None:
    settings.set("spotify_sp_dc", None)
    _state.update(state="idle", message="")


def _extract(cookies) -> Optional[str]:
    for jar in cookies or []:
        try:
            morsel = jar.get(COOKIE_NAME)
            if morsel is not None and morsel.value:
                return morsel.value
        except AttributeError:
            if isinstance(jar, dict) and jar.get("name") == COOKIE_NAME:
                return jar.get("value")
    return None


def connect(timeout: float = 300.0) -> bool:
    """Blocking; call from a worker thread. Returns True when a cookie was captured."""
    with _lock:
        if _state["state"] == "waiting":
            return False
        _state.update(state="waiting", message="Bitte im Fenster bei Spotify anmelden.")
    try:
        import webview
        window = webview.create_window("Spotify verbinden", LOGIN_URL, width=480, height=740)
        closed = threading.Event()
        window.events.closed += closed.set
        deadline = time.time() + timeout
        while time.time() < deadline and not closed.is_set():
            time.sleep(1.0)
            try:
                value = _extract(window.get_cookies())
            except Exception as exc:                       # window not ready yet
                logging.debug(f"cookie poll: {exc}")
                continue
            if value:
                save_cookie(value)
                try:
                    window.destroy()
                except Exception:
                    pass
                return True
        _state.update(state="failed", message="Anmeldung abgebrochen oder Zeit abgelaufen.")
        try:
            window.destroy()
        except Exception:
            pass
        return False
    except Exception as exc:
        logging.warning(f"Spotify login failed: {exc}")
        _state.update(state="failed", message=f"Fenster konnte nicht geöffnet werden: {exc}")
        return False
