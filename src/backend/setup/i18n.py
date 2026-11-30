# src/backend/setup/i18n.py
"""Tiny language switch for everything the setup layer says (stdlib only).

`tr(de, en)` returns the German or English text depending on the operating
system's UI language. Override with the environment variable YTK_LANG=de|en.
"""
import locale
import os
import sys
from functools import lru_cache


@lru_cache(maxsize=1)
def lang() -> str:
    forced = os.environ.get("YTK_LANG", "").strip().lower()
    if forced in ("de", "en"):
        return forced
    code = ""
    if sys.platform == "win32":
        try:
            import ctypes
            lcid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            return "de" if (lcid & 0xFF) == 0x07 else "en"       # primary language id 0x07 = German
        except Exception:
            pass
    for var in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        code = os.environ.get(var, "")
        if code:
            break
    if not code:
        try:
            code = locale.getlocale()[0] or ""
        except Exception:
            code = ""
    return "de" if code.lower().startswith("de") else "en"


def tr(de: str, en: str) -> str:
    return de if lang() == "de" else en
