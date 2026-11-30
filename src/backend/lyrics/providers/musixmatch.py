# src/backend/lyrics/providers/musixmatch.py
"""Musixmatch via the public desktop-app endpoint (anonymous user token).

    token.get            -> usertoken (cached; an own token can be supplied via
                            the MUSIXMATCH_TOKEN environment variable)
    macro.subtitles.get  -> matcher.track + line subtitles + richsync (word level)

The response parsing below follows the structure used by open-source clients
(richsync entries carry `ts`, `te`, `x` and a list `l` of {c: chars, o: offset}).
It is covered by offline tests with fixtures but has NOT been run against the
live service from the development sandbox -- parsing is defensive, and any
failure simply yields "no result" so the other providers take over.
"""
import json
import logging
import os
import threading
import time
from typing import List, Optional

import requests

from ..models import LyricsLine, LyricsResult, LyricsWord
from .base import LyricsProvider, LyricsRequest
from .lrclib import LRCLibProvider

logger = logging.getLogger(__name__)

BASE = "https://apic-desktop.musixmatch.com/ws/1.1/"
APP_ID = "web-desktop-app-v1.0"
HEADERS = {"User-Agent": "Mozilla/5.0", "Cookie": "x-mxm-token-guid=undefined"}


def parse_richsync(body: str) -> List[LyricsLine]:
    """richsync_body (JSON string) -> word-synced lines."""
    try:
        data = json.loads(body) if isinstance(body, str) else body
    except (TypeError, ValueError):
        return []
    lines: List[LyricsLine] = []
    for entry in data or []:
        try:
            ts, te = float(entry["ts"]), float(entry.get("te", entry["ts"]))
        except (KeyError, TypeError, ValueError):
            continue
        pieces = [p for p in entry.get("l") or [] if isinstance(p, dict)]
        words: List[LyricsWord] = []
        # Syllable pieces ("c") are glued into words at whitespace boundaries.
        cur_text, cur_start, cur_end = "", None, None
        for k, p in enumerate(pieces):
            chars = p.get("c", "")
            offset = float(p.get("o", 0.0))
            nxt = float(pieces[k + 1].get("o", te - ts)) if k + 1 < len(pieces) else (te - ts)
            start, end = ts + offset, ts + max(nxt, offset)
            if chars.strip() == "":
                if cur_text:
                    words.append(LyricsWord(cur_text, round(cur_start, 3), round(cur_end, 3)))
                    cur_text, cur_start, cur_end = "", None, None
                continue
            lead_space = chars[:1].isspace()
            if lead_space and cur_text:
                words.append(LyricsWord(cur_text, round(cur_start, 3), round(cur_end, 3)))
                cur_text, cur_start, cur_end = "", None, None
            cur_text += chars.strip()
            cur_start = start if cur_start is None else cur_start
            cur_end = end
            if chars[-1:].isspace():
                words.append(LyricsWord(cur_text, round(cur_start, 3), round(cur_end, 3)))
                cur_text, cur_start, cur_end = "", None, None
        if cur_text:
            words.append(LyricsWord(cur_text, round(cur_start, 3), round(cur_end, 3)))
        text = (entry.get("x") or " ".join(w.text for w in words)).strip()
        if text:
            lines.append(LyricsLine(text=text, start=round(ts, 3), end=round(te, 3), words=words))
    return lines


def parse_subtitle_body(body: str) -> List[LyricsLine]:
    """subtitle_body: either mxm JSON ([{text, time:{total}}]) or plain LRC."""
    if not body:
        return []
    try:
        data = json.loads(body)
        lines = []
        for e in data:
            text = (e.get("text") or "").strip()
            if not text:
                continue
            lines.append(LyricsLine(text=text, start=float((e.get("time") or {}).get("total", 0.0))))
        return lines
    except (TypeError, ValueError, AttributeError):
        return LRCLibProvider._parse_lrc(body)


class MusixmatchProvider(LyricsProvider):
    name = "musixmatch"
    _token: Optional[str] = None
    _token_expiry = 0.0
    _lock = threading.Lock()

    def _get_token(self) -> Optional[str]:
        env = os.environ.get("MUSIXMATCH_TOKEN")
        if env:
            return env
        with self._lock:
            if self._token and time.time() < self._token_expiry:
                return self._token
            try:
                res = requests.get(BASE + "token.get", headers=HEADERS, timeout=6,
                                   params={"user_language": "en", "app_id": APP_ID})
                token = (((res.json().get("message") or {}).get("body") or {}).get("user_token"))
            except Exception as exc:
                logger.info(f"[musixmatch] token request failed: {exc!r}")
                return None
            if not token or token == "UpgradeOnlyUpgradeOnlyUpgradeOnlyUpgradeOnly":
                return None
            type(self)._token, type(self)._token_expiry = token, time.time() + 3600
            return token

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        token = self._get_token()
        if not token:
            return None
        params = {
            "format": "json", "namespace": "lyrics_richsynched", "subtitle_format": "mxm",
            "app_id": APP_ID, "usertoken": token, "optional_calls": "track.richsync",
            "q_artist": request.artist, "q_track": request.title,
        }
        if request.duration:
            params["q_duration"] = int(request.duration)
        try:
            res = requests.get(BASE + "macro.subtitles.get", params=params, headers=HEADERS, timeout=8)
            return self.parse_response(res.json(), request)
        except Exception as exc:
            logger.info(f"[musixmatch] request failed: {exc!r}")
            return None

    def parse_response(self, payload: dict, request: LyricsRequest) -> Optional[LyricsResult]:
        calls = (((payload or {}).get("message") or {}).get("body") or {}).get("macro_calls") or {}

        def body_of(name):
            msg = (calls.get(name) or {}).get("message") or {}
            return msg.get("body") if isinstance(msg.get("body"), dict) else None

        track = ((body_of("matcher.track.get") or {}).get("track")) or {}
        duration = float(track["track_length"]) if track.get("track_length") else None
        artist, title = track.get("artist_name"), track.get("track_name")

        rich = ((body_of("track.richsync.get") or {}).get("richsync") or {}).get("richsync_body")
        lines = parse_richsync(rich) if rich else []
        if lines:
            return LyricsResult(self.name, artist or request.artist, title or request.title, lines=lines,
                                is_line_synced=True, is_word_synced=True, duration_hint=duration)

        subs = (body_of("track.subtitles.get") or {}).get("subtitle_list") or []
        if subs:
            sub_body = ((subs[0] or {}).get("subtitle") or {}).get("subtitle_body")
            lines = parse_subtitle_body(sub_body)
            if lines:
                return LyricsResult(self.name, artist or request.artist, title or request.title,
                                    lines=lines, is_line_synced=True, duration_hint=duration)
        return None
