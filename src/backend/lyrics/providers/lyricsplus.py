# src/backend/lyrics/providers/lyricsplus.py
import logging
from typing import Any, List, Optional

import requests

from ..models import LyricsLine, LyricsResult, LyricsWord
from ..textclean import artist_variants, title_variants
from ..wordsync import merge_syllables, word_sync_ratio
from .base import LyricsProvider, LyricsRequest

logger = logging.getLogger(__name__)


class LyricsPlusProvider(LyricsProvider):
    """LyricsPlus / KPOE (the backend of YouLyPlus): a free aggregator that answers with
    Apple-Music-style syllable timing (falling back to Musixmatch word sync) and
    marks backing vocals. Metrolist ranks it first for rich word-by-word lyrics.

        GET /v2/lyrics/get?title=&artist=&album=&duration=
        -> {"type": "Word"|"Line", "lyrics": [{time, duration, text,
             syllabus: [{time, duration, text, isBackground}], element: {singer}}]}
        (time / duration in milliseconds)

    NOTE: the response shape is taken from the project's public documentation; it could
    not be verified live from the build sandbox. Hosts are community-run and change --
    MIRRORS is a tuple so another one is a one-line edit.
    """

    name = "lyricsplus"
    MIRRORS = ("https://lyricsplus.binimum.org", "https://lyricsplus.prjktla.my.id")
    PATH = "/v2/lyrics/get"

    def _get(self, base: str, params: dict) -> Optional[dict]:
        try:
            res = requests.get(f"{base}{self.PATH}", params=params, timeout=8,
                               headers={"User-Agent": "YTKaraokeUnlimited (private karaoke player)"})
            if res.status_code != 200:
                return None
            data = res.json()
        except Exception as exc:
            logger.debug("[lyricsplus] %s failed: %r", base, exc)
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _parse(data: dict) -> List[LyricsLine]:
        payload = data.get("data") if isinstance(data.get("data"), dict) and "lyrics" in data["data"] else data
        entries = payload.get("lyrics")
        if not isinstance(entries, list):
            return []
        lines: List[LyricsLine] = []
        for e in entries:
            if not isinstance(e, dict):
                continue
            try:
                start = float(e.get("time", 0)) / 1000.0
                end = start + float(e.get("duration", 0)) / 1000.0
            except (TypeError, ValueError):
                continue
            lead_units, bg_units = [], []
            for s in e.get("syllabus") or []:
                if not isinstance(s, dict) or not str(s.get("text", "")).strip():
                    continue
                try:
                    st = float(s["time"]) / 1000.0
                    en = st + float(s.get("duration", 0)) / 1000.0
                except (KeyError, TypeError, ValueError):
                    continue
                (bg_units if s.get("isBackground") else lead_units).append((str(s["text"]), st, max(en, st + 0.02)))
            lead, back = merge_syllables(lead_units), merge_syllables(bg_units)
            for w in back:                                    # Apple wraps backing vocals in ( )
                w.text = w.text.strip("()")
            back = [w for w in back if w.text]
            text = " ".join(w.text for w in lead) or str(e.get("text") or "").strip()
            if not text and not back:
                continue
            singer = (e.get("element") or {}).get("singer") if isinstance(e.get("element"), dict) else None
            lines.append(LyricsLine(text=text, start=round(start, 3), end=round(end, 3),
                                    words=lead, bg_words=back, agent=singer))
        lines.sort(key=lambda l: l.start)
        return lines

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        data = None
        attempts = 0
        for title in title_variants(request.title)[:2]:
            for artist in artist_variants(request.artist)[:2]:
                if attempts >= 3:
                    break
                attempts += 1
                params: dict = {"title": title, "artist": artist}
                if request.album:
                    params["album"] = request.album
                if request.duration:
                    params["duration"] = int(round(request.duration))
                for base in self.MIRRORS:
                    data = self._get(base, params)
                    if data:
                        break
                if data:
                    break
            if data:
                break
        if not data:
            return None
        lines = self._parse(data)
        if not lines:
            return None
        return LyricsResult(
            source=self.name, artist=request.artist, title=request.title, lines=lines,
            is_word_synced=word_sync_ratio(lines) >= 0.8, is_line_synced=True,
        )
