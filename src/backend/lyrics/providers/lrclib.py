# src/backend/lyrics/providers/lrclib.py
import re
import unicodedata
from typing import Any, Dict, List, Optional

import requests

from ..models import LyricsLine, LyricsResult
from .base import LyricsProvider, LyricsRequest


def _normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize('NFKD', text)
    return "".join([c for c in nfkd if not unicodedata.combining(c)])


class LRCLibProvider(LyricsProvider):
    """First link in the chain: free, open, no auth, usually the best-curated
    synced lyrics for popular tracks. Line-synced only -- word-level timing is
    produced later by forced alignment, not by this providers."""

    name = "lrclib"
    BASE_URL = "https://lrclib.net/api"

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        clean_track = re.sub(r'\(.*?\)|\[.*?\]', '', request.title).strip()
        norm_track = _normalize_text(clean_track)
        norm_artist = _normalize_text(request.artist)

        search_candidates = []

        params_exact = {"track_name": clean_track, "artist_name": request.artist}
        if request.duration:
            params_exact["duration"] = int(request.duration)
        search_candidates.append(("/get", params_exact))

        search_candidates.append(("/search", {"q": f"{clean_track} {request.artist}"}))

        if norm_track != clean_track or norm_artist != request.artist:
            search_candidates.append(("/search", {"q": f"{norm_track} {norm_artist}"}))

        search_candidates.append(("/search", {"q": clean_track}))
        if norm_track != clean_track:
            search_candidates.append(("/search", {"q": norm_track}))

        for endpoint, params in search_candidates:
            try:
                res = requests.get(f"{self.BASE_URL}{endpoint}", params=params, timeout=5)
                if res.status_code != 200:
                    continue
                data = res.json()
                results = data if isinstance(data, list) else [data]
                for item in results:
                    if not isinstance(item, dict) or not item.get("syncedLyrics"):
                        continue
                    lines = self._parse_lrc(item["syncedLyrics"])
                    if not lines:
                        continue
                    return LyricsResult(
                        source=self.name,
                        artist=item.get("artistName", request.artist),
                        title=item.get("trackName", request.title),
                        lines=lines,
                        is_line_synced=True,
                        duration_hint=item.get("duration"),
                    )
            except Exception:
                continue
        return None

    @staticmethod
    def _parse_lrc(lrc_text: str) -> List[LyricsLine]:
        if not lrc_text:
            return []
        pattern = re.compile(r'\[(\d{2}):(\d{2})\.(\d{2,3})\](.*)')
        parsed: List[LyricsLine] = []
        for line in lrc_text.splitlines():
            match = pattern.match(line.strip())
            if match:
                minutes, seconds, hundredths, text = match.groups()
                sec_val = int(minutes) * 60 + int(seconds)
                frac_val = int(hundredths) / (100 if len(hundredths) == 2 else 1000)
                timestamp = round(sec_val + frac_val, 3)
                clean_text = text.strip()
                if clean_text:
                    parsed.append(LyricsLine(text=clean_text, start=timestamp))
        # Fill in end-times from the next line's start so downstream consumers
        # (forced aligner) get a usable time window per line.
        for i in range(len(parsed) - 1):
            parsed[i].end = parsed[i + 1].start
        return parsed
