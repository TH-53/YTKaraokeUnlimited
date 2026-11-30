# src/backend/lyrics/providers/lrclib.py
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

from ...search.normalizer import normalized_similarity
from ..models import LyricsLine, LyricsResult
from ..wordsync import has_inline_word_tags, parse_enhanced_lrc, parse_lyricsfile, word_sync_ratio
from ..textclean import artist_variants, title_variants
from .base import LyricsProvider, LyricsRequest

_LRC_LINE = re.compile(r'\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\](.*)')
_LRC_INLINE_WORD = re.compile(r'<(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?>')


def _lrc_time(minutes: str, seconds: str, frac: Optional[str]) -> float:
    value = int(minutes) * 60 + int(seconds)
    if frac:
        value += int(frac) / (10 ** len(frac))
    return round(value, 3)


class LRCLibProvider(LyricsProvider):
    """Free, open, no auth. Line-synced (word timing comes from forced
    alignment later) -- but the *selection* of the right entry matters: the old
    version returned the first hit that had synced lyrics, which regularly was
    a cover, live version or a different song. Now every candidate from every
    query is scored on artist/title similarity and duration drift, and the best
    one wins."""

    name = "lrclib"
    BASE_URL = "https://lrclib.net/api"
    MAX_DURATION_DRIFT = 8.0   # seconds; larger usually means a different edit

    def _get(self, endpoint: str, params: Dict[str, Any]) -> List[dict]:
        try:
            res = requests.get(f"{self.BASE_URL}{endpoint}", params=params, timeout=6,
                               headers={"User-Agent": "YTKaraokeUnlimited (private karaoke player)"})
            if res.status_code != 200:
                return []
            data = res.json()
        except Exception:
            return []
        items = data if isinstance(data, list) else [data]
        return [i for i in items if isinstance(i, dict)]

    def _score(self, item: dict, request: LyricsRequest, titles: List[str], artists: List[str]) -> float:
        title_sim = max(normalized_similarity(t, item.get("trackName", "")) for t in titles)
        artist_sim = max(normalized_similarity(a, item.get("artistName", "")) for a in artists)
        score = 0.65 * title_sim + 0.35 * artist_sim
        item_duration = item.get("duration")
        if request.duration and item_duration:
            drift = abs(float(item_duration) - float(request.duration))
            if drift > self.MAX_DURATION_DRIFT:
                score *= 0.5
            else:
                score += 0.15 * (1 - drift / self.MAX_DURATION_DRIFT)
        if item.get("instrumental"):
            score *= 0.2
        # Metrolist (PR #5412): when the name/duration evidence ties, word-synced records win.
        if item.get("hasWordSync") or has_inline_word_tags(item.get("syncedLyrics")):
            score += 0.06
        return score

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        titles = title_variants(request.title)
        artists = artist_variants(request.artist)

        candidates: List[dict] = []
        seen_ids = set()

        def collect(items: List[dict]):
            for item in items:
                key = item.get("id") or (item.get("trackName"), item.get("artistName"), item.get("duration"))
                if key in seen_ids or not (item.get("syncedLyrics") or item.get("lyricsfile")):
                    continue
                seen_ids.add(key)
                candidates.append(item)

        # 1) exact lookups (cheap, usually decisive)
        for title in titles[:2]:
            for artist in artists[:2]:
                params = {"track_name": title, "artist_name": artist}
                if request.duration:
                    params["duration"] = int(round(request.duration))
                collect(self._get("/get", params))
        if candidates and self._best(candidates, request, titles, artists)[0] >= 0.85:
            return self._to_result(self._best(candidates, request, titles, artists)[1], request)

        # 2) fuzzy search endpoints
        queries = []
        for title in titles[:2]:
            queries.append({"track_name": title, "artist_name": artists[0]})
            queries.append({"q": f"{artists[0]} {title}"})
        queries.append({"q": titles[0]})
        for q in queries:
            collect(self._get("/search", q))
            if len(candidates) >= 12:
                break

        if not candidates:
            return None
        score, best = self._best(candidates, request, titles, artists)
        if score < 0.5:
            return None
        return self._to_result(best, request)

    def _best(self, candidates, request, titles, artists) -> Tuple[float, dict]:
        scored = [(self._score(c, request, titles, artists), c) for c in candidates]
        scored.sort(key=lambda sc: sc[0], reverse=True)
        return scored[0]

    def _to_result(self, item: dict, request: LyricsRequest) -> Optional[LyricsResult]:
        lines: List[LyricsLine] = []
        # Word-level first: LRCLIB's `lyricsfile` (YAML) and enhanced-LRC tags inside syncedLyrics.
        if item.get("lyricsfile"):
            lines = parse_lyricsfile(item["lyricsfile"])
        if not lines or word_sync_ratio(lines) < 0.5:
            line_level = self._parse_lrc_any(item.get("syncedLyrics") or "")
            if line_level and (not lines or word_sync_ratio(line_level) > word_sync_ratio(lines)):
                lines = line_level
        if not lines:
            return None
        return LyricsResult(
            source=self.name,
            artist=item.get("artistName", request.artist),
            title=item.get("trackName", request.title),
            lines=lines,
            is_line_synced=True,
            is_word_synced=word_sync_ratio(lines) >= 0.8,
            duration_hint=item.get("duration"),
        )

    @staticmethod
    def _parse_lrc_any(lrc_text: str) -> List[LyricsLine]:
        """Like _parse_lrc, but keeps enhanced-LRC word tags instead of discarding them."""
        if lrc_text and has_inline_word_tags(lrc_text):
            lines = parse_enhanced_lrc(lrc_text)
            if lines:
                return lines
        return LRCLibProvider._parse_lrc(lrc_text)

    @staticmethod
    def _parse_lrc(lrc_text: str) -> List[LyricsLine]:
        if not lrc_text:
            return []
        parsed: List[LyricsLine] = []
        for raw in lrc_text.splitlines():
            m = _LRC_LINE.match(raw.strip())
            if not m:
                continue
            minutes, seconds, frac, text = m.groups()
            # Enhanced-LRC inline <mm:ss.xx> word tags are dropped here; they're
            # not reliable enough across uploads and the aligner does it better.
            text = _LRC_INLINE_WORD.sub("", text).strip()
            if text:
                parsed.append(LyricsLine(text=text, start=_lrc_time(minutes, seconds, frac)))
        parsed.sort(key=lambda l: l.start)
        for i in range(len(parsed) - 1):
            parsed[i].end = parsed[i + 1].start
        return parsed
