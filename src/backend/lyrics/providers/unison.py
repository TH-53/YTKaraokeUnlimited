# src/backend/lyrics/providers/unison.py
import logging
from typing import Any, Dict, List, Optional

import requests

from ..models import LyricsLine, LyricsResult
from ..textclean import artist_variants, title_variants
from ..wordsync import has_inline_word_tags, parse_enhanced_lrc, word_sync_ratio
from .base import LyricsProvider, LyricsRequest
from .betterlyric import BetterLyricProvider, _extract_ttml
from .lrclib import LRCLibProvider

logger = logging.getLogger(__name__)


class UnisonProvider(LyricsProvider):
    """BetterLyrics' community database (unison.betterlyrics.org): crowd-sourced
    word-by-word lyrics indexed by YouTube video id, served as TTML or enhanced LRC.

    Metrolist asks Unison FIRST and by video id (an exact key, so no cover/live mix-ups),
    and only then falls back to a metadata search. Same here: one id lookup, then one
    artist/title/duration lookup. No key, no login.

    NOTE: written from Metrolist's public PRs; the exact query-parameter names could not be
    verified against the live API from the build sandbox. If it stops answering, check
    `_lookups` first -- the parser accepts TTML / ELRC / LRC and several JSON envelopes.
    """

    name = "unison"
    BASE_URL = "https://unison.betterlyrics.org"
    ENDPOINT = "/lyrics"

    def _lookups(self, request: LyricsRequest) -> List[Dict[str, Any]]:
        lookups: List[Dict[str, Any]] = []
        if request.video_id:
            lookups.append({"v": request.video_id})        # the API's own name for the video id
        title = title_variants(request.title)[0]
        artist = artist_variants(request.artist)[0]
        params: Dict[str, Any] = {"song": title, "artist": artist}
        if request.album:
            params["album"] = request.album
        if request.duration:
            params["duration"] = int(round(request.duration))
        lookups.append(params)
        return lookups

    @staticmethod
    def _unwrap(body: str):
        """-> (format, text) from the JSON envelope (or raw TTML / LRC)."""
        import json
        body = (body or "").strip()
        if not body:
            return None, None
        if body[0] in "{[":
            try:
                data = json.loads(body)
            except ValueError:
                return None, None
            if isinstance(data, list):
                data = data[0] if data and isinstance(data[0], dict) else {}
            inner = data.get("data") if isinstance(data.get("data"), dict) else data
            fmt = (inner.get("format") or inner.get("type") or "").lower()
            text = inner.get("lyrics") or inner.get("ttml") or inner.get("content") or ""
            if isinstance(text, str) and text:
                return fmt, text
            return None, None
        return ("ttml" if "<tt" in body else "lrc"), body

    def _parse(self, fmt: Optional[str], text: str) -> List[LyricsLine]:
        if fmt == "ttml" or "<tt" in text[:400]:
            ttml = _extract_ttml(text)
            return BetterLyricProvider._parse_ttml(ttml) if ttml else []
        if has_inline_word_tags(text):
            return parse_enhanced_lrc(text)
        return LRCLibProvider._parse_lrc(text)

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        best: Optional[LyricsResult] = None
        for params in self._lookups(request):
            try:
                res = requests.get(f"{self.BASE_URL}{self.ENDPOINT}", params=params, timeout=8,
                                   headers={"User-Agent": "YTKaraokeUnlimited (private karaoke player)"})
            except Exception as exc:
                logger.debug("[unison] request failed: %r", exc)
                continue
            if res.status_code != 200:
                continue
            fmt, text = self._unwrap(res.text)
            if not text:
                continue
            try:
                lines = self._parse(fmt, text)
            except Exception as exc:
                logger.debug("[unison] unparsable payload: %r", exc)
                continue
            if not lines:
                continue
            result = LyricsResult(
                source=self.name, artist=request.artist, title=request.title, lines=lines,
                is_word_synced=word_sync_ratio(lines) >= 0.8, is_line_synced=True,
            )
            if result.is_word_synced:
                return result                    # an id hit with word timing is final
            best = best or result
        return best
