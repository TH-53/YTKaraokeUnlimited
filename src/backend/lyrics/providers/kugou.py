# src/backend/lyrics/providers/kugou.py
import base64
from typing import Optional

import requests

from ..models import LyricsResult
from .base import LyricsProvider, LyricsRequest
from .lrclib import LRCLibProvider


class KuGouProvider(LyricsProvider):
    """KuGou Music's public mobile lyrics API. Strong for catalogue that
    LRCLIB/SimpMusic/BetterLyric don't have (large non-English catalogue in
    particular). Three-step unofficial flow, all public/unauthenticated:

      1. search/song      -> candidate song `hash` (+ duration) by keyword
      2. search (krc host) -> lyric `candidates` (id + accesskey) for that hash
      3. download          -> base64-encoded LRC/KRC content for one candidate

    Only the plain LRC (`fmt=lrc`) payload is requested here. KRC (word-level,
    Chinese karaoke format) needs an extra proprietary decrypt step; since
    BetterLyric already covers the word-level case earlier in the chain, LRC
    line-sync is enough here and keeps this providers dependency-free.
    """

    name = "kugou"
    SEARCH_URL = "http://mobilecdn.kugou.com/api/v3/search/song"
    LYRIC_SEARCH_URL = "https://krcs.kugou.com/search"
    LYRIC_DOWNLOAD_URL = "https://lyrics.kugou.com/download"

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        song_hash = self._find_song_hash(request)
        if not song_hash:
            return None

        candidate = self._find_lyric_candidate(request, song_hash)
        if not candidate:
            return None

        lrc_text = self._download_lyric(candidate["id"], candidate["accesskey"])
        if not lrc_text:
            return None

        lines = LRCLibProvider._parse_lrc(lrc_text)
        if not lines:
            return None

        return LyricsResult(
            source=self.name,
            artist=candidate.get("singer", request.artist),
            title=candidate.get("song", request.title),
            lines=lines,
            is_line_synced=True,
        )

    def _find_song_hash(self, request: LyricsRequest) -> Optional[str]:
        try:
            res = requests.get(
                self.SEARCH_URL,
                params={
                    "keyword": f"{request.artist} {request.title}",
                    "page": 1,
                    "pagesize": 5,
                    "format": "json",
                },
                timeout=6,
            )
            data = res.json()
            songs = (data.get("data") or {}).get("info") or []
            if not songs:
                return None
            # Prefer the candidate whose reported duration is closest to ours,
            # since keyword search alone is loose and returns remixes/covers.
            if request.duration:
                songs.sort(key=lambda s: abs((s.get("duration") or 0) - request.duration))
            return songs[0].get("hash")
        except Exception:
            return None

    def _find_lyric_candidate(self, request: LyricsRequest, song_hash: str) -> Optional[dict]:
        try:
            res = requests.get(
                self.LYRIC_SEARCH_URL,
                params={
                    "ver": 1,
                    "man": "yes",
                    "client": "mobi",
                    "hash": song_hash,
                    "keyword": f"{request.artist} - {request.title}",
                    "duration": int(request.duration * 1000) if request.duration else "",
                },
                timeout=6,
            )
            data = res.json()
            candidates = data.get("candidates") or []
            return candidates[0] if candidates else None
        except Exception:
            return None

    def _download_lyric(self, lyric_id: str, accesskey: str) -> Optional[str]:
        try:
            res = requests.get(
                self.LYRIC_DOWNLOAD_URL,
                params={"ver": 1, "client": "pc", "id": lyric_id, "accesskey": accesskey,
                        "fmt": "lrc", "charset": "utf8"},
                timeout=6,
            )
            data = res.json()
            content_b64 = data.get("content")
            if not content_b64:
                return None
            return base64.b64decode(content_b64).decode("utf-8", errors="ignore")
        except Exception:
            return None
