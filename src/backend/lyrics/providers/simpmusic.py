# src/backend/lyrics/providers/simpmusic.py
from typing import Optional

import requests

from ..models import LyricsLine, LyricsResult
from ..wordsync import word_sync_ratio
from .base import LyricsProvider, LyricsRequest
from .lrclib import LRCLibProvider  # reuse the LRC line-parser, no need to duplicate it


class SimpMusicProvider(LyricsProvider):
    """SimpMusic's crowd-sourced lyrics DB (api-lyrics.simpmusic.org), keyed by
    YouTube video id rather than artist/title text search. Requires that the
    track resolver already found a YouTube/YT Music video id -- if it hasn't,
    this providers is skipped entirely (see is_available)."""

    name = "simpmusic"
    BASE_URL = "https://api-lyrics.simpmusic.org"

    def is_available(self, request: LyricsRequest) -> bool:
        return bool(request.video_id)

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        if not request.video_id:
            return None
        try:
            # NOTE: SimpMusic's endpoint shape has moved before; if this starts
            # 404ing, check https://github.com/maxrave-dev/SimpMusic for the
            # current lyrics-api route before assuming the source is dead.
            res = requests.get(
                f"{self.BASE_URL}/v1/{request.video_id}",
                params={"title": request.title, "artist": request.artist,
                        "album": request.album or "", "duration": request.duration or ""},
                timeout=6,
            )
            if res.status_code != 200:
                return None
            data = res.json()
        except Exception:
            return None

        payload = data.get("result", data)
        if not isinstance(payload, dict):
            return None

        synced = payload.get("syncedLyrics") or payload.get("lyrics")
        plain = payload.get("plainLyrics") or payload.get("lyricsText") or ""

        lines = LRCLibProvider._parse_lrc_any(synced) if synced else []

        if not lines and not plain:
            return None

        return LyricsResult(
            source=self.name,
            # SimpMusic is indexed by video id, so it rarely echoes back a
            # clean artist/title -- fall back to what we asked for, and let
            # the content-sanity check (not metadata match) gate this one.
            artist=payload.get("artistName", request.artist),
            title=payload.get("trackName", request.title),
            lines=lines,
            plain_text=plain if not lines else "",
            is_line_synced=bool(lines),
            is_word_synced=bool(lines) and word_sync_ratio(lines) >= 0.8,
        )
