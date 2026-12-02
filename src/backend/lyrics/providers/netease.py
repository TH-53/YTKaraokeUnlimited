# src/backend/lyrics/providers/netease.py
from typing import List, Optional

import requests

from ...search.normalizer import normalized_similarity
from ..models import LyricsResult
from ..textclean import artist_variants, title_variants
from ..wordsync import parse_yrc
from .base import LyricsProvider, LyricsRequest
from .lrclib import LRCLibProvider


class NetEaseProvider(LyricsProvider):
    """NetEase Cloud Music's public web API -- no login, no key, no quota that
    a single user ever hits. Its `yrc` field is per-syllable (word-level)
    karaoke timing, i.e. the same kind of data Apple/Musixmatch rich-sync
    contain, for a large part of the Western catalogue as well as the Asian
    one. When a song only has a normal `lrc` we still return that as a
    line-synced result.

      1. search -> candidate song ids (with duration)
      2. /song/lyric?yv=-1 -> yrc (word-level) and lrc (line-level)
    """

    name = "netease"
    # "/api/search/get/web" now answers with an encrypted string instead of JSON; the plain
    # endpoint and the cloudsearch one still return readable results.
    SEARCH_URLS = ("https://music.163.com/api/search/get", "https://music.163.com/api/cloudsearch/pc")
    LYRIC_URL = "https://music.163.com/api/song/lyric"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Referer": "https://music.163.com/",
    }
    MAX_DURATION_DRIFT = 8.0

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        song = self._find_song(request)
        if not song:
            return None
        payload = self._lyric_payload(song["id"])
        if not payload:
            return None

        artists = ", ".join(a.get("name", "") for a in song.get("artists", []) if a.get("name"))
        title = song.get("name", request.title)
        duration = (song.get("duration") or 0) / 1000.0 or None

        yrc_text = (payload.get("yrc") or {}).get("lyric") or ""
        lines = parse_yrc(yrc_text) if yrc_text else []
        if lines:
            return LyricsResult(source=self.name, artist=artists or request.artist, title=title,
                                lines=lines, is_line_synced=True, is_word_synced=True,
                                duration_hint=duration)

        lrc_text = (payload.get("lrc") or {}).get("lyric") or ""
        lines = LRCLibProvider._parse_lrc(lrc_text)
        if not lines:
            return None
        return LyricsResult(source=self.name, artist=artists or request.artist, title=title,
                            lines=lines, is_line_synced=True, duration_hint=duration)

    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalize_song(song: dict) -> dict:
        """cloudsearch uses short keys (ar / dt); the old search used artists / duration."""
        if "artists" not in song and isinstance(song.get("ar"), list):
            song["artists"] = song["ar"]
        if "duration" not in song and song.get("dt"):
            song["duration"] = song["dt"]
        return song

    def _find_song(self, request: LyricsRequest) -> Optional[dict]:
        titles = title_variants(request.title)
        artists = artist_variants(request.artist)
        songs: List[dict] = []
        for url in self.SEARCH_URLS:
            try:
                res = requests.get(url, params={"s": f"{artists[0]} {titles[0]}", "type": 1,
                                                "offset": 0, "total": "true", "limit": 8},
                                   headers=self.HEADERS, timeout=6)
                result = res.json().get("result")
            except Exception:
                continue
            if isinstance(result, dict) and result.get("songs"):
                songs = [self._normalize_song(x) for x in result["songs"] if isinstance(x, dict)]
                break
        if not songs:
            return None
        best, best_score = None, 0.0
        for song in songs:
            t_sim = max(normalized_similarity(t, song.get("name", "")) for t in titles)
            names = " ".join(a.get("name", "") for a in song.get("artists", []))
            a_sim = max(normalized_similarity(a, names) for a in artists)
            score = 0.65 * t_sim + 0.35 * a_sim
            dur = (song.get("duration") or 0) / 1000.0
            if request.duration and dur:
                drift = abs(dur - request.duration)
                score = score * 0.5 if drift > self.MAX_DURATION_DRIFT else score + 0.15 * (1 - drift / self.MAX_DURATION_DRIFT)
            if score > best_score:
                best, best_score = song, score
        return best if best_score >= 0.6 else None

    def _lyric_payload(self, song_id) -> Optional[dict]:
        try:
            res = requests.get(
                self.LYRIC_URL,
                params={"id": song_id, "lv": -1, "kv": -1, "tv": -1, "rv": -1, "yv": -1, "os": "pc"},
                headers=self.HEADERS, timeout=6,
            )
            return res.json()
        except Exception:
            return None
