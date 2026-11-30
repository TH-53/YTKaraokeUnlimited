# src/backend/lyrics/providers/spotify.py
import time
from typing import Optional

import requests

from ...search.normalizer import normalized_similarity
from ..models import LyricsLine, LyricsResult, LyricsWord
from ..textclean import artist_variants, title_variants
from .base import LyricsProvider, LyricsRequest

# This mirrors the widely-used akashrchandran/spotify-lyrics-api and
# akashrchandran/syrics approach: Spotify's own web player calls an
# undocumented internal endpoint for lyrics, which for most tracks is
# actually sourced from Musixmatch under a licensing deal Spotify has that
# individual apps don't. Logging the user's *own* Spotify web session in
# (via the `sp_dc` cookie from their browser) is enough to mint a short-lived
# bearer token for that endpoint -- no separate Musixmatch account/API key
# needed. This is explicitly against Spotify's ToS in the fine print, same
# as every project doing this; treat it as a "if the user opts in" fallback,
# not the default.


class SpotifyTokenError(Exception):
    pass


class SpotifyTokenProvider:
    """Exchanges a user-supplied sp_dc cookie for a short-lived bearer token.
    Cache the token + expiry so we don't re-mint one per song in a session."""

    TOKEN_URL = "https://open.spotify.com/get_access_token"

    def __init__(self, sp_dc: str):
        self.sp_dc = sp_dc
        self._token: Optional[str] = None
        self._expires_at: float = 0.0

    def get_token(self) -> str:
        if self._token and time.time() < self._expires_at - 30:
            return self._token
        res = requests.get(
            self.TOKEN_URL,
            params={"reason": "transport", "productType": "web_player"},
            cookies={"sp_dc": self.sp_dc},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
        )
        if res.status_code != 200:
            raise SpotifyTokenError(f"Spotify token exchange failed ({res.status_code}); "
                                     "sp_dc cookie is likely expired -- ask the user to re-paste it.")
        data = res.json()
        token = data.get("accessToken")
        if not token:
            raise SpotifyTokenError("Spotify token exchange returned no accessToken.")
        self._token = token
        self._expires_at = data.get("accessTokenExpirationTimestampMs", (time.time() + 3600) * 1000) / 1000
        return token


class SpotifyProvider(LyricsProvider):
    """Second-to-last resort before Whisper: needs the user to have supplied
    a Spotify sp_dc cookie (surfaced in the app as "Spotify login"). Skipped
    entirely if none was provided -- see is_available."""

    name = "spotify"
    SEARCH_URL = "https://api.spotify.com/v1/search"
    LYRICS_URL = "https://spclient.wg.spotify.com/color-lyrics/v2/track/{track_id}"

    def __init__(self):
        self._token_provider: Optional[SpotifyTokenProvider] = None

    def is_available(self, request: LyricsRequest) -> bool:
        return bool(request.spotify_token)

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        if not request.spotify_token:
            return None

        if self._token_provider is None or self._token_provider.sp_dc != request.spotify_token:
            self._token_provider = SpotifyTokenProvider(request.spotify_token)

        try:
            bearer = self._token_provider.get_token()
        except SpotifyTokenError:
            return None

        headers = {"Authorization": f"Bearer {bearer}", "App-Platform": "WebPlayer"}

        track_id, meta_artist, meta_title, duration_s = self._find_track(request, headers)
        if not track_id:
            return None

        try:
            res = requests.get(
                self.LYRICS_URL.format(track_id=track_id),
                headers=headers,
                params={"format": "json", "market": "from_token"},
                timeout=6,
            )
            if res.status_code != 200:
                return None
            data = res.json()
        except Exception:
            return None

        lyrics_block = data.get("lyrics") or {}
        raw_lines = lyrics_block.get("lines") or []
        if not raw_lines:
            return None

        sync_type = lyrics_block.get("syncType", "UNSYNCED")
        lines = []
        for entry in raw_lines:
            text = entry.get("words", "").strip()
            if not text:
                continue
            start_ms = int(entry.get("startTimeMs") or 0)
            line = LyricsLine(text=text, start=start_ms / 1000)
            # Musixmatch "rich sync" (syllable-level) surfaces as a syllables
            # array on some markets/tracks -- grab it when present so we skip
            # forced alignment entirely for this song, same as BetterLyric.
            for syl in entry.get("syllables", []) or []:
                syl_text = syl.get("text", "").strip()
                if not syl_text:
                    continue
                line.words.append(LyricsWord(
                    text=syl_text,
                    start=int(syl.get("startTimeMs", start_ms)) / 1000,
                    end=int(syl.get("endTimeMs", start_ms)) / 1000,
                ))
            lines.append(line)

        if not lines:
            return None

        return LyricsResult(
            source=self.name,
            artist=meta_artist or request.artist,
            title=meta_title or request.title,
            lines=lines,
            is_line_synced=(sync_type in ("LINE_SYNCED", "SYLLABLE_SYNCED")),
            is_word_synced=any(l.words for l in lines),
            duration_hint=duration_s,
        )

    MAX_DURATION_DRIFT = 6.0

    def _find_track(self, request: LyricsRequest, headers: dict):
        """Best of the top-5 search hits by title/artist similarity and duration.
        (Used to take hit #1 blindly -- a common source of wrong-song lyrics.)
        Returns (track_id, artists, title, duration_seconds) or four Nones."""
        none = (None, None, None, None)
        titles, artists = title_variants(request.title), artist_variants(request.artist)
        try:
            res = requests.get(
                self.SEARCH_URL, headers=headers, timeout=6,
                params={"q": f"track:{titles[0]} artist:{artists[0]}", "type": "track", "limit": 5},
            )
            if res.status_code != 200:
                return none
            items = ((res.json().get("tracks") or {}).get("items") or [])
        except Exception:
            return none
        best, best_score = None, 0.0
        for track in items:
            names = " ".join(a.get("name", "") for a in track.get("artists", []))
            score = (0.65 * max(normalized_similarity(t, track.get("name", "")) for t in titles)
                     + 0.35 * max(normalized_similarity(a, names) for a in artists))
            dur = (track.get("duration_ms") or 0) / 1000.0
            if request.duration and dur:
                drift = abs(dur - request.duration)
                score = score * 0.5 if drift > self.MAX_DURATION_DRIFT else score + 0.1
            if score > best_score:
                best, best_score = track, score
        if best is None or best_score < 0.6:
            return none
        artists_str = ", ".join(a["name"] for a in best.get("artists", []))
        return best["id"], artists_str, best.get("name"), (best.get("duration_ms") or 0) / 1000.0 or None
