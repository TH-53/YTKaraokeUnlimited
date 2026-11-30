# src/backend/search/canonical.py
"""Canonical studio-track metadata from YouTube Music (ytmusicapi).

Answers, before any ML model runs: what is the exact duration of the real
studio recording, which album, which video id, and what style of vocals is
likely? That duration is the yardstick for lyrics validation (Bug D) and for
judging a karaoke upload (Bug B).

ytmusicapi has no reliable genre or language field. `genres` therefore comes
from video tags / description keywords (best effort) and `style` is derived
from them; `language_hint` only reflects the script of title/artist.
"""
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional

from .normalizer import normalize_text, normalized_similarity

logger = logging.getLogger(__name__)


class VocalStyle(str, Enum):
    SINGING = "singing"     # default: pop / rock / ballads, sustained notes
    EXTREME = "extreme"     # metal screams, growls, harsh vocals
    RAP = "rap"             # fast, speech-like phrasing


_EXTREME_WORDS = ("metal", "deathcore", "death metal", "black metal", "screamo", "hardcore",
                  "grindcore", "metalcore", "doom", "thrash", "post-hardcore", "growl", "scream")
_RAP_WORDS = ("hip hop", "hip-hop", "rap", "trap", "drill", "grime")
_NOT_STUDIO = ("karaoke", "instrumental", "live", "cover", "remix", "sped up", "slowed", "nightcore",
               "8d", "reaction", "backing track")


def classify_vocal_style(genres: List[str], *extra_text: str) -> VocalStyle:
    blob = " ".join([*genres, *extra_text]).casefold()
    # "nu metal"/"heavy metal" are sung; only the harsh sub-genres count as extreme.
    if any(w in blob for w in _EXTREME_WORDS):
        if "metal" in blob and not any(w in blob for w in _EXTREME_WORDS if w != "metal"):
            return VocalStyle.SINGING if any(k in blob for k in ("heavy metal", "power metal", "glam", "nu metal")) \
                else VocalStyle.EXTREME
        return VocalStyle.EXTREME
    if any(f" {w} " in f" {blob} " for w in _RAP_WORDS):
        return VocalStyle.RAP
    return VocalStyle.SINGING


@dataclass
class CanonicalTrack:
    artist: str
    title: str
    duration: Optional[float] = None
    video_id: Optional[str] = None
    album: Optional[str] = None
    genres: List[str] = field(default_factory=list)
    language_hint: Optional[str] = None
    style: VocalStyle = VocalStyle.SINGING
    confidence: float = 0.0
    source: str = "ytmusic"

    @property
    def url(self) -> Optional[str]:
        return f"https://www.youtube.com/watch?v={self.video_id}" if self.video_id else None


class CanonicalMetadataResolver:
    """Resolves (artist, title[, duration hint]) to the studio recording."""

    MIN_CONFIDENCE = 0.62

    def __init__(self, ytmusic_searcher=None, cache_ttl: float = 12 * 3600):
        self._searcher = ytmusic_searcher
        self._cache: dict = {}
        self._lock = threading.Lock()
        self._ttl = cache_ttl

    @property
    def client(self):
        if self._searcher is None:
            from .ytmusic import YouTubeMusicSearcher
            self._searcher = YouTubeMusicSearcher()
        return self._searcher.client

    # ------------------------------------------------------------------ #
    def resolve(self, artist: str, title: str, duration_hint: Optional[float] = None,
                video_id: Optional[str] = None) -> Optional[CanonicalTrack]:
        key = f"{normalize_text(artist)}::{normalize_text(title)}::{round(duration_hint or 0)}"
        with self._lock:
            hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < self._ttl:
            return hit[1]
        try:
            track = self._resolve(artist, title, duration_hint, video_id)
        except Exception as exc:                       # network / schema drift: never fatal
            logger.warning(f"[canonical] lookup failed ({exc!r}); continuing without metadata")
            track = None
        with self._lock:
            self._cache[key] = (time.monotonic(), track)
        return track

    def _resolve(self, artist, title, duration_hint, video_id) -> Optional[CanonicalTrack]:
        results = self.client.search(f"{artist} {title}", filter="songs", limit=8) or []
        best, best_score = None, 0.0
        for item in results:
            score = self.score_item(item, artist, title, duration_hint)
            if score > best_score:
                best, best_score = item, score
        if best is None or best_score < self.MIN_CONFIDENCE:
            return None
        return self.build_track(best, best_score, self._tags(best.get("videoId")))

    @staticmethod
    def score_item(item: dict, artist: str, title: str, duration_hint: Optional[float]) -> float:
        t = item.get("title") or ""
        if any(w in normalize_text(t) for w in _NOT_STUDIO):
            return 0.0
        names = ", ".join(a.get("name", "") for a in (item.get("artists") or []))
        score = 0.65 * normalized_similarity(title, t) + 0.35 * normalized_similarity(artist, names)
        dur = item.get("duration_seconds")
        if duration_hint and dur:
            d = abs(float(dur) - float(duration_hint))
            score += 0.12 if d <= 3 else (-0.15 if d > 15 else 0.0)
        return max(0.0, min(score, 1.0))

    def _tags(self, video_id: Optional[str]) -> List[str]:
        """Video tags + category from get_song(); [] on any failure."""
        if not video_id:
            return []
        try:
            info = self.client.get_song(video_id) or {}
        except Exception:
            return []
        fmt = (info.get("microformat") or {}).get("microformatDataRenderer") or {}
        tags = list(fmt.get("tags") or [])
        return [str(t) for t in tags]

    @staticmethod
    def build_track(item: dict, confidence: float, tags: List[str]) -> CanonicalTrack:
        names = ", ".join(a.get("name", "") for a in (item.get("artists") or []) if a.get("name"))
        album = (item.get("album") or {}).get("name") if isinstance(item.get("album"), dict) else None
        dur = item.get("duration_seconds")
        genres = [t for t in tags if len(t) < 40][:25]
        from ..lyrics.validation import dominant_script
        script = dominant_script(f"{names} {item.get('title', '')}")
        return CanonicalTrack(
            artist=names, title=item.get("title") or "", duration=float(dur) if dur else None,
            video_id=item.get("videoId"), album=album, genres=genres,
            language_hint=None if script in (None, "latin") else script,
            style=classify_vocal_style(genres, album or "", item.get("title") or "", names),
            confidence=confidence,
        )
