# src/backend/lyrics/providers/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from ..models import LyricsResult


@dataclass
class LyricsRequest:
    """Everything a providers might need. Individual providers ignore whatever
    fields don't apply to them (e.g. LRCLIB ignores video_id, SimpMusic needs it)."""
    artist: str
    title: str
    duration: Optional[float] = None      # seconds
    video_id: Optional[str] = None        # the resolved YouTube/YT Music video id
    album: Optional[str] = None
    spotify_token: Optional[str] = None   # bearer token derived from the user's sp_dc cookie


class LyricsProvider(ABC):
    """One entry in the fallback chain. `name` must be stable -- it's stored on
    LyricsResult.source and surfaces in logs/UI so users can see which providers
    actually produced a given lyrics file."""

    name: str = "base"

    @abstractmethod
    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        """Return a LyricsResult, or None/raise on any failure. The pipeline
        treats *both* None and exceptions as 'try the next providers' -- a
        providers should never need its own internal fallback logic."""
        raise NotImplementedError

    def is_available(self, request: LyricsRequest) -> bool:
        """Cheap pre-check so the pipeline can skip a providers without a network
        call when it obviously can't run (e.g. Spotify with no token)."""
        return True
