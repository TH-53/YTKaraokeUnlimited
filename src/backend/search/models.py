from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SearchRequest:
    raw: str
    # "top": best-guess combined artist+title (default, previous behaviour).
    # "title": user explicitly told us this is a title-only query.
    # "artist": user explicitly told us this is an artist name (routed to
    #           ArtistResolver by the caller, not TrackResolver).
    mode: str = "top"
    artist: Optional[str] = None
    title: Optional[str] = None
    artist_tokens: list[str] = field(default_factory=list)
    title_tokens: list[str] = field(default_factory=list)
    normalized_artist: Optional[str] = None
    normalized_title: Optional[str] = None
    confidence: float = 0.0


@dataclass
class TrackCandidate:
    id: str
    url: str
    raw_title: str
    artist: str
    title: str
    channel: str = ""
    duration: Optional[float] = None
    thumbnail: Optional[str] = None
    source: str = ""
    source_quality: float = 0.0
    confidence: float = 0.0
    is_topic: bool = False
    is_official: bool = False
    description: str = ""


@dataclass
class ResolvedTrack:
    id: str
    url: str
    artist: str
    title: str
    source: str
    confidence: float
    channel: str = ""
    duration: Optional[float] = None
    thumbnail: Optional[str] = None
    is_topic: bool = False
    is_official: bool = False


@dataclass
class KaraokeCandidate:
    id: str
    url: str
    title: str
    channel: str = ""
    kind: str = "unknown"
    confidence: float = 0.0
    duration: Optional[float] = None
    thumbnail: Optional[str] = None
    # Filled by KaraokeResolver.resolve when the studio duration is known.
    duration_delta: Optional[float] = None


@dataclass
class ArtistCandidate:
    """One possible artist-channel match for Artist Search mode, shown to
    the user for disambiguation when the typed name isn't an unambiguous
    match to a single YT Music artist channel."""
    id: str  # YT Music browseId / channel id
    name: str
    thumbnail: Optional[str] = None
    confidence: float = 0.0
    subscribers: str = ""
