"""Search and resolution pipeline for the karaoke application."""

from .models import SearchRequest, TrackCandidate, ResolvedTrack, KaraokeCandidate, ArtistCandidate
from .parser import parse_search_query

__all__ = [
    "SearchRequest", "TrackCandidate", "ResolvedTrack", "KaraokeCandidate", "ArtistCandidate",
    "parse_search_query",
]

# Heavy/network-dependent resolvers are intentionally lazy so parser/scorer code
# remains importable in lightweight environments and unit tests.
def __getattr__(name):
    if name == "TrackResolver":
        from .track_resolver import TrackResolver
        return TrackResolver
    if name == "KaraokeResolver":
        from .karaoke_resolver import KaraokeResolver
        return KaraokeResolver
    if name == "ArtistResolver":
        from .artist_resolver import ArtistResolver
        return ArtistResolver
    raise AttributeError(name)
