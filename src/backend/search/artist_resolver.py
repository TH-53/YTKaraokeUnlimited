"""Artist Search mode.

A free-text artist name is ambiguous in a way "Artist - Title" queries
aren't: several real artists can share a name or a close variant ("Muse"
the band vs. a dozen unrelated channels; "Adele" vs. tribute/cover
channels). Rather than guess, this module resolves the typed name to a
concrete YT Music artist channel in two steps:

  1. resolve_candidates() searches YT Music's artist catalog and scores each
     result against the typed name. auto_resolved() decides whether the top
     result is unambiguous enough to skip straight to step 2, or whether the
     caller should show the candidates and let the user pick.
  2. songs_for_artist() takes a channel id (either auto-resolved or user-
     picked) and returns that artist's songs.

main.py's /api/search (mode="artist") drives step 1, and /api/artist-songs
drives step 2 for a user-picked candidate.
"""
from typing import List, Optional

from .models import ArtistCandidate, ResolvedTrack, TrackCandidate
from .normalizer import normalized_similarity, dedup_key
from .ytmusic import YouTubeMusicSearcher

# How confident the top artist match needs to be before we skip
# disambiguation entirely and jump straight to that artist's songs.
AUTO_RESOLVE_THRESHOLD = 0.90
# If a second candidate is within this margin of the top one, it's a real
# ambiguity (e.g. two differently-spelled channels for the same search) --
# show the picker instead of guessing between them.
AMBIGUITY_MARGIN = 0.05


class ArtistResolver:
    def __init__(self, ytmusic: Optional[YouTubeMusicSearcher] = None):
        self.ytmusic = ytmusic or YouTubeMusicSearcher()

    def resolve_candidates(self, name: str, limit: int = 8) -> List[ArtistCandidate]:
        name = (name or "").strip()
        if not name:
            return []
        raw_results = self.ytmusic.search_artists(name, limit=limit)
        candidates = [
            ArtistCandidate(
                id=item["id"],
                name=item["name"],
                thumbnail=item.get("thumbnail", ""),
                confidence=normalized_similarity(name, item["name"]),
                subscribers=item.get("subscribers", ""),
            )
            for item in raw_results
        ]
        return sorted(candidates, key=lambda c: c.confidence, reverse=True)

    def auto_resolved(self, candidates: List[ArtistCandidate]) -> Optional[ArtistCandidate]:
        """Return the top candidate if it's an unambiguous match, else None
        (meaning: show the user the candidate list instead)."""
        if not candidates:
            return None
        top = candidates[0]
        if top.confidence < AUTO_RESOLVE_THRESHOLD:
            return None
        if len(candidates) > 1 and candidates[1].confidence >= top.confidence - AMBIGUITY_MARGIN:
            return None
        return top

    def songs_for_artist(self, channel_id: str, limit: Optional[int] = None) -> List[ResolvedTrack]:
        candidates: List[TrackCandidate] = self.ytmusic.get_artist_songs(channel_id, limit=limit)
        seen = set()
        resolved: List[ResolvedTrack] = []
        for c in candidates:
            key = dedup_key(c.artist, c.title)
            if key in seen:
                continue
            seen.add(key)
            resolved.append(ResolvedTrack(
                id=c.id, url=c.url, artist=c.artist, title=c.title, source=c.source,
                confidence=c.confidence, channel=c.channel, duration=c.duration,
                thumbnail=c.thumbnail, is_topic=c.is_topic, is_official=c.is_official,
            ))
        return resolved
