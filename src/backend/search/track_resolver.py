from typing import Optional, Set

from .models import SearchRequest, TrackCandidate, ResolvedTrack
from .normalizer import dedup_key
from .scorer import score_track_candidate
from .ytmusic import YouTubeMusicSearcher
from .youtube import YouTubeSearcher


class TrackResolver:
    def __init__(self, ytmusic=None, youtube=None):
        self.ytmusic = ytmusic or YouTubeMusicSearcher()
        self.youtube = youtube or YouTubeSearcher()

    def _rank(self, request: SearchRequest, candidates: list[TrackCandidate]) -> list[TrackCandidate]:
        for candidate in candidates:
            candidate.confidence = score_track_candidate(request, candidate)
        return sorted(candidates, key=lambda c: c.confidence, reverse=True)

    def resolve(self, request: SearchRequest, limit: int = 10,
                exclude: Optional[Set[str]] = None) -> list[ResolvedTrack]:
        """Up to `limit` ranked, de-duplicated tracks. `exclude` holds dedup keys the caller has
        already shown (search pagination): those are skipped, more candidates are fetched to make
        up for them, and ordinary YouTube results are mixed in once the catalog runs dry."""
        exclude = exclude or set()
        fetch = limit + len(exclude)
        candidates: list[TrackCandidate] = []
        try:
            candidates.extend(self.ytmusic.search(request, limit=fetch))
        except Exception:
            # YT Music is a precision source, not a hard dependency for the fallback.
            pass

        ranked = self._rank(request, candidates)
        strong = [c for c in ranked if c.confidence >= 0.68]
        fresh = [c for c in ranked if dedup_key(c.artist, c.title) not in exclude]

        # Underground / poorly indexed searches fall back to ordinary YouTube -- and so does
        # "load more" once the catalog has nothing new left.
        if len(strong) < 2 or (exclude and len(fresh) < limit):
            try:
                candidates.extend(self.youtube.search(request, limit=fetch))
            except Exception:
                pass
            ranked = self._rank(request, candidates)

        seen: set[str] = set(exclude)
        resolved: list[ResolvedTrack] = []
        for candidate in ranked:
            key = dedup_key(candidate.artist, candidate.title)
            if key in seen:
                continue
            seen.add(key)
            resolved.append(ResolvedTrack(
                id=candidate.id,
                url=candidate.url,
                artist=candidate.artist,
                title=candidate.title,
                source=candidate.source,
                confidence=candidate.confidence,
                channel=candidate.channel,
                duration=candidate.duration,
                thumbnail=candidate.thumbnail,
                is_topic=candidate.is_topic,
                is_official=candidate.is_official,
            ))
            if len(resolved) >= limit:
                break
        return resolved
