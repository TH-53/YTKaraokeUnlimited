# src/backend/lyrics/matching.py
"""
The whole point of a fallback chain is that a providers can return *something*
that is confidently wrong (a cover, a different song entirely, a mismatched
KuGou/SimpMusic crowd-sourced entry). This module scores a LyricsResult against
what was actually requested and gives the pipeline a single number to gate on.

Re-uses the same fuzzy-matching primitives as the track/karaoke resolver so
"what counts as a match" stays consistent across the whole app instead of
drifting into a second, subtly different notion of similarity.
"""
from typing import Optional

from ..search.normalizer import normalize_text, normalized_similarity

# Below this score we treat the providers as having failed to find the song,
# even if it returned HTTP 200 with *some* payload.
DEFAULT_MATCH_THRESHOLD = 0.60


def metadata_match_score(
    requested_artist: str,
    requested_title: str,
    provider_artist: Optional[str],
    provider_title: Optional[str],
) -> float:
    """Score based on the artist/title the providers itself reports.

    Some providers (SimpMusic keyed by video id, KuGou keyed by a fuzzy
    keyword search) can echo back metadata for the wrong song. Others
    (raw LRC scrape with no metadata echo) give us nothing to compare here,
    in which case the caller should fall back to content-based heuristics.
    """
    if not provider_artist and not provider_title:
        return -1.0  # sentinel: "no metadata available, can't judge this way"

    artist_score = normalized_similarity(requested_artist, provider_artist or "")
    title_score = normalized_similarity(requested_title, provider_title or "")

    # Title match matters more than artist match: features/collabs/"feat."
    # formatting differences are common and shouldn't sink an otherwise-correct hit.
    return 0.35 * artist_score + 0.65 * title_score


def content_sanity_score(lyrics_text: str, duration_hint: Optional[float], actual_duration: Optional[float]) -> float:
    """Cheap sanity checks when we have no providers-reported metadata to compare:
    - reject near-empty payloads (some APIs return a technically-valid empty LRC)
    - reject wildly-off duration hints when a providers states one
    Returns a 0..1 multiplier, not a full score.
    """
    text = (lyrics_text or "").strip()
    if not text:
        return 0.0
    if len(text) < 12:  # a couple of words is not a lyrics file
        return 0.2

    if duration_hint and actual_duration:
        drift = abs(duration_hint - actual_duration)
        if drift > 12:  # seconds; a different edit/song usually drifts further than this
            return 0.4
    return 1.0


def verify_match(
    requested_artist: str,
    requested_title: str,
    provider_artist: Optional[str],
    provider_title: Optional[str],
    lyrics_text: str,
    duration_hint: Optional[float] = None,
    actual_duration: Optional[float] = None,
) -> float:
    """Single entry point the pipeline calls after every providers response.
    Returns a 0..1 confidence that this is really the requested song's lyrics.
    """
    meta_score = metadata_match_score(requested_artist, requested_title, provider_artist, provider_title)
    sanity = content_sanity_score(lyrics_text, duration_hint, actual_duration)

    if meta_score < 0:
        # No metadata to compare (e.g. a bare LRC blob) -> lean entirely on sanity
        # checks and trust the query was specific enough. Still capped below 1.0
        # so a providers with no verification signal never outranks one that
        # actually confirmed artist+title.
        return 0.75 * sanity

    return meta_score * sanity


def is_match(score: float, threshold: float = DEFAULT_MATCH_THRESHOLD) -> bool:
    return score >= threshold
