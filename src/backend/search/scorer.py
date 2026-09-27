import re
from .models import SearchRequest, TrackCandidate, KaraokeCandidate
from .normalizer import normalized_similarity, normalize_text, token_overlap_score


POSITIVE_SOURCE_WORDS = {"official", "topic", "audio"}
NEGATIVE_TRACK_WORDS = {
    "live", "remix", "sped up", "slowed", "slowed reverb", "cover",
    "reaction", "lyrics", "fan made", "nightcore", "8d", "edit",
}
KNOWN_KARAOKE_CHANNELS = {
    "sing king karaoke", "karaoke version", "zoom karaoke",
    "party tyme karaoke", "stingray karaoke", "karafun",
    "atomic karaoke",
}


def _contains_phrase(text: str, phrases: set[str]) -> bool:
    n = normalize_text(text)
    return any(p in n for p in phrases)


def score_artist_match(requested: str | None, candidate: str) -> float:
    if not requested:
        return 0.5
    return normalized_similarity(requested, candidate)


def score_title_match(requested: str | None, candidate: str) -> float:
    if not requested:
        return 0.5
    base = normalized_similarity(requested, candidate)
    # Token containment helps with subtitles such as "Song (Official Audio)".
    req = set(normalize_text(requested).split())
    got = set(normalize_text(candidate).split())
    if req and req.issubset(got):
        base = max(base, 0.92)
    return base


def score_query_match(request: SearchRequest, candidate: TrackCandidate) -> float:
    direct = normalized_similarity(request.raw, f"{candidate.artist} {candidate.title}")
    reversed_ = normalized_similarity(request.raw, f"{candidate.title} {candidate.artist}")
    return max(direct, reversed_)


def source_quality(candidate: TrackCandidate) -> float:
    score = candidate.source_quality
    channel = normalize_text(candidate.channel)
    title = normalize_text(candidate.raw_title)
    if candidate.is_topic or channel.endswith(" topic"):
        score += 0.35
    if candidate.is_official or "official" in channel:
        score += 0.20
    if any(word in title for word in POSITIVE_SOURCE_WORDS):
        score += 0.05
    if candidate.source == "ytmusic":
        score += 0.10
    return min(score, 1.0)


def score_track_candidate(request: SearchRequest, candidate: TrackCandidate) -> float:
    """Rank one candidate against the parsed request.

    The weighting depends on how much the parser actually knows:

    - Both artist AND title known (explicit "Artist - Title" delimiter, or
      Title/Artist search mode gave us one and the parser still resolved a
      confident structured read): field-level matching carries most of the
      weight, same as before -- this is the reliable case and is untouched.
    - Only one of artist/title known (Title Search / Artist Search modes):
      score mainly on that one real field plus the order-independent whole-
      query match, since there's nothing to compare on the other axis.
    - Neither known (unstructured free text in Top Search, e.g. "bohemian
      rhapsody queen" with no delimiter): there is no reliable artist/title
      split to score against (see parser.py), so scoring used to fall back
      to two constant 0.5s for 80% of the weight -- i.e. barely
      discriminating between candidates at all. Instead we lean on
      score_query_match (order-aware whole-string match) and
      token_overlap_score (order-INDEPENDENT word-set overlap), both of
      which compare the raw query against the candidate's real metadata
      without needing to know which part is the artist.
    """
    source = source_quality(candidate)
    query = score_query_match(request, candidate)

    if request.artist and request.title:
        artist = score_artist_match(request.artist, candidate.artist)
        title = score_title_match(request.title, candidate.title)
        score = 0.40 * artist + 0.40 * title + 0.10 * query + 0.10 * source
    elif request.title and not request.artist:
        title = score_title_match(request.title, candidate.title)
        score = 0.55 * title + 0.30 * query + 0.15 * source
    elif request.artist and not request.title:
        artist = score_artist_match(request.artist, candidate.artist)
        score = 0.55 * artist + 0.30 * query + 0.15 * source
    else:
        overlap = token_overlap_score(request.raw, f"{candidate.artist} {candidate.title}")
        score = 0.50 * query + 0.30 * overlap + 0.20 * source

    if _contains_phrase(candidate.raw_title, NEGATIVE_TRACK_WORDS):
        score -= 0.20
    if request.title and normalize_text(request.title) == normalize_text(candidate.title):
        score += 0.08
    if request.artist and normalize_text(request.artist) == normalize_text(candidate.artist):
        score += 0.08
    return max(0.0, min(score, 1.0))


def classify_karaoke_candidate(title: str, channel: str = "") -> str:
    text = normalize_text(f"{title} {channel}")
    if "sing along" in text:
        return "sing_along"
    if "vocal removal" in text or "minus vocals" in text or "no vocals" in text:
        return "vocal_removal"
    if "karaoke" in text:
        return "karaoke"
    if "instrumental" in text or "backing track" in text:
        return "instrumental"
    if "cover" in text:
        return "cover"
    return "unknown"


def score_karaoke_candidate(track, candidate: KaraokeCandidate) -> float:
    artist_title = normalized_similarity(
        f"{track.artist} {track.title}", candidate.title
    )
    kind_bonus = {
        "karaoke": 0.30,
        "instrumental": 0.28,
        "vocal_removal": 0.25,
        "sing_along": 0.20,
        "unknown": 0.0,
        "cover": -0.35,
    }.get(candidate.kind, 0.0)
    channel = normalize_text(candidate.channel)
    creator_bonus = 0.30 if channel in KNOWN_KARAOKE_CHANNELS else 0.0
    penalty = 0.25 if candidate.kind == "cover" else 0.0
    return max(0.0, min(artist_title * 0.55 + kind_bonus + creator_bonus - penalty, 1.0))
