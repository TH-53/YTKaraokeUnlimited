import re
from .models import SearchRequest
from .normalizer import normalize_text, tokenize

_DELIM_RE = re.compile(r"\s+(?:-|–|—|/|:)\s+")


def _looks_like_delimited_artist_title(raw: str) -> tuple[str | None, str | None]:
    parts = _DELIM_RE.split(raw.strip(), maxsplit=1)
    if len(parts) == 2 and all(parts):
        return parts[0].strip(), parts[1].strip()
    return None, None


def _classify_unstructured(raw: str) -> tuple[str | None, str | None, float]:
    """No explicit delimiter, and (in "top" mode) no UI signal telling us
    whether this is a title or an artist -- e.g. "bohemian rhapsody queen".

    We used to guess a split point (first half = artist, second half =
    title) and commit to it. That guess fed directly into score_track_
    candidate's artist/title weights (80% of the ranking score), so for
    anything other than the exact "Artist Title" word order it was
    frequently WRONG and actively outranked the correct result with a
    plausible-looking but incorrect one.

    A single query has no reliable way to guess the true split point (an
    artist or a title can be any number of words), so rather than keep
    guessing, we deliberately leave both fields unset for multi-word
    unstructured queries. scorer.py falls back to whole-string and
    token-overlap matching against the raw query in that case, which is
    genuinely order-independent instead of one arbitrary order.
    """
    tokens = raw.split()
    if not tokens:
        return None, None, 0.0
    if len(tokens) == 1:
        # A single word is far more often a title than a full artist name.
        return None, tokens[0], 0.45
    return None, None, 0.0


def parse_search_query(raw: str, mode: str = "top") -> SearchRequest:
    """Parse a search box query into a SearchRequest.

    mode="top":   best-guess combined search (default). Explicit
                  "Artist - Title" delimiters are still honored with high
                  confidence; anything else is treated as free text (see
                  _classify_unstructured).
    mode="title": the UI told us this is a title-only search -- skip all
                  guessing, the whole query IS the title.
    mode="artist":the UI told us this is an artist-name search -- skip all
                  guessing, the whole query IS the artist. Callers should
                  route mode="artist" requests to ArtistResolver rather than
                  TrackResolver; this is still handled here so parser.py
                  stays the single source of truth for query parsing.
    """
    raw = (raw or "").strip()
    if not raw:
        return SearchRequest(raw="", mode=mode)

    if mode == "title":
        artist, title, confidence = None, raw, 1.0
    elif mode == "artist":
        artist, title, confidence = raw, None, 1.0
    else:
        artist, title = _looks_like_delimited_artist_title(raw)
        if artist and title:
            confidence = 0.95
        else:
            artist, title, confidence = _classify_unstructured(raw)

    artist_tokens = tokenize(artist or "")
    title_tokens = tokenize(title or "")
    return SearchRequest(
        raw=raw,
        mode=mode,
        artist=artist,
        title=title,
        artist_tokens=artist_tokens,
        title_tokens=title_tokens,
        normalized_artist=normalize_text(artist) if artist else None,
        normalized_title=normalize_text(title) if title else None,
        confidence=confidence,
    )
