import re
import unicodedata


_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)


def strip_diacritics(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c))


def normalize_text(text: str) -> str:
    """Normalize user/search text without destroying word boundaries."""
    text = strip_diacritics(text).casefold()
    text = text.replace("&", " and ")
    text = _NON_ALNUM_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def normalize_for_match(text: str) -> str:
    return normalize_text(text)


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    return normalized.split() if normalized else []


def compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", strip_diacritics(text).casefold())


def dedup_key(artist: str, title: str) -> str:
    return f"{compact(artist)}::{compact(title)}"


def normalized_similarity(a: str, b: str) -> float:
    """Return a 0..1 fuzzy similarity; works with or without thefuzz installed."""
    a_n, b_n = normalize_for_match(a), normalize_for_match(b)
    if not a_n or not b_n:
        return 0.0
    if a_n == b_n:
        return 1.0
    try:
        from thefuzz import fuzz
        return fuzz.ratio(a_n, b_n) / 100.0
    except ImportError:
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a_n, b_n).ratio()


def token_overlap_score(a: str, b: str) -> float:
    """Order-independent similarity between two strings, as the overlap of
    their normalized word sets.

    Used for free-text queries where we deliberately don't know which words
    are the artist and which are the title (see parser.py) -- unlike
    normalized_similarity (character-level ratio, order-sensitive),
    reordering "queen bohemian rhapsody" -> "bohemian rhapsody queen" barely
    moves this score, since it only cares whether the same words show up on
    both sides, not in what order.

    Weighted toward containment (how much of the SMALLER set is found in the
    other) rather than pure Jaccard, so a candidate's longer combined
    "artist + title" string isn't penalized just for having a couple of
    extra words the free-text query didn't include.
    """
    a_tokens, b_tokens = set(tokenize(a)), set(tokenize(b))
    if not a_tokens or not b_tokens:
        return 0.0
    intersection = len(a_tokens & b_tokens)
    if intersection == 0:
        return 0.0
    containment = intersection / min(len(a_tokens), len(b_tokens))
    jaccard = intersection / len(a_tokens | b_tokens)
    return 0.6 * containment + 0.4 * jaccard
