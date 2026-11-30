# src/backend/lyrics/textclean.py
"""Title / artist cleanup for lyrics lookups.

Search results usually come back with video-style titles ("Song (Official
Video) [4K]", "Artist - Topic", "feat." credits ...). Lyrics databases index
the *plain* song title, so a literal lookup misses far more often than it
should. `title_variants` / `artist_variants` produce an ordered list of
progressively simpler spellings that providers can try one after another.
"""
import re
from typing import List

_NOISE_WORDS = (
    r"official(?:\s+\w+){0,3}", r"lyrics?(?:\s+video)?", r"music\s+video", r"video",
    r"audio", r"hd", r"hq", r"4k", r"1080p", r"visuali[sz]er", r"remaster(?:ed)?(?:\s+\d{4})?",
    r"\d{4}\s+remaster(?:ed)?", r"live(?:\s+.*)?", r"explicit", r"clean", r"karaoke(?:\s+version)?",
    r"instrumental", r"mono", r"stereo", r"radio\s+edit", r"single\s+version", r"album\s+version",
    r"with\s+lyrics", r"mit\s+text", r"sub(?:titulado)?(?:\s+\w+)?",
)
_NOISE_BRACKET = re.compile(
    r"[\(\[\{]\s*(?:" + "|".join(_NOISE_WORDS) + r")\s*[\)\]\}]", re.IGNORECASE
)
_FEAT_BRACKET = re.compile(r"[\(\[]\s*(?:feat|ft|featuring|with)\.?\s+[^\)\]]+[\)\]]", re.IGNORECASE)
_FEAT_TAIL = re.compile(r"\s+(?:feat|ft|featuring)\.?\s+.+$", re.IGNORECASE)
_ANY_BRACKET = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_DASH_SUFFIX = re.compile(
    r"\s+[-–—]\s+(?:(?:\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?|live.*|radio\s+edit|single\s+version|"
    r"album\s+version|mono|stereo|official.*|from\s+.*|bonus\s+track|deluxe.*)$",
    re.IGNORECASE,
)
_TOPIC = re.compile(r"\s*[-–—]\s*topic$|\s*vevo$|\s*official$", re.IGNORECASE)
_WS = re.compile(r"\s+")


def _squash(text: str) -> str:
    return _WS.sub(" ", text).strip(" -–—|·,")


def clean_title(title: str) -> str:
    t = title or ""
    t = _NOISE_BRACKET.sub(" ", t)
    t = _FEAT_BRACKET.sub(" ", t)
    t = _DASH_SUFFIX.sub("", t)
    t = _FEAT_TAIL.sub("", t)
    return _squash(t)


def title_variants(title: str) -> List[str]:
    """Ordered, de-duplicated spellings: as-given, cleaned, bracket-free."""
    raw = _squash(title or "")
    cleaned = clean_title(title)
    bare = _squash(_ANY_BRACKET.sub(" ", cleaned))
    out: List[str] = []
    for cand in (cleaned, raw, bare):
        if cand and cand.casefold() not in {o.casefold() for o in out}:
            out.append(cand)
    return out or [raw]


def clean_artist(artist: str) -> str:
    a = _TOPIC.sub("", artist or "")
    return _squash(a)


def artist_variants(artist: str) -> List[str]:
    """Full credit first, then just the lead artist ("A, B & C" -> "A")."""
    full = clean_artist(artist)
    out = [full] if full else []
    lead = re.split(r"\s*(?:,|&|;|\band\b|\bx\b|\bfeat\.?|\bft\.?|\bvs\.?|/)\s*", full, maxsplit=1, flags=re.IGNORECASE)[0]
    lead = _squash(lead)
    if lead and lead.casefold() not in {o.casefold() for o in out}:
        out.append(lead)
    return out or [_squash(artist or "")]
