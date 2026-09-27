import re
from .search.normalizer import normalize_text, dedup_key

# Ported from the old program's sanitizer.py. The rewrite dropped this step
# entirely -- parse_artist_and_title() used to split a CLEANED title, but the
# current version splits the raw YouTube title directly. That means junk
# like "(Official Video)" or "[4K Remastered]" ends up baked into the title
# everywhere downstream: it drags down score_title_match's fuzzy comparison
# against clean provider metadata, it breaks de-duplication between two
# results that are really the same upload with slightly different
# decoration (dedup_key() compacts each string separately, so the junk
# doesn't cancel out), it leaks into the karaoke-resolver's search query
# text, and it changes the on-disk cache folder name -- so the same song can
# end up "generated" twice under two different folder names depending on
# which upload's title text happened to include what decoration.
# The old program's list matched one decoration per bracket ("(Official
# Video)", "[HD]", ...) individually. Real YouTube titles often combine
# several into one bracket -- "[4K Remastered]", "(Official Video - HD)" --
# which no single anchored pattern in that list actually covers, since each
# one expects the bracket's content to start with its exact keyword. Instead
# of enumerating every combination, strip an ENTIRE bracketed group whenever
# it contains any noise keyword anywhere inside it; this generalizes to
# combinations for free and is what actually fixes "[4K Remastered]".
_BRACKET_RE = re.compile(r"[\(\[][^\(\)\[\]]*[\)\]]")
_NOISE_KEYWORDS_RE = re.compile(
    r"(?i)\b("
    r"official|music\s*video|lyric\s*video|lyrics?|audio|visualizer|"
    r"hd|4k|8k|remaster(ed)?|live(\s*at)?|explicit|clean|m/?v"
    r")\b"
)
# A handful of these also show up unbracketed at the end of a title.
_UNBRACKETED_PATTERNS = [
    r"(?i)official\s*video",
    r"(?i)official\s*audio",
]


def _strip_noise_bracket(match: re.Match) -> str:
    content = match.group(0)
    return "" if _NOISE_KEYWORDS_RE.search(content) else content


def clean_title(raw_title: str) -> str:
    """Strip common YouTube title decoration ("(Official Video)",
    "[4K Remastered]", etc.) before it gets split, scored, or used as a
    cache key anywhere."""
    cleaned = raw_title or ""
    cleaned = _BRACKET_RE.sub(_strip_noise_bracket, cleaned)
    for pattern in _UNBRACKETED_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned)
    # Only trim whitespace/dashes/underscores left dangling by a removed
    # bracket group -- NOT '[]()' themselves, since a genuine unmatched
    # bracket in the real title (rare, but possible) would otherwise get
    # silently mangled into an unbalanced fragment.
    return cleaned.strip(" -|_")


def _clean_channel_name(channel: str) -> str:
    """A "- Topic" / "VEVO" suffixed channel name is only used as the
    artist fallback when a title has no delimiter -- strip those the same
    way the old program did, so it doesn't leak into the shown/scored
    artist name."""
    cleaned = re.sub(r"(?i)\s*-\s*topic\s*$", "", channel or "")
    cleaned = re.sub(r"(?i)vevo\s*$", "", cleaned)
    return cleaned.strip()


def parse_artist_and_title(raw_title: str, channel: str = "") -> tuple[str, str]:
    """Parse common YouTube metadata forms into artist/title."""
    raw_title = clean_title((raw_title or "").strip())
    channel = _clean_channel_name((channel or "").strip())
    for delimiter in (" - ", " – ", " — "):
        if delimiter in raw_title:
            artist, title = raw_title.split(delimiter, 1)
            if artist.strip() and title.strip():
                return artist.strip(), title.strip()
    return channel or "Unknown Artist", raw_title


def get_dedup_key(artist: str, title: str) -> str:
    return dedup_key(artist, title)


def get_folder_name(artist: str, title: str) -> str:
    def clean(value: str) -> str:
        value = re.sub(r'[<>:"/\\|?*]', "", value or "")
        value = re.sub(r"\s+", " ", value).strip()
        return value.replace(" ", "_") or "Unknown"
    return f"{clean(artist)}_-_{clean(title)}"
