import re
from typing import Tuple

CLEAN_PATTERNS = [
    r"(?i)\(official\s*(music\s*)?video\)",
    r"(?i)\[official\s*(music\s*)?video\]",
    r"(?i)\(lyric\s*video\)",
    r"(?i)\[lyric\s*video\]",
    r"(?i)\(lyrics?\)",
    r"(?i)\[lyrics?\]",
    r"(?i)\(official\s*audio\)",
    r"(?i)\[official\s*audio\]",
    r"(?i)\(audio\)",
    r"(?i)\[audio\]",
    r"(?i)\(hd\)",
    r"(?i)\[hd\]",
    r"(?i)\(4k\)",
    r"(?i)\[4k\]",
    r"(?i)\(remastered.*?\)",
    r"(?i)\[remastered.*?\]",
    r"(?i)\(live\s*at.*?\)",
    r"(?i)\[live\s*at.*?\]",
    r"(?i)\(live.*?\)",
    r"(?i)\[live.*?\]",
    r"(?i)\(visualizer\)",
    r"(?i)\[visualizer\]",
    r"(?i)official\s*video",
    r"(?i)official\s*audio",
]


def sanitize_filename(name: str) -> str:
    """Strip illegal OS filename characters."""
    return re.sub(r'[<>:"/\\|?*]', '', name).strip()

def get_folder_name(artist: str, title: str) -> str:
    """Generate a consistent, OS-safe folder name for cache matching."""
    clean_artist = sanitize_filename(artist)
    clean_title = sanitize_filename(title)
    return f"{clean_artist} - {clean_title}".replace(" ", "_")

def sanitize_title(raw_title: str) -> str:
    clean = raw_title
    for pattern in CLEAN_PATTERNS:
        clean = re.sub(pattern, "", clean)
    return clean.strip(" -|_")

def parse_artist_and_title(raw_title: str, channel_name: str = "") -> Tuple[str, str]:
    cleaned = sanitize_title(raw_title)

    for separator in [" - ", " – ", " — ", " : "]:
        if separator in cleaned:
            parts = cleaned.split(separator, 1)
            return parts[0].strip(), parts[1].strip()

    artist = channel_name.replace("- Topic", "").replace("VEVO", "").strip()
    return (artist if artist else "Unknown Artist"), cleaned

def get_dedup_key(artist: str, title: str) -> str:
    clean_a = re.sub(r'[^a-zA-Z0-9]', '', artist.lower())
    clean_t = re.sub(r'[^a-zA-Z0-9]', '', title.lower())
    return f"{clean_a}_{clean_t}"