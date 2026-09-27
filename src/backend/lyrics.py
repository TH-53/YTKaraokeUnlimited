import requests
import re
import unicodedata
from typing import Optional, List, Dict, Any


def normalize_text(text: str) -> str:
    """Removes diacritics/accents to unify search tokens across languages."""
    nfkd = unicodedata.normalize('NFKD', text)
    return "".join([c for c in nfkd if not unicodedata.combining(c)])


class LyricsService:
    BASE_URL = "https://lrclib.net/api"

    def fetch_lyrics(self, track_name: str, artist_name: str, duration: Optional[int] = None) -> Dict[str, Any]:
        """
        Fetches synced lyrics from LRCLIB across multiple fallback endpoints.
        Returns a dictionary with 'syncedLyrics', 'lyrics' (parsed line objects),
        and LRCLIB metadata, or an empty dict {} if not found.
        """
        clean_track = re.sub(r'\(.*?\)|\[.*?\]', '', track_name).strip()
        norm_track = normalize_text(clean_track)
        norm_artist = normalize_text(artist_name)

        search_candidates = []

        # 1. Exact match query
        params_exact = {"track_name": clean_track, "artist_name": artist_name}
        if duration:
            params_exact["duration"] = int(duration)
        search_candidates.append(("/get", params_exact))

        # 2. Search endpoint with artist + track
        search_candidates.append(("/search", {"q": f"{clean_track} {artist_name}"}))

        # 3. Search endpoint with normalized artist + track
        if norm_track != clean_track or norm_artist != artist_name:
            search_candidates.append(("/search", {"q": f"{norm_track} {norm_artist}"}))

        # 4. Broad search endpoint with track title only
        search_candidates.append(("/search", {"q": clean_track}))
        if norm_track != clean_track:
            search_candidates.append(("/search", {"q": norm_track}))

        for endpoint, params in search_candidates:
            try:
                res = requests.get(f"{self.BASE_URL}{endpoint}", params=params, timeout=5)
                if res.status_code == 200:
                    data = res.json()
                    # Handle dict responses from /get and list responses from /search
                    results = data if isinstance(data, list) else [data]
                    for item in results:
                        if isinstance(item, dict) and item.get("syncedLyrics"):
                            parsed = self.parse_lrc(item["syncedLyrics"])
                            if parsed:
                                item_copy = dict(item)
                                item_copy["lyrics"] = parsed
                                return item_copy
            except Exception:
                continue

        return {}

    @staticmethod
    def parse_lrc(lrc_text: str) -> List[Dict[str, Any]]:
        """Parses LRC format timestamps into structured dictionaries."""
        if not lrc_text:
            return []

        pattern = re.compile(r'\[(\d{2}):(\d{2})\.(\d{2,3})\](.*)')
        parsed_lyrics = []

        for line in lrc_text.splitlines():
            match = pattern.match(line.strip())
            if match:
                minutes, seconds, hundredths, text = match.groups()
                sec_val = int(minutes) * 60 + int(seconds)
                frac_val = int(hundredths) / (100 if len(hundredths) == 2 else 1000)
                timestamp = round(sec_val + frac_val, 3)
                clean_text = text.strip()
                if clean_text:
                    parsed_lyrics.append({"time": timestamp, "text": clean_text})

        return parsed_lyrics