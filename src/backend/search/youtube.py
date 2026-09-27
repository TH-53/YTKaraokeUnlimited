from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from .models import SearchRequest, TrackCandidate
from .normalizer import dedup_key
from .scorer import score_artist_match
from .sanitizer_bridge import parse_video_metadata


class YouTubeSearcher:
    def __init__(self, tools_dir=None):
        self.tools_dir = tools_dir

    def _ydl_options(self, limit: int) -> dict[str, Any]:
        opts = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "skip_download": True,
            "playlistend": limit,
        }
        if self.tools_dir:
            opts["ffmpeg_location"] = str(self.tools_dir)
        return opts

    @staticmethod
    def _queries(request: SearchRequest) -> list[str]:
        if request.artist and request.title:
            return [
                f'"{request.artist}" "{request.title}"',
                f"{request.artist} - {request.title}",
                f"{request.artist} {request.title} official",
            ]
        return [request.raw, f'"{request.raw}"']

    def _search_one(self, query: str, limit: int) -> list[dict]:
        """One query, one YoutubeDL instance. Kept per-call (rather than
        shared across queries) specifically so the queries below can run
        concurrently -- yt-dlp's YoutubeDL is not documented as safe to
        drive from multiple threads at once."""
        import yt_dlp
        with yt_dlp.YoutubeDL(self._ydl_options(limit)) as ydl:
            try:
                info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
            except Exception:
                return []
            return (info or {}).get("entries", []) or []

    def search(self, request: SearchRequest, limit: int = 8) -> list[TrackCandidate]:
        """Runs the query variants in parallel instead of one after another.
        Each `ytsearch` round-trip to YouTube is the dominant cost here, and
        the three variants are independent, so this turns roughly
        sum(latency) into roughly max(latency)."""
        seen: set[str] = set()
        candidates: list[TrackCandidate] = []
        queries = self._queries(request)

        with ThreadPoolExecutor(max_workers=len(queries)) as pool:
            futures = [pool.submit(self._search_one, query, limit) for query in queries]
            for future in as_completed(futures):
                for entry in future.result():
                    if len(candidates) >= limit:
                        continue
                    if not entry or not entry.get("id"):
                        continue
                    raw_title = entry.get("title", "")
                    channel = entry.get("uploader") or entry.get("channel") or ""
                    artist, title = parse_video_metadata(raw_title, channel)
                    key = dedup_key(artist, title)
                    if key in seen or not title:
                        continue
                    seen.add(key)
                    channel_score = score_artist_match(request.artist, channel) if request.artist else 0.5
                    candidates.append(TrackCandidate(
                        id=entry["id"],
                        url=f"https://www.youtube.com/watch?v={entry['id']}",
                        raw_title=raw_title,
                        artist=artist,
                        title=title,
                        channel=channel,
                        duration=entry.get("duration"),
                        thumbnail=(entry.get("thumbnails") or [{}])[-1].get("url", ""),
                        source="youtube",
                        source_quality=0.35 + 0.25 * channel_score,
                        is_official=channel_score >= 0.90,
                    ))

        return candidates[:limit]

    def channel_matches_artist(self, channel: str, artist: str) -> float:
        return score_artist_match(artist, channel)
