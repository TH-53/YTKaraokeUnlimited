from typing import Any, Optional
from .models import SearchRequest, TrackCandidate
from .normalizer import normalize_text


class YouTubeMusicSearcher:
    """Unauthenticated YouTube Music catalog search using ytmusicapi."""

    def __init__(self):
        self._client = None

    @property
    def client(self):
        if self._client is None:
            try:
                from ytmusicapi import YTMusic
            except ImportError as exc:
                raise RuntimeError(
                    "ytmusicapi is required for YouTube Music search. "
                    "Install dependencies from requirements.txt."
                ) from exc
            self._client = YTMusic()
        return self._client

    @staticmethod
    def _artist_name(item: dict[str, Any]) -> str:
        artists = item.get("artists") or []
        if artists:
            return ", ".join(a.get("name", "") for a in artists if a.get("name"))
        return item.get("artist", "") or ""

    @staticmethod
    def _thumbnail(item: dict[str, Any]) -> str:
        thumbs = item.get("thumbnails") or []
        return thumbs[-1].get("url", "") if thumbs else ""

    def search(self, request: SearchRequest, limit: int = 10) -> list[TrackCandidate]:
        query = request.raw
        if request.artist and request.title:
            query = f"{request.artist} {request.title}"
        results = self.client.search(query, filter="songs", limit=limit)
        candidates: list[TrackCandidate] = []
        for item in results or []:
            video_id = item.get("videoId")
            title = item.get("title") or ""
            if not video_id or not title:
                continue
            artist = self._artist_name(item)
            channel = artist
            # YT Music song results expose artist metadata rather than a Topic
            # uploader in all client versions. Treat the source as catalog-quality
            # but only mark Topic when the API explicitly provides it.
            category = normalize_text(str(item.get("category", "")))
            is_topic = "topic" in category or channel.casefold().endswith(" - topic")
            candidates.append(TrackCandidate(
                id=video_id,
                url=f"https://www.youtube.com/watch?v={video_id}",
                raw_title=title,
                artist=artist,
                title=title,
                channel=channel,
                duration=self._duration_seconds(item.get("duration_seconds")),
                thumbnail=self._thumbnail(item),
                source="ytmusic",
                source_quality=0.85,
                is_topic=is_topic,
                is_official=True,
            ))
        return candidates

    def search_artists(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Raw artist-channel search results for Artist Search mode's
        disambiguation step. Returns plain dicts (not TrackCandidate --
        these are channels, not songs)."""
        try:
            results = self.client.search(query, filter="artists", limit=limit)
        except Exception:
            return []
        out = []
        for item in results or []:
            browse_id = item.get("browseId")
            name = item.get("artist") or item.get("title") or ""
            if not browse_id or not name:
                continue
            out.append({
                "id": browse_id,
                "name": name,
                "thumbnail": self._thumbnail(item),
                "subscribers": item.get("subscribers", "") or "",
            })
        return out

    def get_artist_songs(self, channel_id: str, limit: Optional[int] = None) -> list[TrackCandidate]:
        """Every song ytmusicapi will give us for one resolved artist
        channel. Tries the artist's full "all songs" playlist first (via
        get_artist()["songs"]["browseId"]) and falls back to the shorter
        top-songs preview embedded directly in get_artist() if that fails --
        ytmusicapi's schema for this has shifted across versions, so this is
        deliberately defensive rather than assuming one exact shape.
        """
        try:
            info = self.client.get_artist(channel_id) or {}
        except Exception:
            return []

        artist_name = info.get("name") or ""
        songs_section = info.get("songs") or {}
        entries = list(songs_section.get("results") or [])

        playlist_id = songs_section.get("browseId")
        if playlist_id:
            try:
                playlist = self.client.get_playlist(playlist_id, limit=limit or 500)
                full_tracks = (playlist or {}).get("tracks")
                if full_tracks:
                    entries = full_tracks
            except Exception:
                pass  # keep the top-songs preview already in `entries`

        candidates: list[TrackCandidate] = []
        for item in entries:
            video_id = item.get("videoId")
            title = item.get("title") or ""
            if not video_id or not title:
                continue
            artist = self._artist_name(item) or artist_name
            candidates.append(TrackCandidate(
                id=video_id,
                url=f"https://www.youtube.com/watch?v={video_id}",
                raw_title=title,
                artist=artist,
                title=title,
                channel=artist,
                duration=self._duration_seconds(item.get("duration_seconds")),
                thumbnail=self._thumbnail(item),
                source="ytmusic",
                source_quality=0.85,
                is_topic=True,
                is_official=True,
                confidence=1.0,
            ))
            if limit and len(candidates) >= limit:
                break
        return candidates

    @staticmethod
    def _duration_seconds(value):
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None
