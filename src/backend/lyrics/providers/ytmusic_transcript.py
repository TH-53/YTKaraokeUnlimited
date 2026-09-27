# src/backend/lyrics/providers/ytmusic_transcript.py
from typing import Optional

from ..models import LyricsLine, LyricsResult
from .base import LyricsProvider, LyricsRequest


class YTMusicTranscriptProvider(LyricsProvider):
    """Last stop before full Whisper generation: pull the video's own
    (auto-generated or uploader-provided) timed-text track via yt-dlp. This is
    genuinely lower quality than any dedicated lyrics source -- auto-captions
    mis-transcribe constantly, especially on sung audio -- but it still gives
    line-level timing anchors that make forced alignment much more accurate
    than transcribing the isolated vocal stem from silence, since caption
    cues are anchored to the *original mixed* audio and roughly track the
    song structure even when individual words are wrong.
    """

    name = "ytmusic_transcript"

    def is_available(self, request: LyricsRequest) -> bool:
        return bool(request.video_id)

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        if not request.video_id:
            return None
        try:
            import yt_dlp
        except ImportError:
            return None

        video_url = f"https://www.youtube.com/watch?v={request.video_id}"
        opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en", "a.en"],
            "subtitlesformat": "json3",
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(video_url, download=False)
        except Exception:
            return None

        subs = (info.get("automatic_captions") or {}).get("en") or (info.get("subtitles") or {}).get("en")
        if not subs:
            return None

        json3_track = next((t for t in subs if t.get("ext") == "json3"), None)
        if not json3_track:
            return None

        try:
            import requests
            res = requests.get(json3_track["url"], timeout=8)
            track_data = res.json()
        except Exception:
            return None

        lines = []
        for event in track_data.get("events", []):
            segs = event.get("segs")
            if not segs:
                continue
            text = "".join(s.get("utf8", "") for s in segs).strip()
            if not text or text == "\n":
                continue
            start = event.get("tStartMs", 0) / 1000
            dur = event.get("dDurationMs", 0) / 1000
            lines.append(LyricsLine(text=text, start=start, end=start + dur))

        if not lines:
            return None

        return LyricsResult(
            source=self.name,
            artist=request.artist,
            title=request.title,
            lines=lines,
            is_line_synced=True,
        )
