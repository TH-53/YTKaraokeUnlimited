# src/backend/lyrics/providers/youtube_subtitles.py
"""The video's own subtitle track (uploader-provided or YouTube auto-captions).

Official lyric videos and many karaoke uploads carry decent captions; auto-
captions of sung audio are error-prone. Either way this is a *fallback*: the
pipeline ranks it below every dedicated lyrics source and only picks it when
nothing else was accepted -- or when the user selects it explicitly for a song.
Cue times are anchored to the original audio, so they still give the forced
aligner useful line anchors.
"""
import logging
import re
from typing import List, Optional, Tuple

from ..models import LyricsLine, LyricsResult
from .base import LyricsProvider, LyricsRequest

logger = logging.getLogger(__name__)

_NOISE = re.compile(r"\[[^\]]*\]|\([^)]*(music|applause|laughter|instrumental)[^)]*\)|[♪♫♬]+|>>+", re.I)


def clean_caption_text(text: str) -> str:
    return re.sub(r"\s+", " ", _NOISE.sub(" ", text or "")).strip()


def pick_track(info: dict) -> Tuple[Optional[dict], bool, Optional[str]]:
    """(json3 track, is_auto_generated, language). Manual subtitles beat
    auto-captions; the video's own language beats English beats anything."""
    lang = (info.get("language") or "").split("-")[0].lower() or None
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}

    def json3(tracks):
        return next((t for t in tracks or [] if t.get("ext") == "json3"), None)

    prefs = [l for l in (lang, "en") if l]
    for source, is_auto in ((manual, False), (auto, True)):
        keys = list(source)
        ordered: List[str] = []
        for p in prefs:
            ordered += [k for k in keys if k.lower() == f"{p}-orig"]          # original-language track first
            ordered += [k for k in keys if k.lower() == p or k.lower().startswith(p + "-")]
        if not is_auto:
            ordered += keys                                        # any manual language beats nothing
        for key in ordered:
            track = json3(source.get(key))
            if track:
                return track, is_auto, key.split("-")[0].lower()
    return None, False, None


def parse_json3(data: dict) -> List[LyricsLine]:
    events = [e for e in (data or {}).get("events", []) if e.get("segs")]
    lines: List[LyricsLine] = []
    for ev in events:
        text = clean_caption_text("".join(s.get("utf8", "") for s in ev["segs"]))
        if not text:
            continue
        start = float(ev.get("tStartMs", 0)) / 1000.0
        end = start + float(ev.get("dDurationMs", 0)) / 1000.0
        if lines and lines[-1].text == text:                       # rolling auto-caption windows repeat lines
            continue
        lines.append(LyricsLine(text=text, start=round(start, 3), end=round(end, 3)))
    for cur, nxt in zip(lines, lines[1:]):                          # never overlap the next cue
        if cur.end is None or cur.end > nxt.start:
            cur.end = nxt.start
    return lines


class YouTubeSubtitlesProvider(LyricsProvider):
    name = "youtube_subtitles"

    def is_available(self, request: LyricsRequest) -> bool:
        return bool(request.video_id)

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        if not request.video_id:
            return None
        try:
            import requests
            import yt_dlp
        except ImportError:
            return None
        opts = {"quiet": True, "no_warnings": True, "skip_download": True}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={request.video_id}", download=False)
            track, is_auto, lang = pick_track(info or {})
            if not track:
                return None
            lines = parse_json3(requests.get(track["url"], timeout=10).json())
        except Exception as exc:
            logger.info(f"[youtube_subtitles] unavailable: {exc!r}")
            return None
        if len(lines) < 4:
            return None
        logger.info(f"[youtube_subtitles] {'auto-captions' if is_auto else 'uploaded subtitles'} ({lang}), {len(lines)} cues")
        return LyricsResult(source=self.name, artist=request.artist, title=request.title,
                            lines=lines, is_line_synced=True)
