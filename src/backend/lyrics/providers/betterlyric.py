# src/backend/lyrics/providers/betterlyric.py
import re
from typing import List, Optional
from xml.etree import ElementTree as ET

import requests

from ..models import LyricsLine, LyricsResult, LyricsWord
from .base import LyricsProvider, LyricsRequest

_TTML_NS = {"tt": "http://www.w3.org/ns/ttml"}
_CLOCK_RE = re.compile(r'^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$')  # [H:]MM:SS(.ms)


def _parse_ttml_clock(value: str) -> Optional[float]:
    """TTML timestamps are usually HH:MM:SS.mmm; some sources emit bare seconds
    like '12.34s'. Handle both rather than assuming one format."""
    if not value:
        return None
    value = value.strip()
    if value.endswith("s"):
        try:
            return float(value[:-1])
        except ValueError:
            return None
    match = _CLOCK_RE.match(value)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    total = int(minutes or 0) * 60 + float(seconds)
    if hours:
        total += int(hours) * 3600
    return round(total, 3)


class BetterLyricProvider(LyricsProvider):
    """BetterLyrics (lyrics-api.boidu.dev) serves Apple-Music-style TTML with
    real per-word <span begin="" end=""> timing. When this hits, it's the best
    source in the whole chain for word-by-word alignment -- no forced alignment
    against the audio is even needed, since the timing came from a human-curated
    Apple Music sync.
    """

    name = "betterlyric"
    BASE_URL = "https://lyrics-api.boidu.dev"

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        try:
            res = requests.get(
                f"{self.BASE_URL}/getLyrics",
                params={
                    "title": request.title,
                    "artist": request.artist,
                    "album": request.album or "",
                    "duration": request.duration or "",
                },
                timeout=6,
            )
            if res.status_code != 200:
                return None
            body = res.text
        except Exception:
            return None

        if not body or "<tt" not in body:
            return None

        try:
            lines = self._parse_ttml(body)
        except ET.ParseError:
            return None

        if not lines:
            return None

        return LyricsResult(
            source=self.name,
            artist=request.artist,   # BetterLyric's API doesn't reliably echo metadata
            title=request.title,     # back; content-sanity checking gates this providers.
            lines=lines,
            is_word_synced=True,
            is_line_synced=True,
        )

    @staticmethod
    def _parse_ttml(xml_text: str) -> List[LyricsLine]:
        root = ET.fromstring(xml_text)
        lines: List[LyricsLine] = []

        for p in root.iter("{http://www.w3.org/ns/ttml}p"):
            line_begin = _parse_ttml_clock(p.get("begin", ""))
            line_end = _parse_ttml_clock(p.get("end", ""))
            words: List[LyricsWord] = []
            spans = list(p.iter("{http://www.w3.org/ns/ttml}span"))

            if spans:
                for span in spans:
                    # Background-vocal spans (ttm:role="x-bg") are real audio but
                    # not the "main" line -- keep them, just don't let them break
                    # word ordering for the primary alignment track.
                    text = "".join(span.itertext()).strip()
                    if not text:
                        continue
                    w_start = _parse_ttml_clock(span.get("begin", "")) or line_begin
                    w_end = _parse_ttml_clock(span.get("end", "")) or line_end
                    if w_start is None:
                        continue
                    words.append(LyricsWord(text=text, start=w_start, end=w_end or w_start))
                full_text = " ".join(w.text for w in words)
            else:
                full_text = "".join(p.itertext()).strip()

            if not full_text:
                continue
            if line_begin is None:
                # No line-level begin attribute but we do have word timing --
                # derive it instead of dropping the line.
                line_begin = words[0].start if words else 0.0

            lines.append(LyricsLine(text=full_text, start=line_begin, end=line_end, words=words))

        return lines
