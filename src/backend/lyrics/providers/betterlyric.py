# src/backend/lyrics/providers/betterlyric.py
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import requests

from ..models import LyricsLine, LyricsResult, LyricsWord
from ..textclean import artist_variants, title_variants
from .base import LyricsProvider, LyricsRequest

logger = logging.getLogger(__name__)

_NS_TT = "{http://www.w3.org/ns/ttml}"
_NS_TTM = "{http://www.w3.org/ns/ttml#metadata}"
_CLOCK_RE = re.compile(r'^(?:(\d+):)?(\d+):(\d+(?:[.,]\d+)?)$')  # [H:]MM:SS(.ms)
_OFFSET_RE = re.compile(r'^(\d+(?:\.\d+)?)(ms|s|m|h)$')


def _parse_ttml_clock(value: Optional[str]) -> Optional[float]:
    """TTML clock values: HH:MM:SS.mmm, MM:SS.mmm, '12.34s', '1200ms' or bare seconds."""
    if not value:
        return None
    value = value.strip()
    m = _OFFSET_RE.match(value)
    if m:
        num, unit = float(m.group(1)), m.group(2)
        return round(num * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit], 3)
    m = _CLOCK_RE.match(value)
    if m:
        hours, minutes, seconds = m.groups()
        total = int(minutes) * 60 + float(seconds.replace(",", "."))
        if hours:
            total += int(hours) * 3600
        return round(total, 3)
    try:
        return round(float(value), 3)
    except ValueError:
        return None


def _extract_ttml(body: str) -> Optional[str]:
    """The API answers with JSON ({"ttml": "<tt ...>"} or {"lyrics": "..."}) on
    its current endpoints, but older/other deployments return raw XML.
    Handle both instead of assuming one (feeding the JSON string straight into
    an XML parser always raises ParseError)."""
    body = (body or "").strip()
    if not body:
        return None
    if body.startswith("{") or body.startswith("["):
        try:
            data = json.loads(body)
        except ValueError:
            return None
        if isinstance(data, dict):
            for key in ("ttml", "lyrics", "data", "result"):
                val = data.get(key)
                if isinstance(val, str) and "<tt" in val:
                    return val
                if isinstance(val, dict):
                    inner = val.get("ttml") or val.get("lyrics")
                    if isinstance(inner, str) and "<tt" in inner:
                        return inner
        return None
    return body if "<tt" in body else None


class _Piece:
    """One timed fragment (a syllable, or a whole word) in document order."""
    __slots__ = ("text", "start", "end", "bg", "lead_ws", "trail_ws")

    def __init__(self, text, start, end, bg, lead_ws, trail_ws):
        self.text, self.start, self.end, self.bg = text, start, end, bg
        self.lead_ws, self.trail_ws = lead_ws, trail_ws


def _walk(node, bg: bool, out: List[Any]) -> None:
    """Flatten a <p> into ordered events: ("ws",) for whitespace between
    fragments and ("piece", _Piece). Nested <span ttm:role="x-bg"> wrappers
    mark everything inside them as background vocals; wrapper spans are never
    emitted as words themselves (the old parser iterated *every* descendant
    span, so a bg wrapper duplicated its children's text)."""
    child_spans = [c for c in node if c.tag == f"{_NS_TT}span"]
    if node.text and (child_spans or node.tag == f"{_NS_TT}p"):
        _emit_text(node.text, bg, out)
    for child in node:
        if child.tag != f"{_NS_TT}span":
            if child.tail:
                _emit_text(child.tail, bg, out)
            continue
        role = child.get(f"{_NS_TTM}role", "")
        child_bg = bg or role == "x-bg"
        if any(g.tag == f"{_NS_TT}span" for g in child):
            _walk(child, child_bg, out)
        else:
            raw = "".join(child.itertext())
            stripped = raw.strip()
            if stripped:
                out.append(("piece", _Piece(
                    stripped,
                    _parse_ttml_clock(child.get("begin")),
                    _parse_ttml_clock(child.get("end")),
                    child_bg,
                    raw[:1].isspace(),
                    raw[-1:].isspace(),
                )))
            elif raw:
                out.append(("ws",))
        if child.tail:
            _emit_text(child.tail, bg, out)


def _emit_text(text: str, bg: bool, out: List[Any]) -> None:
    if text.strip():
        # Loose (untimed) text directly inside <p>: keep it, timing is filled in later.
        out.append(("piece", _Piece(text.strip(), None, None, bg, text[:1].isspace(), text[-1:].isspace())))
    elif text:
        out.append(("ws",))


def _assemble(events: List[Any]) -> Tuple[List[LyricsWord], List[LyricsWord]]:
    """Merge syllable fragments into words: fragments with no whitespace
    between them belong to one word ("Hel"+"lo" -> "Hello"), exactly as Apple
    Music renders them. Returns (lead_words, background_words)."""
    lead: List[LyricsWord] = []
    back: List[LyricsWord] = []
    cur: Dict[str, Any] = {}

    def flush():
        nonlocal cur
        if cur:
            word = LyricsWord(
                text="".join(cur["texts"]),
                start=cur["start"] if cur["start"] is not None else -1.0,
                end=cur["end"] if cur["end"] is not None else -1.0,
            )
            (back if cur["bg"] else lead).append(word)
            cur = {}

    for ev in events:
        if ev[0] == "ws":
            flush()
            continue
        piece: _Piece = ev[1]
        if cur and (cur["bg"] != piece.bg or piece.lead_ws):
            flush()
        if not cur:
            cur = {"texts": [], "start": None, "end": None, "bg": piece.bg}
        cur["texts"].append(piece.text)
        if piece.start is not None and cur["start"] is None:
            cur["start"] = piece.start
        if piece.end is not None:
            cur["end"] = piece.end
        elif piece.start is not None:
            cur["end"] = piece.start
        if piece.trail_ws:
            flush()
    flush()
    return lead, back


def _fill_missing_times(words: List[LyricsWord], line_start: Optional[float], line_end: Optional[float]) -> List[LyricsWord]:
    """Words without their own timing (-1) borrow it by spreading evenly
    across the gap between their timed neighbours / the line window."""
    if not words:
        return words
    known = [w for w in words if w.start >= 0]
    if not known:
        if line_start is None:
            return []
        end = line_end if line_end is not None and line_end > line_start else line_start + 0.4 * len(words)
        step = (end - line_start) / len(words)
        return [LyricsWord(w.text, round(line_start + i * step, 3), round(line_start + (i + 1) * step, 3))
                for i, w in enumerate(words)]
    i = 0
    while i < len(words):
        if words[i].start >= 0:
            i += 1
            continue
        j = i
        while j < len(words) and words[j].start < 0:
            j += 1
        left = words[i - 1].end if i > 0 else (line_start if line_start is not None else words[j].start - 0.4 * (j - i))
        right = words[j].start if j < len(words) else (line_end if line_end is not None else left + 0.4 * (j - i))
        right = max(right, left + 0.05 * (j - i))
        step = (right - left) / (j - i)
        for k in range(i, j):
            words[k] = LyricsWord(words[k].text, round(left + (k - i) * step, 3), round(left + (k - i + 1) * step, 3))
        i = j
    for k, w in enumerate(words):
        if w.end < w.start:
            words[k] = LyricsWord(w.text, w.start, w.start + 0.05)
    return words


def _strip_parens(words: List[LyricsWord]) -> List[LyricsWord]:
    """Apple wraps background vocals in "(...)"; the UI styles them itself."""
    if not words:
        return words
    first, last = words[0], words[-1]
    words[0] = LyricsWord(first.text.lstrip("("), first.start, first.end, first.confidence)
    words[-1] = LyricsWord(words[-1].text.rstrip(")"), words[-1].start, words[-1].end, words[-1].confidence)
    return [w for w in words if w.text]


class BetterLyricProvider(LyricsProvider):
    """BetterLyrics (lyrics-api.boidu.dev) serves Apple-Music-style TTML with
    per-syllable timing, background-vocal tracks and duet agents. When this
    hits it is the best source in the chain: no forced alignment is needed and
    lead/backing vocals come already separated."""

    name = "betterlyric"
    BASE_URL = "https://lyrics-api.boidu.dev"
    ENDPOINTS = ("/getLyrics", "/ttml/getLyrics")

    @staticmethod
    def _params(title: str, artist: str, album: str, duration: Optional[float]) -> Dict[str, Any]:
        # Only the short names the public clients use. Extra (long-form) parameters make the
        # query count as "uncached" and the API answers 401 "API key required" -- that silently
        # disabled this source for every song.
        params: Dict[str, Any] = {"s": title, "a": artist}
        if album:
            params["al"] = album
        if duration:
            params["d"] = int(round(duration))
        return params

    def _request_ttml(self, params: Dict[str, Any]) -> Optional[str]:
        for endpoint in self.ENDPOINTS:
            try:
                res = requests.get(f"{self.BASE_URL}{endpoint}", params=params, timeout=8)
            except Exception as e:
                logger.debug("[betterlyric] %s failed: %r", endpoint, e)
                continue
            if res.status_code != 200:
                if res.status_code in (401, 403):
                    logger.info("[betterlyric] %s answered %s: %s", endpoint, res.status_code, res.text[:120])
                continue
            ttml = _extract_ttml(res.text)
            if ttml:
                return ttml
        return None

    def fetch(self, request: LyricsRequest) -> Optional[LyricsResult]:
        ttml = None
        # Try the cleaned title first, then the literal one; full artist credit,
        # then lead artist only. Capped at a handful of requests.
        attempts = 0
        for title in title_variants(request.title)[:2]:
            for artist in artist_variants(request.artist)[:2]:
                if attempts >= 3:
                    break
                attempts += 1
                ttml = self._request_ttml(self._params(title, artist, request.album or "", request.duration))
                if ttml:
                    break
            if ttml:
                break
        if not ttml:
            return None

        try:
            lines = self._parse_ttml(ttml)
        except ET.ParseError:
            return None
        if not lines:
            return None

        with_words = sum(1 for l in lines if l.words)
        return LyricsResult(
            source=self.name,
            artist=request.artist,   # the API does not echo metadata back, so the
            title=request.title,     # pipeline gates this source on content sanity
            lines=lines,
            is_word_synced=with_words >= 0.8 * len(lines),
            is_line_synced=True,
            duration_hint=None,
        )

    @staticmethod
    def _parse_ttml(xml_text: str) -> List[LyricsLine]:
        root = ET.fromstring(xml_text.strip())
        lines: List[LyricsLine] = []

        for p in root.iter(f"{_NS_TT}p"):
            line_begin = _parse_ttml_clock(p.get("begin"))
            line_end = _parse_ttml_clock(p.get("end"))
            agent = p.get(f"{_NS_TTM}agent")

            events: List[Any] = []
            _walk(p, False, events)
            lead, back = _assemble(events)

            if not lead and not back:
                continue

            timed = [w.start for w in lead + back if w.start >= 0]
            if line_begin is None and timed:
                line_begin = min(timed)
            if line_begin is None:
                continue
            lead = _fill_missing_times(lead, line_begin, line_end)
            back = _fill_missing_times(back, line_begin, line_end)
            back = _strip_parens(back)

            if lead:
                end = line_end if line_end is not None else lead[-1].end
                text = " ".join(w.text for w in lead)
            else:
                end = line_end if line_end is not None else back[-1].end
                text = ""
            # Apple lines with only one untimed blob (line-level sync): drop the
            # fake per-word spread so postprocess can estimate it properly.
            has_real_timing = any(
                _parse_ttml_clock(s.get("begin")) is not None for s in p.iter(f"{_NS_TT}span")
            )
            if not has_real_timing:
                lead, back = [], []
                text = text or "".join(p.itertext()).strip()
            lines.append(LyricsLine(
                text=text, start=line_begin, end=end, words=lead, bg_words=back, agent=agent,
            ))

        lines.sort(key=lambda l: l.start)
        return lines
