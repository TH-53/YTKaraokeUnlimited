# src/backend/lyrics/wordsync.py
"""
Parsers for the two free *word-level* lyric formats that Asian streaming
services serve without any login:

  KRC (KuGou)      [lineStartMs,lineDurMs]<offsetMs,durMs,0>word<...>word
                   word offsets are relative to the line start; the payload is
                   base64( "krc1" + XOR(zlib(text)) ).
  YRC (NetEase)    [lineStartMs,lineDurMs](startMs,durMs,0)word(...)word
                   word times are absolute.

Both formats time *syllables* ("Hel" "lo"), so `merge_syllables` glues them
back into words for display. Also contains `timing_sanity`, used by the
pipeline to refuse word timing that is obviously garbage (so a bad source can
never beat a good forced alignment).
"""
import base64
import re
import zlib
from typing import List, Optional, Tuple

from .models import LyricsLine, LyricsResult, LyricsWord, join_words

_KRC_KEY = bytes([64, 71, 97, 119, 94, 50, 116, 71, 81, 54, 49, 45, 206, 210, 110, 105])
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

_LINE_HEADER = re.compile(r"^\[(\d+),(\d+)\](.*)$")
_KRC_UNIT = re.compile(r"<(\d+),(\d+),-?\d+>")
_YRC_UNIT = re.compile(r"\((\d+),(\d+),-?\d+\)")

Unit = Tuple[str, float, float]            # (text, start_s, end_s)


# --------------------------------------------------------------------------- #
# KRC container
# --------------------------------------------------------------------------- #

def decode_krc(payload_b64: str) -> str:
    raw = base64.b64decode(payload_b64)
    if raw[:4] == b"krc1":
        raw = raw[4:]
    decrypted = bytes(b ^ _KRC_KEY[i % len(_KRC_KEY)] for i, b in enumerate(raw))
    return zlib.decompress(decrypted).decode("utf-8-sig", errors="ignore")


def encode_krc(text: str) -> str:
    """Inverse of decode_krc (used by the tests)."""
    packed = zlib.compress(text.encode("utf-8"))
    enc = bytes(b ^ _KRC_KEY[i % len(_KRC_KEY)] for i, b in enumerate(packed))
    return base64.b64encode(b"krc1" + enc).decode("ascii")


# --------------------------------------------------------------------------- #
# Syllables -> words
# --------------------------------------------------------------------------- #

def merge_syllables(units: List[Unit]) -> List[LyricsWord]:
    """Glue syllable units back into whole words. A unit boundary is a word
    boundary when whitespace sits on either side of it, or when the script is
    CJK (one character per unit is how those are shown anyway)."""
    words: List[LyricsWord] = []
    cur: Optional[List] = None            # [text, start, end]

    def flush(space: bool = True):
        nonlocal cur
        if cur and cur[0]:
            words.append(LyricsWord(cur[0], round(cur[1], 3), round(cur[2], 3), space=space))
        cur = None

    for text, start, end in units:
        stripped = text.strip()
        if not stripped:
            flush()
            continue
        if text[0].isspace():
            flush()
        if cur is None:
            cur = [stripped, start, end]
        else:
            cur[0] += stripped
            cur[2] = end
        if text[-1].isspace():
            flush(True)
        elif _CJK.search(stripped):
            flush(False)                  # CJK / Hangul unit with no space after it: glue it visually
    flush()
    return words


def _parse_units(body: str, unit_re: "re.Pattern", base_ms: Optional[int]) -> List[Unit]:
    """`base_ms` = line start when unit times are relative (KRC), None when
    they are absolute (YRC)."""
    matches = list(unit_re.finditer(body))
    units: List[Unit] = []
    for k, m in enumerate(matches):
        text_end = matches[k + 1].start() if k + 1 < len(matches) else len(body)
        text = body[m.end():text_end]
        start_ms = int(m.group(1)) + (base_ms or 0)
        dur_ms = int(m.group(2))
        units.append((text, start_ms / 1000.0, (start_ms + dur_ms) / 1000.0))
    return units


def _parse_word_synced(text: str, unit_re: "re.Pattern", relative: bool) -> List[LyricsLine]:
    lines: List[LyricsLine] = []
    for raw in text.splitlines():
        m = _LINE_HEADER.match(raw.strip())
        if not m:
            continue                                    # metadata / json credit lines
        line_start, line_dur, body = int(m.group(1)), int(m.group(2)), m.group(3)
        units = _parse_units(body, unit_re, line_start if relative else None)
        words = merge_syllables(units)
        if not words:
            continue
        lines.append(LyricsLine(
            text=join_words(words),
            start=round(min(line_start / 1000.0, words[0].start), 3),
            end=round(max((line_start + line_dur) / 1000.0, words[-1].end), 3),
            words=words,
        ))
    lines.sort(key=lambda l: l.start)
    return lines


def parse_krc(text: str) -> List[LyricsLine]:
    return _parse_word_synced(text, _KRC_UNIT, relative=True)


def parse_yrc(text: str) -> List[LyricsLine]:
    return _parse_word_synced(text, _YRC_UNIT, relative=False)


# --------------------------------------------------------------------------- #
# Sanity check
# --------------------------------------------------------------------------- #

def timing_sanity(lines: List[LyricsLine], audio_duration: Optional[float] = None) -> float:
    """0..1 -- how believable the word timing of a result is. Looks for the
    typical failure shapes: words out of order, impossible speed, absurd
    durations, timing that runs past the end of the song."""
    word_lines = [l for l in lines if l.words]
    if not word_lines:
        return 0.0
    bad = 0
    total = 0
    prev_end = 0.0
    for line in word_lines:
        ws = line.words
        total += len(ws)
        for a, b in zip(ws, ws[1:]):
            if b.start < a.start - 0.01:
                bad += 1
        for w in ws:
            if w.end < w.start - 0.001 or (w.end - w.start) > 12.0:
                bad += 1
        span = ws[-1].end - ws[0].start
        if len(ws) >= 4:
            speed = len(ws) / max(span, 0.05)
            if speed > 9.0:                       # > 9 words per second is not singing
                bad += len(ws)
        if ws[0].start < prev_end - 3.0:          # lines wildly overlapping
            bad += len(ws)
        prev_end = max(prev_end, ws[-1].end)
    score = 1.0 - bad / max(total, 1)
    if audio_duration and prev_end > audio_duration + 10.0:
        score *= 0.5
    return max(0.0, min(1.0, score))


def strip_word_timing(result: LyricsResult) -> None:
    """Demote a result to line-level when its word timing is not trustworthy,
    so the audio-based aligner re-times it from scratch."""
    for line in result.lines:
        line.words = []
        line.bg_words = []
    result.is_word_synced = False
    result.is_line_synced = bool(result.lines)


# --------------------------------------------------------------------------- #
# Enhanced LRC  ([mm:ss.xx]<mm:ss.xx>word <mm:ss.xx>word<mm:ss.xx>)
# --------------------------------------------------------------------------- #
# Metrolist's canonical word-level format: every provider that serves word timing
# (Unison, KuGou KRC, LRCLIB word-synced records, ...) is normalised to it before display.

_ELRC_HEADER = re.compile(r"^\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]\s*(.*)$")
_ELRC_TAG = re.compile(r"<(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?>")
_ELRC_AGENT = re.compile(r"^(v\d+|bg|BG):\s*")


def _elrc_seconds(m: "re.Match") -> float:
    value = int(m.group(1)) * 60 + int(m.group(2))
    if m.group(3):
        value += int(m.group(3)) / (10 ** len(m.group(3)))
    return round(value, 3)


def has_inline_word_tags(text: Optional[str]) -> bool:
    return bool(text) and bool(_ELRC_TAG.search(text))


def parse_enhanced_lrc(text: str) -> List[LyricsLine]:
    """Enhanced LRC -> lines with word timing. Lines without inline tags stay line-only
    (words == []); a trailing `<mm:ss.xx>` with no text is the end marker of the last word."""
    heads = []
    for raw in (text or "").splitlines():
        m = _ELRC_HEADER.match(raw.strip())
        if m:
            heads.append((_elrc_seconds(m), m.group(4)))
    lines: List[LyricsLine] = []
    for idx, (line_start, body) in enumerate(heads):
        next_start = heads[idx + 1][0] if idx + 1 < len(heads) else None
        agent = None
        am = _ELRC_AGENT.match(body)
        if am:
            agent, body = am.group(1).lower(), body[am.end():]
        tags = list(_ELRC_TAG.finditer(body))
        if not tags:
            clean = body.strip()
            if clean:
                lines.append(LyricsLine(text=clean, start=line_start, agent=agent))
            continue
        units: List[Unit] = []
        lead = body[:tags[0].start()]
        if lead.strip():                                    # text before the first tag
            units.append((lead, line_start, _elrc_seconds(tags[0])))
        for k, tag in enumerate(tags):
            seg_end = tags[k + 1].start() if k + 1 < len(tags) else len(body)
            seg = body[tag.end():seg_end]
            if not seg.strip():
                continue                                    # end marker / pure whitespace
            start = _elrc_seconds(tag)
            if k + 1 < len(tags):
                end = _elrc_seconds(tags[k + 1])
            else:
                end = start + 0.5 if next_start is None else min(start + 1.5, max(start + 0.1, next_start))
            units.append((seg, start, max(end, start + 0.02)))
        words = merge_syllables(units)
        if not words:
            continue
        lines.append(LyricsLine(
            text=join_words(words),
            start=round(min(line_start, words[0].start), 3),
            end=round(max(words[-1].end, line_start), 3),
            words=words, agent=agent))
    lines.sort(key=lambda l: l.start)
    for a, b in zip(lines, lines[1:]):
        if a.end is None:
            a.end = b.start
    return lines


# --------------------------------------------------------------------------- #
# Lyricsfile (LRCLIB's word-synced YAML; https://lrclib.net/lyricsfile)
# --------------------------------------------------------------------------- #

def parse_lyricsfile(text: str) -> List[LyricsLine]:
    """lines: [{text, start_ms, end_ms?, words: [{text, start_ms, end_ms?}]}] -> lines.
    Missing end_ms is interpolated from the next start. Returns [] when PyYAML is absent
    or the document has no timed lines (the caller then falls back to syncedLyrics)."""
    try:
        import yaml
        doc = yaml.safe_load(text)
    except Exception:
        return []
    raw_lines = doc.get("lines") if isinstance(doc, dict) else None
    if not isinstance(raw_lines, list):
        return []

    def ms(v) -> Optional[float]:
        try:
            return None if v is None else round(float(v) / 1000.0, 3)
        except (TypeError, ValueError):
            return None

    out: List[LyricsLine] = []
    for item in raw_lines:
        if not isinstance(item, dict):
            continue
        start = ms(item.get("start_ms"))
        line_text = str(item.get("text") or "").strip()
        if start is None or not line_text:
            continue
        end = ms(item.get("end_ms"))
        raw_words = [w for w in (item.get("words") or []) if isinstance(w, dict)]
        words: List[LyricsWord] = []
        for k, w in enumerate(raw_words):
            wt = str(w.get("text") or "").strip()
            ws = ms(w.get("start_ms"))
            if not wt or ws is None:
                continue
            we = ms(w.get("end_ms"))
            if we is None:
                nxt = next((ms(n.get("start_ms")) for n in raw_words[k + 1:] if ms(n.get("start_ms")) is not None), None)
                we = nxt if nxt is not None else (end if end is not None else ws + 0.4)
            words.append(LyricsWord(wt, ws, max(we, ws + 0.02)))
        out.append(LyricsLine(text=line_text, start=start, end=end, words=words))
    out.sort(key=lambda l: l.start)
    for a, b in zip(out, out[1:]):
        if a.end is None:
            a.end = b.start
    return out


def word_sync_ratio(lines: List[LyricsLine]) -> float:
    """Share of text lines that carry real word timing (0..1)."""
    texts = [l for l in lines if l.text.strip()]
    return (sum(1 for l in texts if l.words) / len(texts)) if texts else 0.0
