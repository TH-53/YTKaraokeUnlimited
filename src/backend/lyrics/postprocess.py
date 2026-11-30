# src/backend/lyrics/postprocess.py
"""Final clean-up every lyrics result goes through before it reaches the UI.

Sources disagree wildly on quality: TTML gives clean word times, forced
alignment gives noisy ones, LRC gives none at all. `finalize_lines` makes the
shape uniform so the frontend never has to guess:

  * lines without word timing get *estimated* words (syllable-weighted, not
    an even split), flagged with confidence 0.0
  * word times are made monotonic, non-overlapping, and clamped
  * "(ooh, yeah)" segments are split off into background-vocal words
  * line end times are filled in
"""
import re
from typing import List, Optional

from .models import LyricsLine, LyricsWord, join_words
from .timing import (SECONDS_PER_WEIGHT, estimate_words_envelope, extend_word_ends,
                     resegment_lines, word_weight)

MIN_WORD_SECONDS = 0.06
MAX_WORD_SECONDS = 4.5          # a single held note rarely lasts longer
MAX_LINE_TAIL_SECONDS = 1.0

# Re-cut lines to the singer's actual phrasing (split at real pauses / overlong
# lines, join tiny fragments). Switch off to keep the provider's line layout.
RESEGMENT_LINES = True


def estimate_words(text: str, start: float, end: Optional[float], next_start: Optional[float],
                   env=None) -> List[LyricsWord]:
    """Words for a line that has no real word timing.

    With the vocal-activity envelope the words are laid over the voiced audio
    (pauses take no word time, boundaries snap to syllable attacks). Without it
    -- or when the audio shows no singing there -- fall back to the text-only
    syllable-weighted spread."""
    tokens = text.split()
    if not tokens:
        return []
    if env is not None:
        placed = estimate_words_envelope(text, start, end, next_start, env)
        if placed:
            return placed
    weights = [word_weight(t) for t in tokens]
    total = sum(weights)
    natural = max(0.8, total * SECONDS_PER_WEIGHT)
    available = None
    for candidate in (end, next_start):
        if candidate is not None and candidate > start:
            available = candidate - start if available is None else min(available, candidate - start)
    span = natural if available is None else min(natural, available)
    span = max(span, 0.2 * len(tokens))
    words, cursor = [], start
    for token, weight in zip(tokens, weights):
        dur = span * weight / total
        words.append(LyricsWord(token, round(cursor, 3), round(cursor + dur, 3), confidence=0.0))
        cursor += dur
    return words


_NO_SPACE_SCRIPT = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f]")


def assign_spacing(words: List[LyricsWord]) -> None:
    """Chinese / Japanese are written without spaces: two neighbouring Han/kana words are
    glued together whatever the source claimed (aligned and estimated words default to
    "a space follows"). Hangul is left to the parser, which knows the real word breaks."""
    for a, b in zip(words, words[1:]):
        if a.text and b.text and _NO_SPACE_SCRIPT.match(a.text[-1]) and _NO_SPACE_SCRIPT.match(b.text[0]):
            a.space = False


def _sanitize(words: List[LyricsWord], floor: float) -> List[LyricsWord]:
    """Monotonic, non-overlapping, bounded durations."""
    out: List[LyricsWord] = []
    cursor = floor
    for w in words:
        if w.start is None or w.end is None or w.start != w.start or w.end != w.end:
            continue
        start = max(w.start, cursor)
        end = max(w.end, start + MIN_WORD_SECONDS)
        end = min(end, start + MAX_WORD_SECONDS)
        out.append(LyricsWord(w.text, round(start, 3), round(end, 3), w.confidence, w.space))
        cursor = out[-1].end
    # Trim overlaps introduced by min-duration padding.
    for a, b in zip(out, out[1:]):
        if a.end > b.start:
            a.end = max(a.start + 0.02, b.start)
    return out


def split_inline_background(words: List[LyricsWord]):
    """Move words inside (...) into a separate background list. Works on words
    that already have timing, so it applies equally to TTML-less sources after
    alignment/estimation."""
    lead, back, depth = [], [], 0
    for w in words:
        opens, closes = w.text.count("(") + w.text.count("["), w.text.count(")") + w.text.count("]")
        inside = depth > 0 or opens > 0
        depth = max(0, depth + opens - closes)
        clean = w.text.strip("()[]")
        if not clean:
            continue
        target = back if inside else lead
        target.append(LyricsWord(clean, w.start, w.end, w.confidence, w.space))
    return lead, back


def finalize_lines(lines: List[LyricsLine], env=None, resegment: Optional[bool] = None) -> List[LyricsLine]:
    """`env` is an optional backend.vocal_activity.VocalEnvelope of the vocal
    stem; it makes word estimates follow the real singing and lets held notes
    keep highlighting."""
    if not lines:
        return lines
    if resegment is None:
        resegment = RESEGMENT_LINES
    lines = sorted(lines, key=lambda l: l.start)
    prev_end = 0.0
    for i, line in enumerate(lines):
        next_start = lines[i + 1].start if i + 1 < len(lines) else None
        has_words = bool(line.words)

        if not has_words and not line.bg_words and line.text.strip():
            # estimate over the *whole* text; bg split follows
            line.words = estimate_words(line.text, line.start, line.end, next_start, env=env)

        if not line.bg_words and line.words:
            lead, back = split_inline_background(line.words)
            if back:
                line.words, line.bg_words = lead, back

        floor = max(0.0, min(line.start, prev_end))
        line.words = _sanitize(line.words, floor)
        extend_word_ends(line.words, env, next_start)
        line.words = _sanitize(line.words, floor)
        line.bg_words = _sanitize(line.bg_words, 0.0)
        assign_spacing(line.words)
        assign_spacing(line.bg_words)

        all_words = line.words + line.bg_words
        if all_words:
            first = min(w.start for w in all_words)
            last = max(w.end for w in all_words)
            line.start = round(min(line.start, first), 3) if line.words else round(first, 3)
            provider_end = line.end
            # The line stays "current" a moment after its last word, but a stale
            # provider end time must not swallow an instrumental break.
            line.end = round(last if provider_end is None
                             else min(max(last, provider_end), last + MAX_LINE_TAIL_SECONDS), 3)
        prev_end = line.end if line.end is not None else prev_end
        if line.words:
            line.text = join_words(line.words)
        elif not line.text and line.bg_words:
            line.text = ""
    if resegment:
        lines = resegment_lines(lines)
    return lines


def lines_to_payload(lines: List[LyricsLine]) -> List[dict]:
    """JSON shape shared by the API response and the on-disk cache."""
    def words(ws):
        return [{"word": w.text, "start": w.start, "end": w.end, **({} if w.space else {"sp": False})} for w in ws]

    payload = []
    for line in lines:
        item = {
            "time": line.start,
            "end": line.end,
            "text": line.text if line.text or not line.bg_words else "",
            "words": words(line.words),
        }
        if line.bg_words:
            item["bg"] = {"text": join_words(line.bg_words), "words": words(line.bg_words)}
        if line.agent:
            item["agent"] = line.agent
        payload.append(item)
    return payload
