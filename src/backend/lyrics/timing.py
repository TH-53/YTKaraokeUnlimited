# src/backend/lyrics/timing.py
"""
Audio-aware lyric timing. The pieces here replace "spread N words evenly over
the line at one fixed speed" with something that follows what is actually
sung:

  estimate_global_offset / refine_line_shifts
      Provider timestamps are often a second or two off (different edit,
      different intro). Cross-correlate "lines should be sung here" with "the
      vocal stem is voiced here" to correct that BEFORE anything else uses the
      times.

  estimate_words_envelope
      For lines that have no real word timing: lay the words out over the
      *voiced* part of the line only. Pauses and breaths take no word time,
      words are placed by syllable weight, and boundaries snap to real
      syllable attacks in the audio.

  extend_word_ends
      Aligners (and TTML sources) give short word spans. A held note should
      keep highlighting until the singer stops; a real pause should not.

  resegment_lines
      Re-cut lines to match the actual phrasing: split at real pauses and at
      overlong lines, join tiny fragments ("Oh," + "baby ...").

All of it degrades gracefully: with `env=None` every function falls back to
text-only behaviour.
"""
import math
import re
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .models import LyricsLine, LyricsWord, join_words

SECONDS_PER_WEIGHT = 0.30          # ~ one syllable
PAUSE_GAP = 0.25                   # silence >= this is a real pause, shorter is articulation

_VOWEL_GROUPS = re.compile(r"[aeiouyäöüàáâãåæèéêëìíîïòóôõøùúûœαεηιουω]+", re.IGNORECASE)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def word_weight(word: str) -> float:
    """Rough sung-length of a word: syllable groups plus a little for length."""
    if _CJK.search(word):
        return max(1.0, float(len(_CJK.findall(word))))
    letters = re.sub(r"[^\w]", "", word)
    if not letters:
        return 0.5
    return max(1.0, float(len(_VOWEL_GROUPS.findall(letters)))) + 0.12 * len(letters)


def natural_seconds(text: str) -> float:
    return max(0.8, sum(word_weight(t) for t in text.split()) * SECONDS_PER_WEIGHT)


# --------------------------------------------------------------------------- #
# Provider-time correction
# --------------------------------------------------------------------------- #

@dataclass
class OffsetEstimate:
    offset: float = 0.0        # seconds to ADD to the provider's times
    score: float = 0.0         # normalised correlation at that offset
    zero_score: float = 0.0    # ... and at offset 0
    confident: bool = False


def line_activity_spans(lines: Sequence[LyricsLine]) -> List[Tuple[float, float]]:
    """Best guess (start, end) of when each line is actually being sung."""
    spans = []
    for i, line in enumerate(lines):
        if line.words:
            spans.append((line.words[0].start, max(w.end for w in line.words)))
            continue
        nat = natural_seconds(line.text)
        candidates = [line.start + max(nat * 1.6, nat + 1.0)]
        if i + 1 < len(lines):
            candidates.append(lines[i + 1].start)
        if line.end is not None and line.end > line.start:
            candidates.append(line.end)
        spans.append((line.start, max(min(candidates), line.start + 0.3)))
    return spans


def estimate_global_offset(spans: Sequence[Tuple[float, float]], env, max_shift: float = 6.0,
                           min_offset: float = 0.2, min_gain: float = 0.04) -> OffsetEstimate:
    """Find the single time shift that best lines the lyric lines up with the
    voiced parts of the vocal stem."""
    if env is None or not env.has_vocals or not spans:
        return OffsetEstimate()
    n = env.n
    line_mask = np.zeros(n)
    for s, e in spans:
        line_mask[env.i(s):env.i(e)] = 1.0
    if line_mask.sum() < 10:
        return OffsetEstimate()
    a = line_mask - line_mask.mean()
    b = env.voiced.astype(np.float64)
    b = b - b.mean()
    denom = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if denom <= 0:
        return OffsetEstimate()

    max_lag = int(max_shift / env.hop)
    best_lag, best, zero = 0, -2.0, 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a[:n - lag], b[lag:]
        else:
            x, y = a[-lag:], b[:n + lag]
        if x.size < 100:
            continue
        c = float(np.dot(x, y)) / denom
        if lag == 0:
            zero = c
        if c > best:
            best, best_lag = c, lag
    offset = best_lag * env.hop
    confident = abs(offset) >= min_offset and (best - zero) >= min_gain and best >= 0.08
    return OffsetEstimate(offset=offset, score=best, zero_score=zero, confident=confident)


def refine_line_shifts(spans: Sequence[Tuple[float, float]], env, base_shift: float = 0.0,
                       search: float = 1.5, step: float = 0.02, min_gain: float = 0.08) -> List[float]:
    """Per-line shift (seconds) = global shift + a small local correction, for
    edits whose timing drifts or has a cut in the middle. Median-filtered so one
    odd line cannot jump around, and kept monotone."""
    if env is None or not env.has_vocals or not spans:
        return [base_shift] * len(spans)

    def score(a: float, b: float, penalty_shift: float) -> float:
        if a < 0 or b <= a:
            return -1.0
        inner = env.voiced_fraction(a, b)
        outer = 0.5 * (env.voiced_fraction(max(0.0, a - 0.3), a) + env.voiced_fraction(b, b + 0.3))
        return inner - 0.5 * outer - 0.05 * abs(penalty_shift) / search

    steps = int(search / step)
    raw: List[float] = []
    for s, e in spans:
        base_score = score(s + base_shift, e + base_shift, 0.0)
        best_shift, best_score = base_shift, base_score
        for k in range(-steps, steps + 1):
            sh = base_shift + k * step
            sc = score(s + sh, e + sh, k * step)
            if sc > best_score:
                best_score, best_shift = sc, sh
        raw.append(best_shift if best_score - base_score >= min_gain else base_shift)

    # median filter (window 5)
    arr = np.array(raw)
    smoothed = arr.copy()
    for i in range(len(arr)):
        lo, hi = max(0, i - 2), min(len(arr), i + 3)
        smoothed[i] = float(np.median(arr[lo:hi]))
    shifts = [float(x) for x in smoothed]

    prev_start = -1e9
    for i, (s, _e) in enumerate(spans):
        if s + shifts[i] < prev_start + 0.05:
            shifts[i] = prev_start + 0.05 - s
        prev_start = s + shifts[i]
    return shifts


def shift_line(line: LyricsLine, delta: float) -> LyricsLine:
    """Copy of `line` moved by `delta` seconds (words and backing words too)."""
    if abs(delta) < 1e-6:
        return line

    def mv(ws):
        return [LyricsWord(w.text, round(max(0.0, w.start + delta), 3),
                           round(max(0.0, w.end + delta), 3), w.confidence, w.space) for w in ws]
    return replace(
        line,
        start=round(max(0.0, line.start + delta), 3),
        end=None if line.end is None else round(max(0.0, line.end + delta), 3),
        words=mv(line.words), bg_words=mv(line.bg_words),
    )


# --------------------------------------------------------------------------- #
# Envelope-guided word estimate (replaces the fixed-speed spread)
# --------------------------------------------------------------------------- #

def estimate_words_envelope(text: str, start: float, end: Optional[float],
                            next_start: Optional[float], env) -> Optional[List[LyricsWord]]:
    """Place the words of one line over the voiced audio inside it.

    Returns None when the audio gives no usable evidence (caller then uses the
    plain text-based estimate)."""
    tokens = text.split()
    if not tokens or env is None or not env.has_vocals:
        return None
    weights = [word_weight(t) for t in tokens]
    total = sum(weights)
    natural = max(0.8, total * SECONDS_PER_WEIGHT)

    lo = max(0.0, start - 0.25)
    hi_candidates = [start + max(natural * 2.2, natural + 2.5)]
    if next_start is not None and next_start > start:
        hi_candidates.append(next_start)
    if end is not None and end > start:
        hi_candidates.append(end + 0.3)
    hi = max(min(hi_candidates), start + 0.4)

    segs = env.segments_between(lo, hi, PAUSE_GAP)
    kept: List[Tuple[float, float]] = []
    covered = 0.0
    for s, e in segs:
        if kept and covered >= 0.6 * natural and (s - kept[-1][1]) >= 1.0:
            break                                    # a long break: that is the next line
        kept.append((s, e))
        covered += e - s
        if covered >= 1.8 * natural:
            break
    if not kept or covered < 0.35 * natural:
        return None
    if kept[0][0] <= lo + 1e-6:                      # singing continues from the previous line
        kept[0] = (max(lo, start), kept[0][1])
        if kept[0][1] <= kept[0][0]:
            return None
        covered = sum(e - s for s, e in kept)

    return _layout_over_segments(tokens, weights, kept, env)


def place_words(tokens: List[str], lo: float, hi: float, env) -> Optional[List[LyricsWord]]:
    """Lay `tokens` over the voiced audio inside [lo, hi] (both known to bound
    exactly these words, e.g. because reliable neighbours sit on either side).
    Linear spread when the audio shows no singing there."""
    if not tokens:
        return []
    weights = [word_weight(t) for t in tokens]
    if env is not None and env.has_vocals:
        kept = env.segments_between(lo, hi, PAUSE_GAP)
        if sum(e - s for s, e in kept) >= max(0.15, 0.25 * len(tokens) * 0.2):
            placed = _layout_over_segments(tokens, weights, kept, env)
            if placed:
                return placed
    total = sum(weights)
    span = max(hi - lo, 0.05 * len(tokens))
    out, cur = [], lo
    for tok, w in zip(tokens, weights):
        d = span * w / total
        out.append(LyricsWord(tok, round(cur, 3), round(cur + d, 3), 0.0))
        cur += d
    return out


def _layout_over_segments(tokens: List[str], weights: List[float],
                          kept: List[Tuple[float, float]], env) -> Optional[List[LyricsWord]]:
    total = sum(weights)
    cum = [0.0]
    for s, e in kept:
        cum.append(cum[-1] + (e - s))
    L = cum[-1]

    bounds = [0.0]
    acc = 0.0
    for w in weights:
        acc += w
        bounds.append(L * acc / total)
    bounds[-1] = L

    # A pause belongs BETWEEN words, never inside one. For every pause edge that
    # falls inside a word's slice of voiced time, move whichever of the word's
    # two boundaries is closer onto the pause.
    n_tok = len(tokens)
    for pe in cum[1:-1]:
        if any(abs(b - pe) < 1e-6 for b in bounds):
            continue
        k = next((j for j in range(n_tok) if bounds[j] < pe < bounds[j + 1]), None)
        if k is None:
            continue
        options = []
        if k > 0:
            options.append((pe - bounds[k], k))                  # pull the word's start up to the pause
        if k + 1 < n_tok:
            options.append((bounds[k + 1] - pe, k + 1))          # push its end back to the pause
        if not options:
            continue
        _, j = min(options)
        bounds[j] = pe

    def start_time(v: float) -> float:
        for k in range(len(kept)):
            if v < cum[k + 1] - 1e-9:
                return kept[k][0] + (v - cum[k])
        return kept[-1][1]

    def end_time(v: float) -> float:
        for k in range(len(kept)):
            if cum[k] + 1e-9 < v <= cum[k + 1] + 1e-9:
                return kept[k][0] + (v - cum[k])
        return kept[0][0]

    starts = [start_time(bounds[i]) for i in range(len(tokens))]
    ends = [end_time(bounds[i + 1]) for i in range(len(tokens))]

    # nudge internal boundaries onto clear syllable attacks
    for k in range(1, len(tokens)):
        if abs(starts[k] - ends[k - 1]) > 1e-3:      # a pause sits here, leave it
            continue
        onset = env.nearest_onset(starts[k], 0.07, 0.8)
        if onset is None:
            continue
        if starts[k - 1] + 0.06 < onset < ends[k] - 0.06:
            starts[k] = ends[k - 1] = onset

    return [LyricsWord(tok, round(s, 3), round(e, 3), 0.0)
            for tok, s, e in zip(tokens, starts, ends)]




# --------------------------------------------------------------------------- #
# Word end extension
# --------------------------------------------------------------------------- #

SUSTAIN_DROP_DB = 18.0     # a held note ends where the level falls this far below the word's peak (benchmarked 8-99 dB)


def sustain_end(env, word: LyricsWord, limit: float, drop_db: Optional[float] = None) -> float:
    """Where the singer really lets go of `word`: follow the voiced run from the word's end, but
    stop once the level has fallen `drop_db` below the word's own peak. The plain voiced mask
    also counts reverb tails and separator bleed as "singing", which kept the last word of
    every line lit far too long."""
    drop_db = SUSTAIN_DROP_DB if drop_db is None else drop_db
    run_end = env.voiced_run_end(word.end, limit)
    if run_end <= word.end:
        return word.end
    ia, ib = env.i(word.start), env.i(max(word.end, word.start + env.hop))
    if ib <= ia or not hasattr(env, "rms_db") or env.rms_db.size == 0:
        return run_end
    peak = float(np.max(env.rms_db[ia:ib]))
    floor = peak - drop_db
    i, stop = env.i(word.end), env.i(run_end)
    quiet = 0
    while i < stop:
        if env.rms_db[i] < floor:
            quiet += 1
            if quiet >= 3:                       # 30 ms below the floor: the note is over
                return max(word.end, env.t(i - quiet + 1))
        else:
            quiet = 0
        i += 1
    return run_end


def extend_word_ends(words: List[LyricsWord], env=None, next_line_start: Optional[float] = None,
                     max_extend: float = 2.0, small_gap: float = 0.12, no_env_gap: float = 0.45) -> None:
    """In-place. A word keeps highlighting while the singer holds it, and stops
    where the singing stops; it does not stretch across a real pause."""
    n = len(words)
    for i, w in enumerate(words):
        if i + 1 < n:
            nxt = words[i + 1].start
            gap = nxt - w.end
            if gap <= 0:
                continue
            if gap <= small_gap:
                w.end = nxt
            elif env is not None and env.has_vocals:
                if env.voiced_fraction(w.end, nxt) >= 0.75 and gap <= max_extend:
                    w.end = nxt                        # sustained note into the next word
                else:
                    # only follow singing that CONTINUES from the word, not stray
                    # voiced bits further on (those belong to something else)
                    run_end = sustain_end(env, w, min(nxt, w.end + max_extend))
                    if run_end > w.end:
                        w.end = min(run_end + 0.03, nxt)
            elif gap <= no_env_gap:
                w.end = nxt
        elif env is not None and env.has_vocals:
            limit = w.end + max_extend
            if next_line_start is not None:
                limit = min(limit, next_line_start)
            w.end = max(w.end, sustain_end(env, w, limit))


# --------------------------------------------------------------------------- #
# Line re-segmentation
# --------------------------------------------------------------------------- #

SPLIT_GAP = 0.9            # a pause this long inside a line starts a new line
HARD_SPLIT_GAP = 1.6       # ... and may leave a single word on one side
LONG_LINE_WORDS = 9
LONG_LINE_SECONDS = 5.5
LONG_LINE_MIN_GAP = 0.25
MERGE_MAX_FRAGMENT_WORDS = 2
MERGE_GAP = 0.35
MERGE_MAX_WORDS = 8


def _words_gap(words: List[LyricsWord], k: int) -> float:
    return words[k + 1].start - words[k].end


def _split_points(words: List[LyricsWord]) -> List[int]:
    """Indices k meaning 'cut between words[k] and words[k+1]'."""
    n = len(words)
    cuts = set()
    for k in range(n - 1):
        gap = _words_gap(words, k)
        left, right = k + 1, n - k - 1
        if gap >= HARD_SPLIT_GAP or (gap >= SPLIT_GAP and left >= 2 and right >= 2):
            cuts.add(k)

    def too_long(lo: int, hi: int) -> bool:      # words[lo:hi]
        if hi - lo < 2 * 2:                      # would leave a 1-word piece
            return False
        dur = words[hi - 1].end - words[lo].start
        return (hi - lo) > LONG_LINE_WORDS or dur > LONG_LINE_SECONDS

    changed = True
    while changed:
        changed = False
        bounds = [0] + sorted(c + 1 for c in cuts) + [n]
        for lo, hi in zip(bounds, bounds[1:]):
            if not too_long(lo, hi):
                continue
            mid = (lo + hi) / 2.0
            best, best_score = None, 0.0
            for k in range(lo + 1, hi - 2):              # keeps >= 2 words each side
                gap = _words_gap(words, k)
                if gap < LONG_LINE_MIN_GAP:
                    continue
                balance = 1.0 - 0.5 * abs((k + 1) - mid) / max(mid - lo, 1.0)
                sc = gap * balance
                if sc > best_score:
                    best, best_score = k, sc
            if best is not None:
                cuts.add(best)
                changed = True
                break
    return sorted(cuts)


def _make_line(proto: LyricsLine, words: List[LyricsWord], bg: List[LyricsWord]) -> LyricsLine:
    allw = words + bg
    return LyricsLine(
        text=join_words(words),
        start=round(min(w.start for w in allw), 3),
        end=round(max(w.end for w in allw), 3),
        words=words, bg_words=bg, agent=proto.agent,
    )


def resegment_lines(lines: List[LyricsLine]) -> List[LyricsLine]:
    """Cut lines where the singer actually pauses, and join dangling fragments."""
    out: List[LyricsLine] = []
    for line in lines:
        words = line.words
        if len(words) < 2:
            out.append(line)
            continue
        cuts = _split_points(words)
        if not cuts:
            out.append(line)
            continue
        bounds = [0] + [c + 1 for c in cuts] + [len(words)]
        pieces = [words[a:b] for a, b in zip(bounds, bounds[1:])]
        bg_for = [[] for _ in pieces]
        for bw in line.bg_words:
            mid = (bw.start + bw.end) / 2.0
            idx = min(range(len(pieces)),
                      key=lambda j: 0.0 if pieces[j][0].start <= mid <= pieces[j][-1].end
                      else min(abs(mid - pieces[j][0].start), abs(mid - pieces[j][-1].end)))
            bg_for[idx].append(bw)
        for piece, bg in zip(pieces, bg_for):
            out.append(_make_line(line, piece, bg))

    # merge tiny fragments into the following line ("Oh," / "baby I love you")
    merged: List[LyricsLine] = []
    i = 0
    while i < len(out):
        cur = out[i]
        nxt = out[i + 1] if i + 1 < len(out) else None
        if (nxt is not None and cur.words and nxt.words and not cur.bg_words and not nxt.bg_words
                and len(cur.words) <= MERGE_MAX_FRAGMENT_WORDS
                and (nxt.words[0].start - cur.words[-1].end) <= MERGE_GAP
                and len(cur.words) + len(nxt.words) <= MERGE_MAX_WORDS
                and cur.agent == nxt.agent
                and not _ends_sentence(cur.words[-1].text)):
            joined = cur.words + nxt.words
            merged.append(_make_line(cur, joined, []))
            i += 2
            continue
        merged.append(cur)
        i += 1
    return merged


def _ends_sentence(word: str) -> bool:
    return word.rstrip("\"')]").endswith((".", "!", "?", "…"))
