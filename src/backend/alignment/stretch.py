# src/backend/alignment/stretch.py
"""Held-note / stretched-vowel correction (Bug C).

CTC-style aligners put a character at the *start* of a sustained vowel and
call the rest blank, so the following word can be pulled into the middle of the
held note ("She eyes me like a Pisces ..." snapping early). A word can only
start where the singer actually starts a syllable, so:

  1. if word i+1 starts inside the voiced run of word i and there is no
     syllable attack near that start, move it to the next real attack that
     still leaves room for the word, or to the end of the run;
  2. then let word i ring until the new start of word i+1.

Conservative on purpose: nothing moves without audio evidence, a word never
moves past the next word's start, and every change is counted for the log.
"""
import logging
from dataclasses import dataclass
from typing import List, Tuple

from ..lyrics.models import LyricsLine, LyricsWord

logger = logging.getLogger(__name__)

MIN_ONSET_STRENGTH = 0.6
ONSET_TOLERANCE = 0.12        # s: an attack this close to a start counts as support
MAX_START_SHIFT = 2.5         # s: never move a word further than this
MIN_WORD_SECONDS = 0.08


@dataclass
class StretchReport:
    shifted_starts: int = 0
    extended_ends: int = 0

    def summary(self) -> str:
        return f"{self.shifted_starts} early starts moved, {self.extended_ends} held notes extended"


def _all_words(lines: List[LyricsLine]) -> List[Tuple[LyricsLine, int]]:
    return [(l, i) for l in lines for i in range(len(l.words))]


def enforce_onset_support(lines: List[LyricsLine], env) -> Tuple[List[LyricsLine], StretchReport]:
    report = StretchReport()
    if env is None or not getattr(env, "has_vocals", False):
        return lines, report
    flat = _all_words(lines)
    if len(flat) < 2:
        return lines, report
    onset_t, _ = env.onset_peaks(MIN_ONSET_STRENGTH)

    for k in range(len(flat) - 1):
        la, ia = flat[k]
        lb, ib = flat[k + 1]
        a, b = la.words[ia], lb.words[ib]
        run_end = env.voiced_run_end(a.start + 0.02, limit=a.start + 12.0)
        if run_end <= b.start + 0.05:
            continue                                     # b starts after the note ended: fine
        if env.voiced_fraction(a.start, b.start) < 0.85:
            continue                                     # audible gap before b: not one held note
        if onset_t.size and np_min_abs(onset_t, b.start) <= ONSET_TOLERANCE:
            continue                                     # a real attack backs b's start
        # Where does b really start? The next attack inside the run, else the run end.
        later = [t for t in onset_t if b.start + ONSET_TOLERANCE < t < run_end - MIN_WORD_SECONDS]
        new_start = float(later[0]) if later else float(run_end)
        nxt_start = flat[k + 2][0].words[flat[k + 2][1]].start if k + 2 < len(flat) else b.end + MAX_START_SHIFT
        if new_start - b.start > MAX_START_SHIFT or new_start >= nxt_start - MIN_WORD_SECONDS:
            continue
        dur = max(b.end - b.start, MIN_WORD_SECONDS)
        a.end = round(max(a.end, new_start), 3)          # the note rings until b begins
        b.start = round(new_start, 3)
        b.end = round(max(b.end, new_start + dur), 3)
        if b.end > nxt_start:
            b.end = round(nxt_start, 3)
        report.shifted_starts += 1
        report.extended_ends += 1
    for l in lines:
        if l.words:
            l.start = min(l.start, l.words[0].start) if l.start is not None else l.words[0].start
            l.end = max(l.end or 0.0, l.words[-1].end)
    return lines, report


def np_min_abs(arr, t: float) -> float:
    import numpy as np
    return float(np.min(np.abs(arr - t))) if len(arr) else float("inf")
