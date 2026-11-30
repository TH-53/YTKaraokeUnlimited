# src/backend/lyrics/alignment_check.py
"""
Alignment checker + repair.

A CTC aligner is right most of the time and wrong in a very particular way:
a few words land on the wrong place (in silence, on top of a neighbour) and
the words around them get stretched or crushed to compensate. This module
looks at every aligned line the way a human would -- "is somebody actually
singing there, and is this word's slot a believable length?" -- and fixes only
what is broken:

  1. flag words that fail a plausibility test (see `_flag_words`)
  2. treat the unflagged words as reliable ANCHORS
  3. re-lay each run of flagged words over the voiced audio between its two
     anchors (`timing.place_words`), weighted by syllables
  4. if a line is still mostly broken, or sits in silence, discard the aligner's
     result for that line and place the whole line from the audio instead

Only start times are judged for speed, because a CTC word span covers just the
sounds of its letters; how long the word is *held* is decided later by
`timing.extend_word_ends`.
"""
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .models import LyricsLine, LyricsWord
from .timing import estimate_words_envelope, place_words, word_weight

logger = logging.getLogger(__name__)

_VOWELS = re.compile(r"[aeiouyäöüàáâãåæèéêëìíîïòóôõøùúûœаеёиоуыэюяіїєαεηιουω]+", re.IGNORECASE)
_MORAE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")      # kana / Han / Hangul: one syllable per character

MIN_SECONDS_PER_SYLLABLE = 0.09        # faster than ~11 syllables/s is not singing
SLOW_VOICED_SECONDS = 1.5              # a slot this long needs a reason ...
SLOW_EXTRA_ONSETS = 2                  # ... e.g. no extra syllable attacks hiding inside it
START_PROBE_SECONDS = 0.20
MIN_START_VOICED = 0.15                # a word must begin where there is singing
MIN_CONFIDENCE = 0.05
LINE_REPLACE_FRACTION = 0.5            # more than this flagged after repair -> re-place the line
LINE_MIN_VOICED = 0.25                 # a line that is mostly silence is misplaced


def syllables(word: str) -> int:
    n = len(_VOWELS.findall(word)) + len(_MORAE.findall(word))
    return max(1, n)


@dataclass
class CheckReport:
    lines: int = 0
    clean: int = 0
    repaired: int = 0
    replaced: int = 0
    untouched_no_audio: int = 0
    flagged_words: int = 0
    total_words: int = 0
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"{self.lines} lines: {self.clean} clean, {self.repaired} repaired, "
                f"{self.replaced} re-placed from audio; {self.flagged_words}/{self.total_words} "
                f"words flagged before repair")


def _flag_words(words: List[LyricsWord], env, hi_bound: float) -> List[Optional[str]]:
    """Reason string per word, or None when the word looks fine."""
    n = len(words)
    flags: List[Optional[str]] = [None] * n
    onset_t, _ = env.onset_peaks(0.8)
    for i, w in enumerate(words):
        syl = syllables(w.text)
        nxt = words[i + 1].start if i + 1 < n else min(w.end + 1.0, hi_bound)
        interval = nxt - w.start

        if w.confidence and 0.0 < w.confidence < MIN_CONFIDENCE:
            flags[i] = "low-confidence"
            continue
        if i + 1 < n and interval < MIN_SECONDS_PER_SYLLABLE * syl:
            flags[i] = "crushed"
            if i + 1 < n:
                flags[i + 1] = flags[i + 1] or "crowded"      # the next word is in the same pile-up
            continue
        if i + 1 < n and interval < 0:
            flags[i] = "out-of-order"
            continue
        if env.voiced_fraction(w.start, w.start + START_PROBE_SECONDS) < MIN_START_VOICED \
                and env.voiced_fraction(max(0.0, w.start - 0.08), w.start + 0.05) < MIN_START_VOICED:
            flags[i] = "starts-in-silence"
            continue
        if interval > SLOW_VOICED_SECONDS:
            voiced_time = env.voiced_fraction(w.start, nxt) * interval
            if voiced_time > SLOW_VOICED_SECONDS:
                inside = int(((onset_t > w.start + 0.15) & (onset_t < nxt - 0.10)).sum())
                if inside >= syl + SLOW_EXTRA_ONSETS:
                    flags[i] = "swallows-neighbours"
    return flags


def _repair_runs(words: List[LyricsWord], flags: List[Optional[str]], env,
                 span_lo: float, span_hi: float) -> List[LyricsWord]:
    """Re-lay each run of flagged words between its nearest unflagged anchors."""
    out = list(words)
    n = len(words)
    i = 0
    while i < n:
        if flags[i] is None:
            i += 1
            continue
        j = i
        while j < n and flags[j] is not None:
            j += 1
        left = out[i - 1].end if i > 0 else span_lo
        right = out[j].start if j < n else span_hi
        if i > 0 and left > out[i - 1].start + 0.4:
            left = out[i - 1].start + 0.4              # do not inherit a stretched anchor tail
        if right - left < 0.06 * (j - i):
            left = max(span_lo, right - 0.06 * (j - i) - 0.2)
        placed = place_words([w.text for w in out[i:j]], left, right, env)
        if placed:
            for k, pw in zip(range(i, j), placed):
                out[k] = LyricsWord(pw.text, pw.start, pw.end, 0.0, out[k].space)
        i = j
    return out


def check_and_repair(lines: List[LyricsLine], env,
                     spans: Optional[Sequence[Tuple[float, float]]] = None) -> Tuple[List[LyricsLine], CheckReport]:
    """`spans[i]` is the expected (start, end) of line i (the corrected provider
    times); used as outer bounds for repairs and as the anchor when a whole line
    has to be placed from the audio."""
    report = CheckReport(lines=sum(1 for l in lines if l.words))
    if env is None or not env.has_vocals:
        report.untouched_no_audio = report.lines
        return lines, report

    result: List[LyricsLine] = []
    for idx, line in enumerate(lines):
        if not line.words:
            result.append(line)
            continue
        words = list(line.words)
        span_lo, span_hi = (spans[idx] if spans is not None and idx < len(spans)
                            else (words[0].start, words[-1].end))
        next_start = lines[idx + 1].start if idx + 1 < len(lines) else None
        hi_bound = max(span_hi, words[-1].end) + 0.5
        if next_start is not None:
            hi_bound = min(hi_bound, max(next_start, words[-1].end))

        report.total_words += len(words)
        flags = _flag_words(words, env, hi_bound)
        n_flagged = sum(1 for f in flags if f)
        report.flagged_words += n_flagged

        aligned_voiced = env.voiced_fraction(words[0].start, max(words[-1].end, words[0].start + 0.2))
        misplaced = aligned_voiced < LINE_MIN_VOICED

        new_words = words
        status = "clean"
        if n_flagged and not misplaced:
            new_words = _repair_runs(words, flags, env, min(span_lo, words[0].start), hi_bound)
            status = "repaired"
            flags2 = _flag_words(new_words, env, hi_bound)
            if sum(1 for f in flags2 if f) > LINE_REPLACE_FRACTION * len(words):
                misplaced = True

        if misplaced:
            placed = estimate_words_envelope(line.text, span_lo, span_hi, next_start, env)
            if placed:
                new_words = placed
                status = "replaced"
            elif n_flagged:
                status = "repaired"

        if status == "clean":
            report.clean += 1
            result.append(line)
            continue
        if status == "repaired":
            report.repaired += 1
        else:
            report.replaced += 1
            report.notes.append(f"line {idx} re-placed from audio: {line.text[:40]!r}")
        result.append(LyricsLine(text=line.text, start=new_words[0].start, end=new_words[-1].end,
                                 words=new_words, bg_words=line.bg_words, agent=line.agent))
    return result, report
