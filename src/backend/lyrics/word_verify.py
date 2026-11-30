# src/backend/lyrics/word_verify.py
"""Audio evidence for word timing that already exists.

Provider word sync (TTML, KRC, YRC, rich-sync) used to be taken on faith: only a gross whole-song
offset was ever checked. Sources differ a lot though -- a different edit of the song, per-line
drift, a few mis-timed words, a crowd-sourced entry that was never proof-read. This module
measures how well word starts agree with the vocal stem and uses that to

  * `verify_provider_words`  shift drifting lines and re-lay broken words (per line, and only when the
                             audio says it is an improvement),
  * `consensus_merge`        compare provider words with an INDEPENDENT forced alignment of the same
                             text and, where the two disagree, keep whichever the audio supports,
  * `choose_candidate`       when several providers returned word timing, pick the one the audio
                             agrees with most instead of trusting list order.

Everything here is pure numpy on the VocalEnvelope: no models, cheap enough to run on every song.
"""
import copy
import logging
from dataclasses import dataclass, field, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .alignment_check import _flag_words, check_and_repair
from .models import LyricsLine, LyricsResult, LyricsWord
from .timing import line_activity_spans, refine_line_shifts, shift_line

logger = logging.getLogger(__name__)

AGREE_TOLERANCE = 0.30          # s: provider and aligner start within this -> the word is confirmed
ONSET_RADIUS = 0.25             # s: how close a syllable attack must be to count as support
IMPROVE_MARGIN = 0.05           # a per-line change must beat the original by this much
ALIGNER_MARGIN = 0.10           # the aligner must beat the provider by this much to replace a word
CANDIDATE_MARGIN = 0.04         # a runner-up must beat the top-ranked source by this much
MIN_GOOD_SCORE = 0.50           # word timing scoring below this is worse than re-aligning from scratch
MIN_SHIFT = 0.04


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def word_support(w: LyricsWord, env, onset_t: np.ndarray) -> float:
    """0..1: is somebody singing where this word starts, and is there a syllable attack there?"""
    voiced = env.voiced_fraction(w.start, w.start + 0.2)
    if onset_t.size:
        near = float(np.min(np.abs(onset_t - w.start)))
        attack = max(0.0, 1.0 - near / ONSET_RADIUS)
    else:
        attack = 0.0
    return 0.6 * voiced + 0.4 * attack


def line_score(line: LyricsLine, env, onset_t: Optional[np.ndarray] = None) -> float:
    if not line.words:
        return 0.0
    if onset_t is None:
        onset_t, _ = env.onset_peaks(0.8)
    flags = _flag_words(line.words, env, line.words[-1].end + 1.0)
    clean = 1.0 - sum(1 for f in flags if f) / len(flags)
    support = sum(word_support(w, env, onset_t) for w in line.words) / len(line.words)
    return 0.6 * clean + 0.4 * support


def audio_timing_score(lines: Sequence[LyricsLine], env) -> float:
    """Word-weighted 0..1 agreement of all word timing with the vocal stem (0 when unmeasurable)."""
    if env is None or not getattr(env, "has_vocals", False):
        return 0.0
    onset_t, _ = env.onset_peaks(0.8)
    total = 0
    acc = 0.0
    for line in lines:
        if line.words:
            acc += line_score(line, env, onset_t) * len(line.words)
            total += len(line.words)
    return acc / total if total else 0.0


# --------------------------------------------------------------------------- #
# 1. verify + repair provider word timing
# --------------------------------------------------------------------------- #

@dataclass
class VerifyReport:
    before: float = 0.0
    after: float = 0.0
    shifted: int = 0
    repaired: int = 0
    kept: int = 0

    def summary(self) -> str:
        return (f"audio agreement {self.before:.2f} -> {self.after:.2f} "
                f"({self.shifted} lines shifted, {self.repaired} repaired, {self.kept} unchanged)")


def verify_provider_words(lines: List[LyricsLine], env) -> Tuple[List[LyricsLine], VerifyReport]:
    """Per line, pick the best of: as delivered / drift-corrected / drift-corrected + repaired."""
    report = VerifyReport()
    if env is None or not getattr(env, "has_vocals", False):
        return lines, report
    onset_t, _ = env.onset_peaks(0.8)
    report.before = audio_timing_score(lines, env)

    spans = line_activity_spans(lines)
    shifts = refine_line_shifts(spans, env)
    shifted = [shift_line(l, s) if abs(s) >= MIN_SHIFT and l.words else l for l, s in zip(lines, shifts)]
    shifted_spans = line_activity_spans(shifted)
    repaired, _ = check_and_repair(shifted, env, shifted_spans)

    out: List[LyricsLine] = []
    for i, original in enumerate(lines):
        if not original.words:
            out.append(original)
            continue
        options = [("kept", original), ("shifted", shifted[i]), ("repaired", repaired[i])]
        base = line_score(original, env, onset_t)
        label, chosen, best = "kept", original, base
        for name, cand in options[1:]:
            sc = line_score(cand, env, onset_t)
            if sc > best + IMPROVE_MARGIN:
                label, chosen, best = name, cand, sc
        out.append(chosen)
        if label == "shifted":
            report.shifted += 1
        elif label == "repaired":
            report.repaired += 1
            if abs(shifts[i]) >= MIN_SHIFT:
                report.shifted += 1
        else:
            report.kept += 1
    report.after = audio_timing_score(out, env)
    return out, report


# --------------------------------------------------------------------------- #
# 2. consensus with an independent forced alignment
# --------------------------------------------------------------------------- #

@dataclass
class ConsensusReport:
    words: int = 0
    agreed: int = 0
    took_aligner: int = 0
    lines_replaced: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def agreement(self) -> float:
        return self.agreed / self.words if self.words else 0.0

    def summary(self) -> str:
        return (f"{self.agreement:.0%} of {self.words} words confirmed by the independent alignment, "
                f"{self.took_aligner} words and {self.lines_replaced} lines taken from it")


def _aligner_support(w: LyricsWord, env, onset_t) -> float:
    sup = word_support(w, env, onset_t)
    return sup * (0.5 if w.confidence == 0.0 else 1.0)        # interpolated words are guesses


def consensus_merge(provider: List[LyricsLine], aligned: List[LyricsLine], env) -> Tuple[List[LyricsLine], ConsensusReport]:
    """Per word keep the provider's (human-made) timing unless the audio clearly prefers the aligner's."""
    report = ConsensusReport()
    if env is None or not getattr(env, "has_vocals", False) or len(provider) != len(aligned):
        report.notes.append("consensus skipped (no audio evidence or line count differs)")
        return provider, report
    onset_t, _ = env.onset_peaks(0.8)
    merged: List[LyricsLine] = []
    for p_line, a_line in zip(provider, aligned):
        if not p_line.words or not a_line.words:
            merged.append(p_line)
            continue
        P, A = p_line.words, a_line.words
        report.words += len(P)
        if len(P) == len(A):
            words: List[LyricsWord] = []
            for p, a in zip(P, A):
                if abs(p.start - a.start) <= AGREE_TOLERANCE:
                    report.agreed += 1
                    words.append(p)
                elif _aligner_support(a, env, onset_t) > word_support(p, env, onset_t) + ALIGNER_MARGIN:
                    report.took_aligner += 1
                    words.append(replace(a, text=p.text, space=p.space))
                else:
                    words.append(p)
            merged.append(replace(p_line, words=words))
            continue
        # different tokenisation: compare the line as a whole
        p_end = P[-1].end
        a_end = A[-1].end
        if abs(P[0].start - A[0].start) <= 0.5 and abs(p_end - a_end) <= 0.8:
            report.agreed += len(P)
            merged.append(p_line)
        elif line_score(a_line, env, onset_t) > line_score(p_line, env, onset_t) + ALIGNER_MARGIN:
            report.lines_replaced += 1
            report.took_aligner += len(P)
            merged.append(replace(p_line, start=a_line.words[0].start, end=a_line.words[-1].end, words=list(A)))
            report.notes.append(f"line replaced by aligner: {p_line.text[:40]!r}")
        else:
            merged.append(p_line)
    return merged, report


# --------------------------------------------------------------------------- #
# 3. several candidates: let the audio decide
# --------------------------------------------------------------------------- #

def choose_candidate(candidates: Sequence[LyricsResult], env, limit: int = 4) -> Tuple[Optional[LyricsResult], List[str]]:
    """`candidates` are ranked best-first. Among the word-synced ones (up to `limit`) the one whose
    timing (after repair) agrees most with the vocal stem wins, but only if it beats the top-ranked
    source by a clear margin. If even the best word timing is poor and a line-synced candidate exists,
    that one is returned instead: the local aligner will time it from the audio."""
    notes: List[str] = []
    if not candidates:
        return None, notes
    if env is None or not getattr(env, "has_vocals", False):
        return candidates[0], notes
    word_cands = [c for c in candidates if c.is_word_synced][:max(1, limit)]
    if not word_cands:
        return candidates[0], notes
    scores = {}
    for c in word_cands:
        fixed, _ = verify_provider_words(copy.deepcopy(c.lines), env)
        scores[c.source] = audio_timing_score(fixed, env)
    notes.append("candidate agreement with the audio: " +
                 ", ".join(f"{s}={v:.2f}" for s, v in scores.items()))
    top = candidates[0]
    chosen = top
    if top.is_word_synced:
        best = max(word_cands, key=lambda c: scores[c.source])
        if best is not top and scores[best.source] >= scores[top.source] + CANDIDATE_MARGIN:
            chosen = best
            notes.append(f"{best.source} preferred over {top.source}: its word timing fits the vocals better")
    if chosen.is_word_synced and scores.get(chosen.source, 0.0) < MIN_GOOD_SCORE:
        line_only = next((c for c in candidates if not c.is_word_synced and c.is_line_synced), None)
        if line_only is not None:
            notes.append(f"word timing from {chosen.source} fits the audio poorly "
                         f"({scores[chosen.source]:.2f}); using {line_only.source} and re-aligning locally")
            chosen = line_only
    return chosen, notes
