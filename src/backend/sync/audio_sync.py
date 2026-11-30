# src/backend/sync/audio_sync.py
"""Original-vs-karaoke verification and timeline mapping (Bug B).

A pre-made karaoke upload often has a count-in, a longer outro or a changed
arrangement. Lyrics aligned on the studio vocals are therefore mapped onto the
karaoke timeline by DTW over chroma features (original instrumental stem vs.
karaoke audio -- both vocal-free, so they genuinely match), and the mapping is
only trusted when it is reliable:

  * `compare_durations`   cheap metadata gate (every tier)
  * `match_timelines`     DTW (Maximum Accuracy)  -> TimeMap + reliability numbers
  * `map_lines`           re-time lyric lines through the TimeMap

numpy/scipy only; a 4 minute song takes well under a second.
"""
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from ..lyrics.models import LyricsLine, LyricsWord

logger = logging.getLogger(__name__)

SR = 16000
HOP = 3200                    # 0.2 s per frame
NFFT = 4096
FRAME_SECONDS = HOP / SR
STEP_PENALTY = 0.12           # extra cost of a non-diagonal step (keeps the path straight)
MATCH_SIM = 0.6               # cosine similarity that counts as "same music"


# ---------------------------------------------------------------- durations --
@dataclass
class DurationVerdict:
    ok: bool
    delta: Optional[float]
    note: str = ""


def compare_durations(canonical: Optional[float], candidate: Optional[float],
                      tolerance: float) -> DurationVerdict:
    """Metadata-only check. Unknown durations pass (nothing to compare), but
    say so, so callers can decide to verify by audio instead."""
    if not canonical or not candidate:
        return DurationVerdict(True, None, "duration unknown; not verified")
    delta = abs(float(candidate) - float(canonical))
    if delta <= tolerance:
        return DurationVerdict(True, delta, f"within {tolerance:.0f}s")
    return DurationVerdict(False, delta, f"candidate is {delta:.0f}s off the studio track (limit {tolerance:.0f}s)")


# ------------------------------------------------------------------ features --
def chroma_frames(samples: np.ndarray, sr: int = SR) -> np.ndarray:
    """(frames, 12) L2-normalised, log-compressed chroma at 0.2 s resolution.
    Silent frames stay all-zero."""
    from scipy.signal import stft
    x = np.asarray(samples, dtype=np.float32)
    if x.size < NFFT:
        x = np.pad(x, (0, NFFT - x.size))
    f, _, Z = stft(x, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    mag = np.abs(Z)
    sel = (f >= 55.0) & (f <= 2000.0)
    pitch_class = (np.round(12.0 * np.log2(f[sel] / 440.0)).astype(int) + 9) % 12
    mag = np.log1p(100.0 * mag[sel])
    chroma = np.zeros((12, mag.shape[1]), dtype=np.float32)
    for pc in range(12):
        chroma[pc] = mag[pitch_class == pc].sum(axis=0)
    chroma = chroma.T
    # light temporal smoothing (CENS-like) so single transients do not dominate
    k = np.ones(5, dtype=np.float32) / 5.0
    chroma = np.stack([np.convolve(chroma[:, c], k, mode="same") for c in range(12)], axis=1)
    norm = np.linalg.norm(chroma, axis=1, keepdims=True)
    quiet = norm[:, 0] < 1e-3 * max(float(norm.max()), 1e-9)
    out = chroma / np.maximum(norm, 1e-9)
    out[quiet] = 0.0
    return out


# ----------------------------------------------------------------------- DTW --
def dtw_path(cost: np.ndarray, penalty: float = STEP_PENALTY) -> np.ndarray:
    """Optimal monotone path from (0,0) to (N-1,M-1); returns (K,2) of (i,j).
    Row recursion is vectorised with a running minimum, so it is O(N*M) numpy."""
    n, m = cost.shape
    D = np.full((n, m), np.inf, dtype=np.float64)
    inf = np.inf
    prev = None
    for i in range(n):
        mm = np.full(m, inf)
        if prev is None:
            mm[0] = 0.0
        else:
            mm[1:] = np.minimum(prev[:-1], prev[1:] + penalty)
            mm[0] = prev[0] + penalty
        S = np.cumsum(cost[i] + penalty)
        S_prev = np.concatenate(([0.0], S[:-1]))
        D[i] = S - penalty + np.minimum.accumulate(mm - S_prev)
        prev = D[i]
    i, j = n - 1, m - 1
    path = [(i, j)]
    while i > 0 or j > 0:
        options = []
        if i > 0 and j > 0:
            options.append((D[i - 1, j - 1], i - 1, j - 1))
        if i > 0:
            options.append((D[i - 1, j] + penalty, i - 1, j))
        if j > 0:
            options.append((D[i, j - 1] + penalty, i, j - 1))
        _, i, j = min(options, key=lambda o: o[0])
        path.append((i, j))
    return np.array(path[::-1])


# ------------------------------------------------------------------- results --
@dataclass
class TimeMap:
    """Monotone mapping reference time -> target time (seconds)."""
    ref_t: np.ndarray
    tgt_t: np.ndarray

    def __call__(self, t: float) -> float:
        if t <= self.ref_t[0]:
            return float(t - self.ref_t[0] + self.tgt_t[0])
        if t >= self.ref_t[-1]:
            return float(t - self.ref_t[-1] + self.tgt_t[-1])
        return float(np.interp(t, self.ref_t, self.tgt_t))

    def local_slope(self, a: float, b: float) -> float:
        da = self(b) - self(a)
        return da / (b - a) if b > a else 1.0


@dataclass
class SyncResult:
    ok: bool
    tmap: Optional[TimeMap] = None
    match_quality: float = 0.0        # share of path frames where the music really matches
    slope_agreement: float = 0.0      # share of 10 s windows played at ~normal speed
    offset_start: float = 0.0         # karaoke time of the reference's t=0
    notes: List[str] = field(default_factory=list)

    def line_reliability(self, lines: Sequence[LyricsLine]) -> float:
        """Share of lyric lines whose stretch of the timeline is mapped at ~1x speed."""
        if not self.tmap:
            return 0.0
        spans = [(l.start, l.end if l.end else l.start + 2.0) for l in lines if l.text.strip()]
        if not spans:
            return 1.0
        good = sum(1 for a, b in spans if 0.8 <= self.tmap.local_slope(a, max(b, a + 1.0)) <= 1.25)
        return good / len(spans)


def match_timelines(ref_samples: np.ndarray, target_samples: np.ndarray, sr: int = SR,
                    min_quality: float = MATCH_SIM, min_slope_agreement: float = 0.7) -> SyncResult:
    """Map the REFERENCE (studio instrumental) timeline onto the TARGET (karaoke)."""
    A, B = chroma_frames(ref_samples, sr), chroma_frames(target_samples, sr)
    if len(A) < 20 or len(B) < 20:
        return SyncResult(False, notes=["audio too short to compare"])
    sim = A @ B.T
    # silence matches silence: neutral cost instead of the maximum
    silent_a, silent_b = (np.abs(A).sum(1) == 0), (np.abs(B).sum(1) == 0)
    cost = 1.0 - sim
    cost[np.ix_(silent_a, silent_b)] = 0.0
    path = dtw_path(cost)

    sims = sim[path[:, 0], path[:, 1]]
    voiced = ~(silent_a[path[:, 0]] | silent_b[path[:, 1]])
    quality = float((sims[voiced] >= MATCH_SIM).mean()) if voiced.any() else 0.0

    n = len(A)
    j_for_i = np.zeros(n)
    for i in range(n):
        js = path[path[:, 0] == i, 1]
        j_for_i[i] = float(np.median(js))
    j_for_i = np.maximum.accumulate(j_for_i)
    smooth = np.convolve(np.pad(j_for_i, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")
    ref_t = np.arange(n) * FRAME_SECONDS
    tgt_t = np.maximum.accumulate(smooth) * FRAME_SECONDS
    tmap = TimeMap(ref_t, tgt_t)

    win = int(10.0 / FRAME_SECONDS)
    slopes = [(tgt_t[k + win] - tgt_t[k]) / (win * FRAME_SECONDS) for k in range(0, max(1, n - win), win // 2)]
    agreement = float(np.mean([0.8 <= s <= 1.25 for s in slopes])) if slopes else 0.0

    res = SyncResult(ok=quality >= min_quality and agreement >= min_slope_agreement, tmap=tmap,
                     match_quality=quality, slope_agreement=agreement, offset_start=float(tmap(0.0)))
    res.notes.append(f"match {quality:.2f}, normal-speed windows {agreement:.2f}, "
                     f"start offset {res.offset_start:+.1f}s, "
                     f"ends at {tmap(len(A) * FRAME_SECONDS):.0f}s on target")
    return res


# ------------------------------------------------------------------- mapping --
def _mv(words: List[LyricsWord], tmap: TimeMap) -> List[LyricsWord]:
    out = []
    for w in words:
        s, e = tmap(w.start), tmap(w.end)
        out.append(LyricsWord(w.text, round(s, 3), round(max(e, s + 0.02), 3), w.confidence, w.space))
    return out


def map_lines(lines: Sequence[LyricsLine], tmap: TimeMap) -> List[LyricsLine]:
    out = []
    for l in lines:
        s = tmap(l.start)
        e = tmap(l.end) if l.end is not None else None
        out.append(LyricsLine(text=l.text, start=round(s, 3), end=None if e is None else round(e, 3),
                              words=_mv(l.words, tmap), bg_words=_mv(l.bg_words, tmap), agent=l.agent))
    return out


# --------------------------------------------------------------- audio warping --
def warp_to_target(ref_audio: np.ndarray, sr: int, tmap: TimeMap, target_seconds: float,
                   knot_seconds: float = 2.0) -> np.ndarray:
    """Re-time reference audio (n, channels) onto the karaoke timeline described by `tmap`.

    Used to give a karaoke track a guide-vocal stem: the separated studio vocals are shifted /
    stretched so they line up with the karaoke instrumental. The DTW map is sampled every
    `knot_seconds` and interpolated linearly: a 0.2 s DTW path jitters, and playing audio through
    that jitter directly would wobble the pitch; the coarser map only follows real tempo / offset
    changes. Parts of the karaoke with no counterpart in the reference stay silent.
    """
    ref_audio = np.asarray(ref_audio, dtype=np.float32)
    if ref_audio.ndim == 1:
        ref_audio = ref_audio[:, None]
    n_ref, channels = ref_audio.shape
    ref_seconds = n_ref / float(sr)
    knots_ref = np.unique(np.append(np.arange(0.0, ref_seconds, knot_seconds), ref_seconds))
    knots_tgt = np.maximum.accumulate(np.array([tmap(float(t)) for t in knots_ref]))
    knots_tgt = knots_tgt + np.arange(len(knots_tgt)) * 1e-6          # strictly increasing for interp

    n_out = max(0, int(round(target_seconds * sr)))
    t_out = np.arange(n_out) / float(sr)
    ref_pos = np.interp(t_out, knots_tgt, knots_ref)
    before, after = t_out < knots_tgt[0], t_out > knots_tgt[-1]
    ref_pos[before] = knots_ref[0] + (t_out[before] - knots_tgt[0])     # same speed outside the map
    ref_pos[after] = knots_ref[-1] + (t_out[after] - knots_tgt[-1])
    pos = ref_pos * sr
    valid = (pos >= 0) & (pos <= n_ref - 1)
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, max(n_ref - 2, 0))
    frac = (pos - i0).astype(np.float32)
    out = np.zeros((n_out, channels), dtype=np.float32)
    for c in range(channels):
        x = ref_audio[:, c]
        y = x[i0] * (1.0 - frac) + x[np.minimum(i0 + 1, n_ref - 1)] * frac
        out[:, c] = np.where(valid, y, 0.0)
    return out
