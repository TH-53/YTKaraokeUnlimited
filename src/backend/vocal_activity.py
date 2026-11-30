# src/backend/vocal_activity.py
"""
Cheap, dependency-light analysis of the isolated vocal stem: *when is somebody
actually singing?*

Everything the lyric-timing code needs to stop treating a line as "N words at
one fixed speed" comes from here:

  * `voiced`   -- boolean mask at 10 ms resolution (singing / not singing)
  * `onset`    -- energy-rise strength per frame (a syllable starts here)
  * helpers to ask "how much of [a, b] is voiced", "where does the voiced run
    that starts at t end", "which voiced segments lie inside this line", ...

Pure numpy (+ soundfile/scipy only for reading the wav). No torch, no model,
no network -- computing it for a 4 minute stem takes well under a second, so it
is safe to run for every track.

The thresholds are *relative to the track itself* (percentiles of its own
loudness), because the vocal stem produced by a subtraction-style separator
(mix - instrumental) always carries some residual bleed whose level differs
from song to song.
"""
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

ENV_SR = 16000
HOP = 160            # 10 ms
WIN = 400            # 25 ms analysis window
HOP_SECONDS = HOP / ENV_SR

# Voiced detection (all in dB relative to the track's own loudness)
ON_BELOW_PEAK_DB = 28.0     # a frame counts as singing if within 28 dB of the p95 level ...
ON_ABOVE_FLOOR_DB = 8.0     # ... and at least 8 dB above the p10 (noise floor) level
HYSTERESIS_DB = 4.0
ABSOLUTE_FLOOR_DB = -62.0   # below this there is nothing but digital silence / dither
NO_VOCALS_P95_DB = -58.0    # whole stem quieter than this -> no vocals at all
FILL_GAP_SECONDS = 0.08     # plosives / consonant closures inside a word
MIN_SEGMENT_SECONDS = 0.06


def load_mono_16k(path: str) -> np.ndarray:
    """Read any wav the separator produced as mono float32 at 16 kHz.

    Deliberately does NOT use torchaudio.load: recent torchaudio releases moved
    audio decoding to torchcodec, so a plain `pip install torchaudio` can no
    longer be trusted to read a wav file.
    """
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
    except ImportError:
        from scipy.io import wavfile
        sr, raw = wavfile.read(path)
        if raw.dtype == np.int16:
            data = raw.astype(np.float32) / 32768.0
        elif raw.dtype == np.int32:
            data = raw.astype(np.float32) / 2147483648.0
        elif raw.dtype == np.uint8:
            data = (raw.astype(np.float32) - 128.0) / 128.0
        else:
            data = raw.astype(np.float32)
        mono = data.mean(axis=1) if data.ndim == 2 else data
    return resample_mono(mono, sr, ENV_SR)


def resample_mono(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if sr == target_sr or x.size == 0:
        return x
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(sr), int(target_sr))
    return resample_poly(x, target_sr // g, sr // g).astype(np.float32)


def _runs(mask: np.ndarray) -> List[Tuple[int, int, bool]]:
    """Run-length encode a boolean array -> [(start, end_exclusive, value)]."""
    if mask.size == 0:
        return []
    change = np.flatnonzero(np.diff(mask.astype(np.int8))) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [mask.size]))
    return [(int(s), int(e), bool(mask[s])) for s, e in zip(starts, ends)]


def _fill_short_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = mask.copy()
    runs = _runs(mask)
    for s, e, v in runs:
        if not v and (e - s) <= max_gap and s > 0 and e < mask.size:
            out[s:e] = True
    return out


def _drop_short_segments(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.copy()
    for s, e, v in _runs(mask):
        if v and (e - s) < min_len:
            out[s:e] = False
    return out


@dataclass
class VocalEnvelope:
    rms_db: np.ndarray
    voiced: np.ndarray
    onset: np.ndarray
    hop: float = HOP_SECONDS
    _cum: np.ndarray = field(default=None, repr=False)
    _segment_cache: Dict[float, List[Tuple[float, float]]] = field(default_factory=dict, repr=False)
    _onset_cache: Optional[Tuple[np.ndarray, np.ndarray]] = field(default=None, repr=False)

    def __post_init__(self):
        self._cum = np.concatenate(([0], np.cumsum(self.voiced.astype(np.int64))))

    # ---- construction --------------------------------------------------------

    @classmethod
    def from_samples(cls, samples: np.ndarray, sr: int = ENV_SR) -> "VocalEnvelope":
        x = resample_mono(samples, sr, ENV_SR).astype(np.float64)
        if x.size < WIN:
            empty = np.zeros(0)
            return cls(empty, empty.astype(bool), empty)
        x = np.pad(x, (WIN // 2, WIN // 2))                  # frame i is centred on i * hop
        cs = np.concatenate(([0.0], np.cumsum(x * x)))
        n_frames = (x.size - WIN) // HOP + 1
        idx = np.arange(n_frames) * HOP
        energy = (cs[idx + WIN] - cs[idx]) / WIN
        rms_db = 10.0 * np.log10(energy + 1e-12)

        p95 = float(np.percentile(rms_db, 95))
        p10 = float(np.percentile(rms_db, 10))
        if p95 < NO_VOCALS_P95_DB:
            voiced = np.zeros(n_frames, dtype=bool)
        else:
            on = max(p95 - ON_BELOW_PEAK_DB, p10 + ON_ABOVE_FLOOR_DB, ABSOLUTE_FLOOR_DB)
            off = on - HYSTERESIS_DB
            voiced = np.zeros(n_frames, dtype=bool)
            active = False
            for i in range(n_frames):
                v = rms_db[i]
                active = (v >= off) if active else (v >= on)
                voiced[i] = active
            voiced = _fill_short_gaps(voiced, int(round(FILL_GAP_SECONDS / HOP_SECONDS)))
            voiced = _drop_short_segments(voiced, int(round(MIN_SEGMENT_SECONDS / HOP_SECONDS)))

        # Onset strength: positive energy rise over ~30 ms on a lightly smoothed
        # dB curve, normalised so that ~1.0 means "a clear syllable attack".
        smooth = np.convolve(rms_db, np.ones(3) / 3.0, mode="same")
        rise = np.zeros_like(smooth)
        rise[3:] = smooth[3:] - smooth[:-3]
        rise = np.maximum(rise, 0.0)
        rise[~voiced] = 0.0
        ref = np.percentile(rise[rise > 0], 90) if np.any(rise > 0) else 1.0
        onset = rise / max(ref, 1e-6)
        return cls(rms_db, voiced, onset)

    @classmethod
    def from_file(cls, path: str) -> "VocalEnvelope":
        return cls.from_samples(load_mono_16k(path), ENV_SR)

    @classmethod
    def try_from_file(cls, path: str) -> Optional["VocalEnvelope"]:
        try:
            env = cls.from_file(str(path))
            return env if env.n > 0 else None
        except Exception as exc:
            logger.warning(f"[timing] could not analyse vocal activity ({exc}); "
                           f"falling back to purely text-based timing estimates.")
            return None

    # ---- basic queries ---------------------------------------------------------

    @property
    def n(self) -> int:
        return int(self.voiced.size)

    @property
    def duration(self) -> float:
        return self.n * self.hop

    @property
    def has_vocals(self) -> bool:
        return self.n > 0 and bool(self.voiced.any())

    def i(self, t: float) -> int:
        return int(min(max(round(t / self.hop), 0), self.n))

    def t(self, i: int) -> float:
        return i * self.hop

    def voiced_fraction(self, a: float, b: float) -> float:
        ia, ib = self.i(a), self.i(b)
        if ib <= ia:
            return 0.0
        return float(self._cum[ib] - self._cum[ia]) / (ib - ia)

    def segments(self, min_gap: float = 0.25) -> List[Tuple[float, float]]:
        """Voiced segments, with silences shorter than `min_gap` bridged -- i.e.
        the *phrases* (a gap >= min_gap is a real pause, a shorter one is just
        articulation)."""
        key = round(float(min_gap), 3)
        cached = self._segment_cache.get(key)
        if cached is not None:
            return cached
        gap_frames = max(1, int(round(min_gap / self.hop)))
        merged = _fill_short_gaps(self.voiced, gap_frames - 1)
        segs = [(self.t(s), self.t(e)) for s, e, v in _runs(merged) if v]
        self._segment_cache[key] = segs
        return segs

    def segments_between(self, a: float, b: float, min_gap: float = 0.25) -> List[Tuple[float, float]]:
        out = []
        for s, e in self.segments(min_gap):
            if e <= a:
                continue
            if s >= b:
                break
            out.append((max(s, a), min(e, b)))
        return [(s, e) for s, e in out if e - s > 1e-3]

    def last_voiced_end(self, a: float, b: float) -> Optional[float]:
        ia, ib = self.i(a), self.i(b)
        if ib <= ia:
            return None
        idx = np.flatnonzero(self.voiced[ia:ib])
        return self.t(ia + int(idx[-1]) + 1) if idx.size else None

    def voiced_run_end(self, t: float, limit: float, tolerance: float = 0.05) -> float:
        """If singing is going on at `t` (within `tolerance`), follow the voiced
        run forward until it stops or `limit`; returns the end time (== t when
        nothing is sung there)."""
        i0 = self.i(t)
        lim = self.i(limit)
        tol = max(1, int(round(tolerance / self.hop)))
        window = self.voiced[max(0, i0 - tol): min(self.n, i0 + tol)]
        if window.size == 0 or not window.any():
            return t
        i = i0
        while i < lim and i < self.n and self.voiced[i]:
            i += 1
        return max(t, self.t(i))

    def onset_peaks(self, min_strength: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
        """(times, strengths) of clear syllable attacks."""
        if self._onset_cache is None:
            o = self.onset
            if o.size == 0:
                self._onset_cache = (np.zeros(0), np.zeros(0))
            else:
                k = 4
                padded = np.pad(o, (k, k))
                local_max = np.ones(o.size, dtype=bool)
                for d in range(1, k + 1):
                    local_max &= o >= padded[k - d: k - d + o.size]
                    local_max &= o > padded[k + d: k + d + o.size]
                idx = np.flatnonzero(local_max & (o > 0.0))
                self._onset_cache = (idx * self.hop, o[idx])
        times, strengths = self._onset_cache
        keep = strengths >= min_strength
        return times[keep], strengths[keep]

    def nearest_onset(self, t: float, window: float, min_strength: float = 0.6) -> Optional[float]:
        times, _ = self.onset_peaks(min_strength)
        if times.size == 0:
            return None
        j = int(np.argmin(np.abs(times - t)))
        return float(times[j]) if abs(times[j] - t) <= window else None
