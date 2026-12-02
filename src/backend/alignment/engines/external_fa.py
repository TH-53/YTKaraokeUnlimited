# src/backend/alignment/engines/external_fa.py
"""SOFA (Singing-Oriented Forced Aligner) and HubertFA adapters.

Both are separate projects, driven as external commands (their dependency
stacks must not leak into this process). The adapter writes one `<n>.wav` +
`<n>.lab` per lyric line into a temp folder, runs the tool once and reads each
`<n>.TextGrid` ("words" tier) back.

  * SOFA is installed with one click from the Setup dialog (setup/sofa.py);
    the engine finds it through the component manifest. `SOFA_CMD` (expert
    override) still wins when set.
  * HubertFA is installed the same way (setup/hubertfa.py); `HUBERTFA_CMD` (expert override) still wins.

Placeholders in a *_CMD override: {wav_dir}, {out_dir}.
"""
import logging
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ...lyrics.models import LyricsLine, LyricsWord
from ...lyrics.timing import natural_seconds
from ...search.canonical import VocalStyle
from ...vocal_activity import ENV_SR, load_mono_16k
from ..base import AlignerEngine, AlignmentContext

logger = logging.getLogger(__name__)

_SILENCE = {"", "sp", "ap", "sil", "<unk>", "pau", "spn"}
_INTERVAL = re.compile(r"xmin\s*=\s*([\d.eE+-]+)\s*xmax\s*=\s*([\d.eE+-]+)\s*text\s*=\s*\"(.*?)\"", re.S)


def parse_textgrid_words(text: str, tier: str = "words") -> List[Tuple[float, float, str]]:
    """Intervals of one tier of a (long-format) Praat TextGrid, silences dropped."""
    parts = re.split(r"item\s*\[\d+\]\s*:", text)
    for part in parts:
        m = re.search(r"name\s*=\s*\"(.*?)\"", part)
        if not m or m.group(1).lower() != tier.lower():
            continue
        return [(float(a), float(b), t.strip()) for a, b, t in _INTERVAL.findall(part)
                if t.strip().lower() not in _SILENCE]
    return []


def _write_wav(path: Path, samples: np.ndarray, sr: int = ENV_SR) -> None:
    from scipy.io import wavfile
    pcm = np.clip(samples, -1.0, 1.0)
    wavfile.write(str(path), sr, (pcm * 32767).astype(np.int16))


def _load_native_mono(path: str) -> Tuple[np.ndarray, int]:
    """The vocal stem as mono float32 at its OWN sample rate.

    The singing aligners are trained on full-band audio (SOFA: 44.1 kHz mel up
    to 16 kHz). Feeding them the 16 kHz analysis copy throws away everything
    above 8 kHz -- exactly where the consonant attacks (s, t, k, ch) live -- so
    the model only sees the vowel and word starts land late."""
    try:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1).astype(np.float32), int(sr)
    except Exception:                                          # noqa: BLE001
        return load_mono_16k(path), ENV_SR


def _quietest_point(env, lo: float, hi: float, prefer: float) -> float:
    """Time in [lo, hi] where a clip can be cut without slicing a word: the
    quietest frame, with a mild pull towards `prefer` (the provider's boundary)."""
    if env is None or getattr(env, "n", 0) == 0 or hi - lo < 2 * env.hop:
        return prefer
    ia, ib = env.i(lo), env.i(hi)
    if ib <= ia:
        return prefer
    level = env.rms_db[ia:ib].astype(np.float64)
    level = np.convolve(level, np.ones(5) / 5.0, mode="same")          # ignore single-frame dips
    t = (np.arange(ia, ib) * env.hop)
    unvoiced_bonus = np.where(env.voiced[ia:ib], 0.0, -12.0)            # a real gap beats a soft vowel
    cost = level + unvoiced_bonus + 8.0 * np.abs(t - prefer)            # 8 dB per second of distance
    return float(t[int(np.argmin(cost))])


class _ExternalFAEngine(AlignerEngine):
    env_cmd = ""
    env_languages = ""
    styles = {VocalStyle.SINGING, VocalStyle.EXTREME}
    PAD = 0.1                  # s of real audio outside each clip's cut points (benchmarked: 0.1 beats 0 and 0.25)
    SILENCE_PAD = 0.0          # digital-silence padding: OFF -- SOFA dumps a line's last words into it
    CUT_SEARCH_BEFORE = 0.6    # s: look this far before the provider's line start for a quiet cut point ...
    CUT_SEARCH_AFTER = 0.3     # ... and this far after it
    LONG_BREAK = 1.5           # s of silence after the line's singing: the clip ends there
    TIMEOUT = 900
    MIN_COVERAGE = 0.7         # share of lines the tool must be able to take

    @property
    def languages(self) -> Optional[Set[str]]:                    # type: ignore[override]
        raw = os.environ.get(self.env_languages, "en")
        return {c.strip().lower()[:2] for c in raw.split(",") if c.strip()} or None

    # -- hooks ---------------------------------------------------------------
    def _command(self, wav_dir: Path, out_dir: Path) -> Optional[List[str]]:
        template = os.environ.get(self.env_cmd, "").strip()
        if not template:
            return None
        return shlex.split(template.format(wav_dir=str(wav_dir), out_dir=str(out_dir)), posix=os.name != "nt")

    def _cwd(self) -> Optional[str]:
        return None

    def _prepare(self, line: LyricsLine) -> Optional[Tuple[str, List[str]]]:
        """(.lab text, display tokens aligned 1:1 with the lab words) or None to skip the line."""
        tokens = line.text.split()
        return (" ".join(tokens), tokens) if tokens else None

    def is_available(self) -> bool:
        return bool(os.environ.get(self.env_cmd, "").strip())

    _GPU_FAILURE = re.compile(r"cudnn|cublas|CUDAExecutionProvider|CUDA error|cuda_kernel|out of memory", re.I)

    def _retry_env(self, proc) -> Optional[Dict[str, str]]:
        """Environment for one retry after a failed run, or None. GPU runtime failures (missing
        cuDNN, out of memory) are retried on the CPU."""
        if self._GPU_FAILURE.search((proc.stderr or "") + (proc.stdout or "")):
            return {"YTK_ORT_PROVIDERS": "CPUExecutionProvider", "CUDA_VISIBLE_DEVICES": "-1"}
        return None

    # -- run -------------------------------------------------------------------
    def _clip_bounds(self, lines: List[LyricsLine], jobs: list, env, total: float) -> Dict[int, Tuple[float, float]]:
        """(start, end) of the audio clip for every job.

        The old clip ran from 0.6 s before the line to 0.6 s INTO the next line, so
        the aligner had to put the next line's first syllables somewhere -- it
        stretched this line's last word over them, or crushed words to 0 ms at the
        clip edge. Now each boundary is cut at the quietest point near the
        provider's line start, and a clip stops at a long break after the singing."""
        starts = [l.start for l in lines]
        cut_cache: Dict[int, float] = {}

        def cut_before(i: int) -> float:               # cut point between line i-1 and line i
            if i not in cut_cache:
                t = starts[i]
                lo = t - self.CUT_SEARCH_BEFORE
                if i > 0:
                    lo = max(lo, (starts[i - 1] + t) / 2.0)
                hi = t + self.CUT_SEARCH_AFTER
                if i + 1 < len(starts):
                    hi = min(hi, (t + starts[i + 1]) / 2.0)
                cut_cache[i] = max(0.0, _quietest_point(env, max(0.0, lo), max(lo, hi), t))
            return cut_cache[i]

        bounds: Dict[int, Tuple[float, float]] = {}
        for n, (i, _lab, tokens) in enumerate(jobs):
            a = cut_before(i)
            b = cut_before(i + 1) if i + 1 < len(lines) else min(total, starts[i] + 12.0)
            if env is not None and getattr(env, "has_vocals", False):
                # End the clip at a long instrumental break once enough singing for this
                # line's text has been heard (the break belongs to nobody; letting the
                # aligner see it only invites it to stretch the last word over bleed).
                need = 0.6 * natural_seconds(" ".join(tokens))
                covered, covered_end = 0.0, None
                for s, e in env.segments_between(a, b, self.LONG_BREAK):
                    if covered_end is not None and covered >= need:
                        break
                    covered += e - s
                    covered_end = e
                if covered_end is not None:
                    b = min(b, covered_end + 0.35)
            a = max(0.0, a - self.PAD)
            b = min(total, max(b + self.PAD, a + 0.8))
            bounds[n] = (a, b)
        return bounds

    def align(self, lines: List[LyricsLine], ctx: AlignmentContext) -> List[LyricsLine]:
        samples, sr = _load_native_mono(ctx.vocal_path)
        total = samples.size / sr
        env = ctx.env
        jobs = []                                          # (line index, lab text, tokens)
        wanted = 0
        focus = getattr(ctx, "focus_lines", None)           # gap filling: only these lines are needed
        for i, l in enumerate(lines):
            if not l.text.strip() or (focus is not None and i not in focus):
                continue
            wanted += 1
            prep = self._prepare(l)
            if prep:
                jobs.append((i, *prep))
        if not jobs or len(jobs) < self.MIN_COVERAGE * wanted:
            raise RuntimeError(f"{self.name}: only {len(jobs)}/{wanted} lines are usable "
                               f"(unknown words) -- leaving this song to the next engine")
        bounds = self._clip_bounds(lines, jobs, env, total)
        with tempfile.TemporaryDirectory(prefix=f"{self.name}_") as tmp:
            wav_dir, out_dir = Path(tmp, "in"), Path(tmp, "out")
            wav_dir.mkdir(); out_dir.mkdir()
            offsets: Dict[int, float] = {}
            pad = np.zeros(int(self.SILENCE_PAD * sr), dtype=np.float32)
            for n, (i, lab, _tokens) in enumerate(jobs):
                a, b = bounds[n]
                # Silence instead of the neighbours' singing around the clip: with real audio
                # there the aligner crushed a word onto the clip edge or stretched the last
                # word into the next line.
                clip = np.concatenate((pad, samples[int(a * sr):int(b * sr)], pad))
                _write_wav(wav_dir / f"{n}.wav", clip, sr)
                (wav_dir / f"{n}.lab").write_text(lab, encoding="utf-8")
                offsets[n] = a - self.SILENCE_PAD
            cmd = self._command(wav_dir, out_dir)
            if not cmd:
                raise RuntimeError(f"{self.name} is not installed")
            kwargs = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=self.TIMEOUT,
                                  cwd=self._cwd(), **kwargs)
            retry_env = self._retry_env(proc) if proc.returncode != 0 else None
            if retry_env:
                logger.info(f"[align] {self.name}: GPU run failed ({proc.stderr.strip()[-160:]!r}); retrying on the CPU")
                proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=self.TIMEOUT,
                                      cwd=self._cwd(), env={**os.environ, **retry_env}, **kwargs)
            if proc.returncode != 0:
                raise RuntimeError(f"{self.name} exited {proc.returncode}: {proc.stderr[-300:]}")
            result = list(lines)
            ok = 0
            for n, (i, _lab, tokens) in enumerate(jobs):
                # SOFA writes next to the input, other tools into out_dir: look in both
                grid = next(iter(wav_dir.rglob(f"{n}.TextGrid")), None) or next(iter(out_dir.rglob(f"{n}.TextGrid")), None)
                if grid is None:
                    continue
                words = parse_textgrid_words(grid.read_text(encoding="utf-8", errors="ignore"))
                if not words or len(words) != len(tokens):
                    continue                              # count mismatch: keep the old timing for this line
                line = lines[i]
                lo, hi = bounds[n]
                ws = [LyricsWord(text=tok, start=round(min(max(offsets[n] + s, lo), hi), 3),
                                 end=round(min(max(offsets[n] + e, lo), hi), 3))
                      for tok, (s, e, _t) in zip(tokens, words)]
                result[i] = LyricsLine(text=line.text, start=ws[0].start, end=ws[-1].end, words=ws,
                                       bg_words=line.bg_words, agent=line.agent)
                ok += 1
            if ok == 0:
                raise RuntimeError(f"{self.name} produced no usable TextGrid")
            logger.info(f"[align] {self.name}: {ok}/{len(jobs)} lines aligned")
            return result


_WORD_RE = re.compile(r"[^a-z']+")
_dict_cache: Dict[str, Tuple[float, Dict[str, str]]] = {}


def _dictionary_words(path: str) -> Dict[str, str]:
    """lower-case word -> the spelling the dictionary file uses (the .lab must use that spelling)."""
    mtime = os.path.getmtime(path)
    hit = _dict_cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    words: Dict[str, str] = {}
    for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        w = ln.split("\t", 1)[0].strip()
        if w:
            words.setdefault(w.lower(), w)
    _dict_cache[path] = (mtime, words)
    return words


def _prepare_with_dictionary(line: LyricsLine, dictionary_path: str) -> Optional[Tuple[str, List[str]]]:
    """(.lab text, display tokens 1:1 with it) when every word of the line is in the tool's dictionary, else
    None (the tool's own g2p would fail on it, so the line is left to the next engine)."""
    known = _dictionary_words(dictionary_path)
    words, shown = [], []
    for tok in line.text.split():
        norm = _WORD_RE.sub("", tok.lower().replace("\u2019", "'")).strip("'")
        if not norm:
            if shown:                                       # lone punctuation: glue onto the previous word
                shown[-1] += " " + tok
            continue
        if norm not in known:
            return None
        words.append(known[norm])
        shown.append(tok)
    return (" ".join(words), shown) if words else None


class SOFAEngine(_ExternalFAEngine):
    name = "sofa"
    env_cmd, env_languages = "SOFA_CMD", "SOFA_LANGUAGES"

    @staticmethod
    def _runtime() -> Optional[dict]:
        try:
            from ...setup.components import get_manager
            return get_manager().runtime("sofa")
        except Exception:
            return None

    def is_available(self) -> bool:
        return super().is_available() or self._runtime() is not None

    def _command(self, wav_dir, out_dir):
        if os.environ.get(self.env_cmd, "").strip():
            return super()._command(wav_dir, out_dir)
        rt = self._runtime()
        if not rt:
            return None
        from ...setup.sofa import sofa_command
        return sofa_command(rt["python"], Path(rt["src_path"]), Path(rt["ckpt_path"]),
                            Path(rt["dictionary_path"]), wav_dir)

    def _cwd(self):
        rt = self._runtime()
        return rt["src_path"] if rt else None

    def _prepare(self, line):
        rt = self._runtime()
        if not rt:                                          # env-override path: trust the user's setup
            return super()._prepare(line)
        return _prepare_with_dictionary(line, rt["dictionary_path"])


class HubertFAEngine(_ExternalFAEngine):
    name = "hubertfa"
    env_cmd, env_languages = "HUBERTFA_CMD", "HUBERTFA_LANGUAGES"

    @staticmethod
    def _runtime() -> Optional[dict]:
        try:
            from ...setup.components import get_manager
            return get_manager().runtime("hubertfa")
        except Exception:
            return None

    def is_available(self) -> bool:
        return super().is_available() or self._runtime() is not None

    def _command(self, wav_dir, out_dir):
        if os.environ.get(self.env_cmd, "").strip():
            return super()._command(wav_dir, out_dir)
        rt = self._runtime()
        if not rt:
            return None
        from ...setup.hubertfa import runtime_command
        return runtime_command(rt, wav_dir)

    def _cwd(self):
        rt = self._runtime()
        return rt["src_path"] if rt else None

    def _prepare(self, line):
        rt = self._runtime()
        if not rt or os.environ.get(self.env_cmd, "").strip():     # env-override path: trust the user's setup
            return super()._prepare(line)
        return _prepare_with_dictionary(line, rt["dictionary_path"])
