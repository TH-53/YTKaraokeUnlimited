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


class _ExternalFAEngine(AlignerEngine):
    env_cmd = ""
    env_languages = ""
    styles = {VocalStyle.SINGING, VocalStyle.EXTREME}
    PAD = 0.6                  # s of context around each line's clip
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

    # -- run -------------------------------------------------------------------
    def align(self, lines: List[LyricsLine], ctx: AlignmentContext) -> List[LyricsLine]:
        samples = load_mono_16k(ctx.vocal_path)
        total = samples.size / ENV_SR
        jobs = []                                          # (line index, lab text, tokens)
        wanted = 0
        for i, l in enumerate(lines):
            if not l.text.strip():
                continue
            wanted += 1
            prep = self._prepare(l)
            if prep:
                jobs.append((i, *prep))
        if not jobs or len(jobs) < self.MIN_COVERAGE * wanted:
            raise RuntimeError(f"{self.name}: only {len(jobs)}/{wanted} lines are usable "
                               f"(unknown words) -- leaving this song to the next engine")
        with tempfile.TemporaryDirectory(prefix=f"{self.name}_") as tmp:
            wav_dir, out_dir = Path(tmp, "in"), Path(tmp, "out")
            wav_dir.mkdir(); out_dir.mkdir()
            offsets: Dict[int, float] = {}
            for n, (i, lab, _tokens) in enumerate(jobs):
                line = lines[i]
                nxt = lines[i + 1].start if i + 1 < len(lines) else line.start + 8.0
                a = max(0.0, line.start - self.PAD)
                b = min(total, max(nxt, line.start + 1.0) + self.PAD)
                _write_wav(wav_dir / f"{n}.wav", samples[int(a * ENV_SR):int(b * ENV_SR)])
                (wav_dir / f"{n}.lab").write_text(lab, encoding="utf-8")
                offsets[n] = a
            cmd = self._command(wav_dir, out_dir)
            if not cmd:
                raise RuntimeError(f"{self.name} is not installed")
            kwargs = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.TIMEOUT,
                                  cwd=self._cwd(), **kwargs)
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
                ws = [LyricsWord(text=tok, start=round(offsets[n] + s, 3), end=round(offsets[n] + e, 3))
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
