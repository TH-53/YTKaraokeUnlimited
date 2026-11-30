# src/backend/alignment/engines/firered.py
"""FireRedASR (AED) for hard vocals -- metal screams, growls, heavy distortion --
where Whisper / wav2vec2 hallucinate or lose the thread.

The ASR gives word timestamps for what it *heard*; the known lyrics are then
laid onto that word stream by the same text diff the Whisper fallback uses
(`WhisperTextAligner`), so a misheard word costs one interpolated word, never
the whole line. Only the AED variant returns timestamps (the LLM variant does
not), so AED is what this engine expects.

The engine uses the FireRedASR add-on from the Setup dialog (setup/firered.py, which runs the
documented FireRedASR2 Python API in its own process). Expert override, wins when set:

    FIRERED_TRANSCRIBER="mypackage.firered_glue:transcribe"

`transcribe(wav_path: str) -> list[{"word", "start", "end", "confidence"}]`.
The engine is unavailable until the add-on is installed or the variable is set and importable.
"""
import importlib
import logging
import os
from typing import Callable, List, Optional

from ...lyrics.models import LyricsLine
from ...search.canonical import VocalStyle
from ..base import AlignerEngine, AlignmentContext

logger = logging.getLogger(__name__)


class _TranscriberAdapter:
    """Duck-types WhisperAligner for WhisperTextAligner."""

    def __init__(self, fn: Callable[[str], List[dict]]):
        self._fn = fn

    def transcribe_with_timestamps(self, audio_path: str, prompt: str = None) -> List[dict]:
        words = self._fn(audio_path) or []
        return [{"word": str(w["word"]).strip(), "start": round(float(w["start"]), 3),
                 "end": round(float(w["end"]), 3), "confidence": round(float(w.get("confidence", 0.5)), 2)}
                for w in words if str(w.get("word", "")).strip()]


class FireRedEngine(AlignerEngine):
    name = "firered"
    styles = {VocalStyle.EXTREME}
    languages = {"en", "zh"}          # FireRedASR2 covers Mandarin/dialects and English

    def __init__(self):
        self._fn: Optional[Callable[[str], List[dict]]] = None

    @staticmethod
    def _runtime() -> Optional[dict]:
        try:
            from ...setup.components import get_manager
            return get_manager().runtime("firered")
        except Exception:
            return None

    def _load(self) -> Optional[Callable[[str], List[dict]]]:
        spec = os.environ.get("FIRERED_TRANSCRIBER", "").strip()
        if ":" not in spec:                                 # no override: the one-click add-on
            rt = self._runtime()
            if rt is None:
                return None
            from ...setup.firered import transcribe as run_worker
            return lambda wav, _rt=rt: run_worker(wav, _rt)
        if self._fn is not None:
            return self._fn
        module, _, attr = spec.partition(":")
        try:
            self._fn = getattr(importlib.import_module(module), attr)
        except Exception as exc:
            logger.warning(f"[align] FIRERED_TRANSCRIBER '{spec}' not importable: {exc!r}")
            return None
        return self._fn

    def is_available(self) -> bool:
        return self._load() is not None

    def transcribe(self, ctx: AlignmentContext) -> Optional[List[LyricsLine]]:
        fn = self._load()
        if fn is None:
            return None
        words = _TranscriberAdapter(fn).transcribe_with_timestamps(ctx.vocal_path)
        return [LyricsLine(text=w["word"], start=w["start"], end=w["end"]) for w in words]

    def align(self, lines: List[LyricsLine], ctx: AlignmentContext) -> List[LyricsLine]:
        fn = self._load()
        if fn is None:
            raise RuntimeError("FireRed transcriber not configured")
        from ...aligner import WhisperTextAligner
        return WhisperTextAligner(_TranscriberAdapter(fn)).align(ctx.vocal_path, lines)
