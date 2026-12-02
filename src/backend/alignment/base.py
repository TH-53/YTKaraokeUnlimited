# src/backend/alignment/base.py
"""Interface every forced-alignment / ASR backend implements, so the router can
swap MMS-CTC, SOFA, HubertFA and FireRedASR without the pipeline caring."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Set

from ..lyrics.models import LyricsLine
from ..pipeline_config import ProcessingConfig
from ..search.canonical import VocalStyle


@dataclass
class AlignmentContext:
    vocal_path: str
    config: ProcessingConfig
    style: VocalStyle = VocalStyle.SINGING
    language: Optional[str] = None          # ISO-639-1 of the sung language, when known
    env: object = None                      # vocal_activity.VocalEnvelope of the stem
    whisper_factory: object = None          # zero-arg callable -> WhisperAligner (last resort)
    preferred_engine: str = "auto"          # user setting: "auto" (MMS first) or a singing engine's name
    focus_lines: Optional[frozenset] = None # gap filling: only these line indices need word timing


class AlignerEngine(ABC):
    """One alignment backend. Heavy imports belong in `is_available`/`align`,
    never at module import time."""

    name: str = "base"
    #: ISO-639-1 codes this engine is trained for; None = language-agnostic.
    languages: Optional[Set[str]] = None
    #: voice styles it is meant for; None = all.
    styles: Optional[Set[VocalStyle]] = None

    def is_available(self) -> bool:
        return True

    def can_handle(self, ctx: AlignmentContext) -> bool:
        if self.styles is not None and ctx.style not in self.styles:
            return False
        if self.languages is not None and ctx.language and ctx.language[:2] not in self.languages:
            return False
        return True

    @abstractmethod
    def align(self, lines: List[LyricsLine], ctx: AlignmentContext) -> List[LyricsLine]:
        """Return `lines` with word timings. May raise; the router falls back."""

    def transcribe(self, ctx: AlignmentContext) -> Optional[List[LyricsLine]]:
        """Free transcription (ASR engines only)."""
        return None
