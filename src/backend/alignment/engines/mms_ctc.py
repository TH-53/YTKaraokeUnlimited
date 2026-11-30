# src/backend/alignment/engines/mms_ctc.py
"""The existing engine: global CTC alignment with MMS wav2vec2 (+ envelope
repair, + Whisper-text fallback), wrapped behind the common interface."""
from typing import List

from ...lyrics.models import LyricsLine
from ..base import AlignerEngine, AlignmentContext


class MmsCtcEngine(AlignerEngine):
    name = "mms_ctc"          # language-agnostic (1000+ languages), any style

    def __init__(self, lyrics_aligner_factory):
        self._factory = lyrics_aligner_factory      # zero-arg -> backend.aligner.LyricsAligner

    def align(self, lines: List[LyricsLine], ctx: AlignmentContext) -> List[LyricsLine]:
        return self._factory().align(ctx.vocal_path, lines,
                                     whisper_aligner_factory=ctx.whisper_factory, env=ctx.env)
