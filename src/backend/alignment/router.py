# src/backend/alignment/router.py
"""Chooses which alignment engine(s) run for a song.

    FAST      mms_ctc only
    BALANCED  singing styles: sofa -> hubertfa -> mms_ctc (first that is
              installed, handles the language and succeeds); other styles: mms_ctc
    MAXIMUM   as BALANCED, extreme vocals start with FireRed, and a SECOND engine
              runs too; per line the result with fewer audio-implausible words wins.

mms_ctc is always the last resort, and any engine that raises is skipped. After
selection the held-note correction (stretch.py) runs when the tier asks for it.
"""
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from ..lyrics.models import LyricsLine
from ..lyrics.timing import estimate_global_offset, line_activity_spans, shift_line
from ..lyrics.word_verify import audio_timing_score, consensus_merge, verify_provider_words
from ..search.canonical import VocalStyle
from .base import AlignerEngine, AlignmentContext
from .stretch import enforce_onset_support

logger = logging.getLogger(__name__)

SINGING_ENGINES = ("sofa", "hubertfa")


@dataclass
class RouteResult:
    lines: List[LyricsLine]
    engines_used: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    quality: Optional[float] = None       # 0..1 agreement of the final word timing with the vocal stem
    agreement: Optional[float] = None     # share of provider words confirmed by an independent alignment


def _already_word_synced(lines: Sequence[LyricsLine]) -> bool:
    timed = [l for l in lines if l.text.strip() or l.bg_words]
    return bool(timed) and sum(1 for l in timed if l.words or l.bg_words) >= 0.8 * len(timed)


def line_badness(line: LyricsLine, env) -> float:
    """Share of words the audio contradicts (start in silence, pile-ups ...);
    reuses the same checker as the repair stage."""
    if not line.words:
        return 1.0
    from ..lyrics.alignment_check import _flag_words
    flags = _flag_words(line.words, env, line.words[-1].end + 1.0)
    return sum(1 for f in flags if f) / len(flags)


class AlignmentRouter:
    def __init__(self, engines: Sequence[AlignerEngine], fallback: AlignerEngine):
        self.engines = list(engines)
        self.fallback = fallback

    # ---- planning ------------------------------------------------------------
    def plan(self, ctx: AlignmentContext) -> List[AlignerEngine]:
        cfg = ctx.config
        by_name = {e.name: e for e in self.engines}

        def usable(name: str) -> Optional[AlignerEngine]:
            e = by_name.get(name)
            return e if e is not None and e.is_available() and e.can_handle(ctx) else None

        order: List[AlignerEngine] = []
        if cfg.use_heavy_asr and ctx.style == VocalStyle.EXTREME:
            order.append(usable("firered"))
        if cfg.use_singing_engines and ctx.style != VocalStyle.RAP:
            order.extend(usable(n) for n in SINGING_ENGINES)
        plan = [e for e in order if e is not None]
        plan.append(self.fallback)
        seen, unique = set(), []
        for e in plan:
            if e.name not in seen:
                seen.add(e.name)
                unique.append(e)
        return unique

    # ---- execution -----------------------------------------------------------
    def align(self, lines: List[LyricsLine], ctx: AlignmentContext) -> RouteResult:
        result = RouteResult(lines=lines)
        if not lines:
            return result
        env = ctx.env
        has_audio = env is not None and getattr(env, "has_vocals", False)

        if _already_word_synced(lines):
            # The provider delivered word timing. MMS only checks for a whole-song offset ...
            result.lines = self.fallback.align(lines, ctx)
            result.engines_used.append(self.fallback.name + "(offset-check)")
            if has_audio:
                # ... and then the audio gets a say: per-line drift/repair, and (Maximum Accuracy)
                # an independent alignment of the same text that confirms or overrules single words.
                if ctx.config.verify_provider_words:
                    result.lines, vr = verify_provider_words(result.lines, env)
                    result.engines_used.append("audio-verify")
                    result.notes.append("provider word timing: " + vr.summary())
                    logger.info(f"[align] provider word timing: {vr.summary()}")
                if ctx.config.cross_check_words:
                    self._cross_check(result, ctx)
                result.quality = audio_timing_score(result.lines, env)
            return result

        runs = self._run_engines(self._correct_offset(lines, ctx), ctx, result)
        if not runs:
            result.notes.append("no engine produced word timing; line timing only")
            return result

        best = runs[0][1]
        if len(runs) > 1 and has_audio:
            best = self._merge_best(runs, env, result)
        result.engines_used = [n for n, _ in runs]

        if ctx.config.stretch_fix and env is not None:
            best, report = enforce_onset_support(best, env)
            result.notes.append(f"stretch: {report.summary()}")
            logger.info(f"[align] stretch fix: {report.summary()}")
        result.lines = best
        if has_audio:
            result.quality = audio_timing_score(best, env)
        return result

    def _run_engines(self, prepared: List[LyricsLine], ctx: AlignmentContext, result: RouteResult) -> List[tuple]:
        runs: List[tuple] = []                           # (engine name, lines)
        for engine in self.plan(ctx):
            try:
                out = engine.align(prepared, ctx)
            except Exception as exc:
                result.notes.append(f"{engine.name} failed: {exc!r}")
                logger.warning(f"[align] engine {engine.name} failed ({exc!r}); trying the next one")
                continue
            if not any(l.words for l in out):
                result.notes.append(f"{engine.name} returned no word timing")
                continue
            runs.append((engine.name, out))
            if len(runs) >= max(1, ctx.config.alignment_passes):
                break
        return runs

    def _cross_check(self, result: RouteResult, ctx: AlignmentContext) -> None:
        """Align the provider's TEXT from scratch (ignoring its word times) and compare."""
        env = ctx.env
        text_only = [LyricsLine(text=l.text, start=l.start, end=l.end, agent=l.agent) for l in result.lines]
        scratch = RouteResult(lines=text_only)
        runs = self._run_engines(text_only, ctx, scratch)
        result.notes.extend(f"cross-check: {n}" for n in scratch.notes)
        if not runs:
            result.notes.append("cross-check: no independent alignment available")
            return
        aligned = runs[0][1]
        if len(runs) > 1:
            aligned = self._merge_best(runs, env, scratch)
        merged, report = consensus_merge(result.lines, aligned, env)
        result.lines = merged
        result.agreement = report.agreement
        result.engines_used.append("cross-check:" + "+".join(n for n, _ in runs))
        result.notes.append("cross-check: " + report.summary())
        result.notes.extend(report.notes[:3])
        logger.info(f"[align] cross-check: {report.summary()}")

    @staticmethod
    def _correct_offset(lines, ctx):
        env = ctx.env
        if env is None or not getattr(env, "has_vocals", False):
            return lines
        est = estimate_global_offset(line_activity_spans(lines), env)
        if est.confident:
            logger.info(f"[align] provider timing {est.offset:+.2f}s off the vocal stem; correcting")
            return [shift_line(l, est.offset) for l in lines]
        return lines

    @staticmethod
    def _merge_best(runs, env, result: RouteResult) -> List[LyricsLine]:
        names = [n for n, _ in runs]
        merged, picks = [], {n: 0 for n in names}
        for i in range(len(runs[0][1])):
            candidates = [(line_badness(out[i], env), k, out[i]) for k, (_, out) in enumerate(runs)
                          if i < len(out)]
            _, k, line = min(candidates, key=lambda c: (c[0], c[1]))   # ties: earlier engine
            merged.append(line)
            picks[names[k]] += 1
        result.notes.append("per-line choice: " + ", ".join(f"{n}={c}" for n, c in picks.items()))
        logger.info(f"[align] multi-pass merge: {picks}")
        return merged
