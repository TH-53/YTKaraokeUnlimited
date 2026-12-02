"""Chooses which alignment engine(s) run for a song.

    FAST      mms_ctc only
    BALANCED  mms_ctc first; lines it cannot place (degenerate result) are filled by the
              installed singing aligners (sofa, then hubertfa). The user can make a singing
              aligner the primary engine instead (Settings -> "Word alignment").
    MAXIMUM   as BALANCED; extreme vocals start with FireRed.

Why MMS first: measured against human-timed (Apple-Music TTML) word timing, the global MMS
alignment + repair landed word starts with a ~50 ms median error and no bias, SOFA (after its
fixes) with ~80 ms and a heavier tail, and per-line mixing of the two was worse than MMS alone.
SOFA is still the better tool for the lines MMS gives up on.

mms_ctc is always available, and any engine that raises is skipped. The held-note
"stretch fix" (stretch.py) only runs when the config asks for it (no tier does by default).
"""
import logging
from dataclasses import dataclass, field, replace
from typing import List, Optional, Sequence, Tuple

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


class AlignmentRouter:
    def __init__(self, engines: Sequence[AlignerEngine], fallback: AlignerEngine):
        self.engines = list(engines)
        self.fallback = fallback

    # ---- planning ------------------------------------------------------------
    def plan(self, ctx: AlignmentContext) -> List[AlignerEngine]:
        """Engines in the order they are tried: the first that succeeds is the primary, every
        later one only fills lines that are still without word timing."""
        cfg = ctx.config
        by_name = {e.name: e for e in self.engines}

        def usable(name: str) -> Optional[AlignerEngine]:
            e = by_name.get(name)
            return e if e is not None and e.is_available() and e.can_handle(ctx) else None

        singing_ok = cfg.use_singing_engines and ctx.style != VocalStyle.RAP
        preferred = getattr(ctx, "preferred_engine", "auto") or "auto"
        order: List[Optional[AlignerEngine]] = []
        if cfg.use_heavy_asr and ctx.style == VocalStyle.EXTREME:
            order.append(usable("firered"))
        if singing_ok and preferred in SINGING_ENGINES:
            order.append(usable(preferred))
        order.append(self.fallback)
        if singing_ok:
            order.extend(usable(n) for n in SINGING_ENGINES)          # gap fillers
        seen, unique = set(), []
        for e in order:
            if e is not None and e.name not in seen:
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

        used, best = self._run_engines(self._correct_offset(lines, ctx), ctx, result)
        if best is None:
            result.notes.append("no engine produced word timing; line timing only")
            return result
        result.engines_used = used

        if ctx.config.stretch_fix and env is not None:
            best, report = enforce_onset_support(best, env)
            result.notes.append(f"stretch: {report.summary()}")
            logger.info(f"[align] stretch fix: {report.summary()}")
        result.lines = best
        if has_audio:
            result.quality = audio_timing_score(best, env)
        return result

    @staticmethod
    def _missing(lines: Sequence[LyricsLine]) -> frozenset:
        return frozenset(i for i, l in enumerate(lines) if l.text.strip() and not l.words)

    def _run_engines(self, prepared: List[LyricsLine], ctx: AlignmentContext,
                     result: RouteResult) -> Tuple[List[str], Optional[List[LyricsLine]]]:
        """Primary engine = the first in the plan that succeeds; the following ones only align
        the lines that are still without word timing. Returns (engine labels, lines or None)."""
        out_lines: Optional[List[LyricsLine]] = None
        used: List[str] = []
        for engine in self.plan(ctx):
            missing = None
            if out_lines is not None:
                missing = self._missing(out_lines)
                if not missing:
                    break
            try:
                out = engine.align(prepared, ctx if missing is None else replace(ctx, focus_lines=missing))
            except Exception as exc:
                result.notes.append(f"{engine.name} failed: {exc!r}")
                logger.warning(f"[align] engine {engine.name} failed ({exc!r}); trying the next one")
                continue
            if not any(l.words for l in out):
                result.notes.append(f"{engine.name} returned no word timing")
                continue
            if out_lines is None:
                out_lines = list(out)
                used.append(engine.name)
                continue
            filled = [i for i in sorted(missing) if i < len(out) and out[i].words]
            for i in filled:
                out_lines[i] = out[i]
            if filled:
                used.append(f"{engine.name}(filled {len(filled)})")
                result.notes.append(f"{engine.name} filled {len(filled)} line(s) the primary engine could not place")
                logger.info(f"[align] {engine.name} filled {len(filled)}/{len(missing)} line(s)")
        return used, out_lines

    def _cross_check(self, result: RouteResult, ctx: AlignmentContext) -> None:
        """Align the provider's TEXT from scratch (ignoring its word times) and compare."""
        env = ctx.env
        text_only = [LyricsLine(text=l.text, start=l.start, end=l.end, agent=l.agent) for l in result.lines]
        scratch = RouteResult(lines=text_only)
        used, aligned = self._run_engines(text_only, ctx, scratch)
        result.notes.extend(f"cross-check: {n}" for n in scratch.notes)
        if aligned is None:
            result.notes.append("cross-check: no independent alignment available")
            return
        merged, report = consensus_merge(result.lines, aligned, env)
        result.lines = merged
        result.agreement = report.agreement
        result.engines_used.append("cross-check:" + "+".join(used))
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
