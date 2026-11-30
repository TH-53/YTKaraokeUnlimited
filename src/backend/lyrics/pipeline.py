# src/backend/lyrics/pipeline.py
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set

from ..pipeline_config import PROVIDERS_FULL, ProcessingConfig
from .asr_verify import asr_factor, asr_overlap
from .matching import DEFAULT_MATCH_THRESHOLD, verify_match
from .models import LyricsResult
from .validation import score_candidate
from .providers.base import LyricsProvider, LyricsRequest
from .providers.betterlyric import BetterLyricProvider
from .providers.kugou import KuGouProvider
from .providers.lrclib import LRCLibProvider
from .providers.lyricsplus import LyricsPlusProvider
from .providers.musixmatch import MusixmatchProvider
from .providers.netease import NetEaseProvider
from .providers.simpmusic import SimpMusicProvider
from .providers.spotify import SpotifyProvider
from .providers.unison import UnisonProvider
from .providers.youtube_subtitles import YouTubeSubtitlesProvider
from .wordsync import strip_word_timing, timing_sanity

logger = logging.getLogger(__name__)

PROVIDER_LABELS: Dict[str, str] = {
    "spotify": "Spotify", "netease": "NetEase Cloud Music", "musixmatch": "Musixmatch",
    "betterlyric": "BetterLyrics", "lyricsplus": "LyricsPlus", "unison": "Unison (BetterLyrics community)",
    "kugou": "KuGou", "lrclib": "LRCLIB", "simpmusic": "SimpMusic",
    "youtube_subtitles": "YouTube subtitles",
}
# Never preferred over a dedicated lyrics source, whatever the user's order says:
# auto-captions are a last resort (or an explicit per-song choice).
FALLBACK_SOURCES = {"youtube_subtitles"}


@dataclass
class LyricsPrefs:
    """User-level lyrics settings (Settings dialog)."""
    order: Optional[List[str]] = None           # preferred provider order; unknown ids are ignored
    disabled: Set[str] = field(default_factory=set)
    prefer_word_synced: bool = True             # word-level timing outranks the order when True
    forced_provider: Optional[str] = None       # per-song manual choice: only this provider, lenient
    word_sync_grace: float = 4.0                # s: how long a quick line-synced hit waits for a word-synced upgrade
                                                #    (only in tiers with early_exit; other tiers wait for everyone)


@dataclass
class FetchReport:
    result: Optional[LyricsResult]
    attempts: List[dict] = field(default_factory=list)   # [{provider, status, detail, score, sync}]
    candidates: List[LyricsResult] = field(default_factory=list)   # every accepted result, best first

    @property
    def word_synced(self) -> bool:
        return bool(self.result and self.result.is_word_synced)


def effective_order(prefs: LyricsPrefs) -> List[str]:
    order = [n for n in (prefs.order or []) if n in PROVIDER_LABELS]
    order += [n for n in PROVIDERS_FULL if n not in order]
    return order


class LyricsPipeline:
    """Fan-out over lyrics providers (all queried at once; latency = slowest needed one).

    Behaviour mirrors Metrolist's "prefer word-by-word": providers are asked in parallel,
    a word-synced result always beats a line-synced one, and the query stops as soon as a
    word-synced result is in hand that no still-running (higher-priority) provider can
    outrank. When nobody has word timing the best line-synced result is returned and the
    local aligner (main._acquire_lyrics) produces the word timing from the audio.

    Selection: every provider that clears validation is a candidate. Ranking:
      1. dedicated sources before fallbacks (YouTube subtitles),
      2. real word-level timing before line timing before plain text
         (unless the user turned "prefer word-synced" off, then line/word are equal),
      3. the user's provider order.
    A per-song `forced_provider` bypasses all of that: only that provider is asked,
    its result is accepted if it has any text, and validation problems become warnings.
    """

    def __init__(self, spotify_enabled: bool = True, match_threshold: float = DEFAULT_MATCH_THRESHOLD):
        self.match_threshold = match_threshold
        self.providers: List[LyricsProvider] = [
            LRCLibProvider(),
            SimpMusicProvider(),
            BetterLyricProvider(),
            LyricsPlusProvider(),
            UnisonProvider(),
            KuGouProvider(),
            NetEaseProvider(),
            MusixmatchProvider(),
            YouTubeSubtitlesProvider(),
        ]
        if spotify_enabled:
            self.providers.append(SpotifyProvider())

    def _fetch_one(self, provider: LyricsProvider, request: LyricsRequest):
        try:
            return provider.name, provider.fetch(request), ""
        except Exception as e:
            logger.warning(f"[lyrics] {provider.name} raised {e!r}")
            return provider.name, None, f"error: {e}"

    # ------------------------------------------------------------------ #
    def fetch(self, *args, **kwargs) -> Optional[LyricsResult]:
        return self.fetch_report(*args, **kwargs).result

    def fetch_report(
        self,
        artist: str,
        title: str,
        duration: Optional[float] = None,
        video_id: Optional[str] = None,
        spotify_token: Optional[str] = None,
        album: Optional[str] = None,
        config: Optional[ProcessingConfig] = None,
        canonical=None,
        audio_language_probe: Optional[Callable[[], Optional[str]]] = None,
        prefs: Optional[LyricsPrefs] = None,
        asr_text: Optional[Callable[[], str]] = None,
    ) -> FetchReport:
        """`canonical` supplies the studio duration; `audio_language_probe` returns the
        sung language (used only on script conflicts); `asr_text` returns a Whisper
        transcript of the vocal stem (used only when the tier asks for ASR verification)."""
        config = config or ProcessingConfig.from_value(None)
        prefs = prefs or LyricsPrefs()
        forced = prefs.forced_provider
        ref_duration = (canonical.duration if canonical is not None and canonical.duration else duration)
        request = LyricsRequest(artist=artist, title=title, duration=ref_duration,
                                video_id=video_id, spotify_token=spotify_token, album=album)
        report = FetchReport(result=None)

        by_name = {p.name: p for p in self.providers}
        if forced:
            names = [forced] if forced in by_name else []
        else:
            allowed = set(config.providers) - set(prefs.disabled)
            names = [n for n in effective_order(prefs) if n in allowed and n in by_name]
        candidates = []
        for n in names:
            if by_name[n].is_available(request):
                candidates.append(by_name[n])
            else:
                reason = "Spotify is not connected (Settings -> Spotify)" if n == "spotify" else "not available for this song"
                report.attempts.append({"provider": n, "status": "unavailable", "detail": reason, "score": 0.0})
        if not candidates:
            return report

        priority_of = {p.name: i for i, p in enumerate(candidates)}
        accepted: List[tuple] = []
        weak: Set[str] = set()                    # candidates the audio check found suspicious
        audio_lang_cache: List[Optional[str]] = []
        transcript_cache: List[str] = []
        sync_level: Dict[str, str] = {}

        def audio_language() -> Optional[str]:
            if audio_language_probe is None or not config.audio_language_probe:
                return None
            if not audio_lang_cache:
                try:
                    audio_lang_cache.append(audio_language_probe())
                except Exception as exc:
                    logger.info(f"[lyrics] audio language probe failed: {exc!r}")
                    audio_lang_cache.append(None)
            return audio_lang_cache[0]

        def transcript() -> str:
            if not transcript_cache:
                try:
                    transcript_cache.append(asr_text() if asr_text else "")
                except Exception as exc:
                    logger.info(f"[lyrics] ASR check unavailable: {exc!r}")
                    transcript_cache.append("")
            return transcript_cache[0]

        def note(name, status, detail="", score=0.0):
            report.attempts.append({"provider": name, "status": status, "detail": detail, "score": round(score, 2)})

        def evaluate(name: str, result: Optional[LyricsResult], error: str) -> None:
            if result is None:
                logger.info(f"[lyrics] {name}: no result")
                note(name, "error" if error else "no_result", error)
                return
            if not result.all_text().strip():
                note(name, "no_result", "empty lyrics")
                return
            legacy = verify_match(
                requested_artist=artist, requested_title=title,
                provider_artist=result.artist, provider_title=result.title,
                lyrics_text=result.all_text(), duration_hint=None, actual_duration=None,
            )

            def rescore(audio_lang=None):
                return score_candidate(
                    result, artist, title, ref_duration,
                    canonical_artist=getattr(canonical, "artist", None),
                    canonical_title=getattr(canonical, "title", None),
                    hard_tolerance=config.duration_tolerance, soft_tolerance=config.duration_soft_tolerance,
                    audio_language=audio_lang,
                )

            card = rescore()
            if card.reject_reason and "-script" in card.reject_reason:
                lang = audio_language()
                if lang:
                    card = rescore(lang)
            score = 0.0 if card.rejected else min(legacy, card.total) if legacy >= 0 else card.total

            detail = "; ".join(filter(None, [card.reject_reason or "", *card.notes]))
            if not forced and not card.rejected and config.verify_lyrics_with_asr and asr_text is not None:
                overlap = asr_overlap(transcript(), result.all_text())
                if overlap is not None:
                    factor = asr_factor(overlap)
                    score *= factor
                    if factor < 1.0:
                        weak.add(name)
                    detail = "; ".join(filter(None, [detail, f"audio check: {overlap:.0%} of sung words found"]))
            result.match_score = score

            if result.is_word_synced:
                sanity = timing_sanity(result.lines, ref_duration)
                if sanity < 0.8:
                    logger.info(f"[lyrics] {name}: word timing failed sanity ({sanity:.2f}); line-synced only")
                    strip_word_timing(result)

            sync_level[name] = "word" if result.is_word_synced else ("line" if result.is_line_synced else "plain")

            if forced:                                   # the user asked for exactly this source
                note(name, "accepted", ("warning: " + detail) if detail else "chosen manually", score)
                accepted.append((0, result))
                return
            if card.rejected:
                logger.info(f"[lyrics] {name}: REJECTED - {card.reject_reason}")
                note(name, "rejected", card.reject_reason, 0.0)
                return
            if score >= self.match_threshold:
                note(name, "accepted", detail, score)
                accepted.append((priority_of[name], result))
            else:
                logger.info(f"[lyrics] {name}: match score {score:.2f} < {self.match_threshold}; ignoring")
                note(name, "low_score", detail or f"match {score:.2f} below threshold", score)

        def final_word_sync(res: LyricsResult) -> bool:
            return res.is_word_synced and res.source not in FALLBACK_SOURCES and res.source not in weak

        pool = ThreadPoolExecutor(max_workers=len(candidates), thread_name_prefix="lyrics")
        stopped_early = False
        try:
            pending = {pool.submit(self._fetch_one, p, request) for p in candidates}
            finished: Set[str] = set()
            deadline: Optional[float] = None
            while pending:
                timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
                done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                if not done:                                    # grace for a word-synced upgrade ran out
                    stopped_early = True
                    break
                for future in done:
                    name, result, error = future.result()
                    finished.add(name)
                    evaluate(name, result, error)
                if forced:
                    continue
                if prefs.prefer_word_synced:
                    words = [prio for prio, r in accepted if final_word_sync(r)]
                    # A word-synced hit is final once no still-running provider could outrank it.
                    if words and all(priority_of[n] > min(words) for n in priority_of if n not in finished):
                        stopped_early = bool(pending)
                        break
                has_line = any(r.is_line_synced and r.source not in FALLBACK_SOURCES for _, r in accepted)
                if config.early_exit and has_line:
                    if not prefs.prefer_word_synced:
                        stopped_early = bool(pending)
                        break
                    if deadline is None:
                        deadline = time.monotonic() + prefs.word_sync_grace
        finally:
            pool.shutdown(wait=not stopped_early, cancel_futures=True)
        for a in report.attempts:
            if a["provider"] in sync_level:
                a["sync"] = sync_level[a["provider"]]

        if not accepted:
            logger.warning(f"[lyrics] nothing accepted for '{artist} - {title}': "
                           f"{[(a['provider'], a['status']) for a in report.attempts]}")
            return report

        def rank(entry):
            priority, res = entry
            fallback = 1 if (res.source in FALLBACK_SOURCES or res.source in weak) else 0
            if prefs.prefer_word_synced:
                sync = (0 if res.is_word_synced else 1, 0 if res.is_line_synced else 1)
            else:
                sync = (0 if (res.is_word_synced or res.is_line_synced) else 1, 0)
            return (fallback, *sync, priority)

        accepted.sort(key=rank)
        best = accepted[0][1]
        logger.info(f"[lyrics] accepted from {best.source} (match={best.match_score:.2f}, "
                    f"word_synced={best.is_word_synced})")
        report.result = best
        report.candidates = [r for _, r in accepted]
        return report
