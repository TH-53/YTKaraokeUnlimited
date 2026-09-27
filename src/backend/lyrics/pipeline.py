# src/backend/lyrics/pipeline.py
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

from .matching import DEFAULT_MATCH_THRESHOLD, verify_match
from .models import LyricsResult
from .providers.base import LyricsProvider, LyricsRequest
from .providers.betterlyric import BetterLyricProvider
from .providers.kugou import KuGouProvider
from .providers.lrclib import LRCLibProvider
from .providers.simpmusic import SimpMusicProvider
from .providers.spotify import SpotifyProvider
from .providers.ytmusic_transcript import YTMusicTranscriptProvider

logger = logging.getLogger(__name__)


class LyricsPipeline:
    """Fan-out over lyrics providers instead of a strict sequential chain.

    The previous version tried LRCLIB, then SimpMusic, then BetterLyric,
    then KuGou, then Spotify -- one after another. Each is an independent
    network call, so total latency was the SUM of every provider's response
    time (often several seconds). Since none of the providers depend on each
    other's results, we now fire all of them at once and only wait as long
    as the slowest one we actually needed.

    Preference order is unchanged (LRCLIB > SimpMusic > BetterLyric > KuGou
    > Spotify > YT transcript): once every provider has answered, we walk
    the results in that fixed order and accept the first one whose match
    score clears the threshold -- the same decision the sequential version
    made, computed concurrently instead of one-at-a-time.

    Note: this assumes each provider's own HTTP calls carry a sane request
    timeout (most `requests.get(...)` calls should already pass one) so a
    single unreachable provider can't hang the whole fetch indefinitely.
    """

    def __init__(self, spotify_enabled: bool = True, match_threshold: float = DEFAULT_MATCH_THRESHOLD):
        self.match_threshold = match_threshold
        self.providers: List[LyricsProvider] = [
            LRCLibProvider(),
            SimpMusicProvider(),
            BetterLyricProvider(),
            KuGouProvider(),
        ]
        if spotify_enabled:
            self.providers.append(SpotifyProvider())
        #self.providers.append(YTMusicTranscriptProvider())

    def _fetch_one(self, provider: LyricsProvider, request: LyricsRequest):
        try:
            return provider.name, provider.fetch(request)
        except Exception as e:
            logger.warning(f"[lyrics] {provider.name} raised {e!r}")
            return provider.name, None

    def fetch(
        self,
        artist: str,
        title: str,
        duration: Optional[float] = None,
        video_id: Optional[str] = None,
        spotify_token: Optional[str] = None,
    ) -> Optional[LyricsResult]:
        request = LyricsRequest(
            artist=artist, title=title, duration=duration,
            video_id=video_id, spotify_token=spotify_token,
        )

        candidates = [p for p in self.providers if p.is_available(request)]
        if not candidates:
            logger.warning(f"[lyrics] no providers available for '{artist} - {title}'.")
            return None

        results: Dict[str, Optional[LyricsResult]] = {}
        with ThreadPoolExecutor(max_workers=len(candidates), thread_name_prefix="lyrics") as pool:
            futures = {pool.submit(self._fetch_one, p, request): p for p in candidates}
            for future in as_completed(futures):
                name, result = future.result()
                results[name] = result

        attempted = []
        for provider in candidates:
            result = results.get(provider.name)
            if result is None:
                logger.info(f"[lyrics] {provider.name}: no result")
                continue

            score = verify_match(
                requested_artist=artist,
                requested_title=title,
                provider_artist=result.artist,
                provider_title=result.title,
                lyrics_text=result.all_text(),
                duration_hint=result.duration_hint,
                actual_duration=duration,
            )
            result.match_score = score
            attempted.append((provider.name, score))

            if score >= self.match_threshold:
                logger.info(f"[lyrics] accepted from {provider.name} (match={score:.2f})")
                return result

            logger.info(f"[lyrics] {provider.name} returned a result but match "
                        f"score {score:.2f} < {self.match_threshold}; trying next provider")

        logger.warning(f"[lyrics] all providers exhausted for '{artist} - {title}'. "
                        f"Attempts: {attempted}. Falling back to full Whisper generation.")
        return None
