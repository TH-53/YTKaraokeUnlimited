# src/backend/pipeline_config.py
"""Speed / accuracy tiers and the per-job configuration derived from them.

The UI slider sends an integer (0..2) or a name; `ProcessingConfig.from_value`
turns that into one frozen object that every pipeline stage reads, so no stage
has to know about "tiers" itself.
"""
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Tuple, Union


class AccuracyTier(IntEnum):
    FAST = 0
    BALANCED = 1
    MAXIMUM = 2

    @property
    def label(self) -> str:
        return {0: "Fast", 1: "Balanced", 2: "Maximum Accuracy"}[int(self)]


_ALIASES = {
    "fast": AccuracyTier.FAST, "speed": AccuracyTier.FAST,
    "balanced": AccuracyTier.BALANCED, "standard": AccuracyTier.BALANCED,
    "max": AccuracyTier.MAXIMUM, "maximum": AccuracyTier.MAXIMUM,
    "accuracy": AccuracyTier.MAXIMUM, "maximum_accuracy": AccuracyTier.MAXIMUM,
}

# Lyrics providers per tier. Order = tie-break priority (word-synced results
# still outrank line-synced ones, see LyricsPipeline.fetch).
PROVIDERS_FAST: Tuple[str, ...] = ("lyricsplus", "unison", "lrclib", "simpmusic", "netease", "spotify")
PROVIDERS_FULL: Tuple[str, ...] = ("spotify", "netease", "musixmatch", "betterlyric", "lyricsplus", "unison",
                                   "kugou", "lrclib", "simpmusic", "youtube_subtitles")

# Sources that can deliver real word-level timing (the rest are line-level and get
# their words from the local aligner). Shown as a badge in Settings.
WORD_SYNC_SOURCES: Tuple[str, ...] = ("betterlyric", "lyricsplus", "unison", "netease", "musixmatch",
                                      "kugou", "lrclib", "spotify")

# "Recommended" order = best word timing first (Apple-Music-grade TTML, then NetEase/Musixmatch,
# KuGou last because its timings drift), line-only sources after that. Same ranking the
# Metrolist community converged on (Metrolist issue #3832). Used by "Reset to recommended".
RECOMMENDED_ORDER: Tuple[str, ...] = ("betterlyric", "lyricsplus", "unison", "netease", "musixmatch",
                                      "spotify", "kugou", "lrclib", "simpmusic", "youtube_subtitles")
# Bump when PROVIDERS_FULL gains sources, so stored user orders get them slotted in sensibly.
LYRICS_ORDER_VERSION = 2


@dataclass(frozen=True)
class ProcessingConfig:
    tier: AccuracyTier = AccuracyTier.BALANCED

    # --- lyrics ---
    providers: Tuple[str, ...] = PROVIDERS_FULL
    early_exit: bool = False                 # accept the first good line-synced hit
    duration_tolerance: float = 5.0          # s: lyrics vs canonical duration (hard reject above)
    duration_soft_tolerance: float = 3.0     # s: heavy penalty above
    audio_language_probe: bool = False       # ask a Whisper LID about the vocal stem on script ambiguity
    verify_lyrics_with_asr: bool = False     # compare candidates with a Whisper transcript of the vocal stem

    # --- karaoke / original verification ---
    karaoke_max_duration_delta: float = 6.0  # s: metadata gate for a pre-made karaoke track
    verify_against_original: bool = False    # download + separate the studio track, DTW-map
    # --- alignment ---
    alignment_passes: int = 1                # >1: run a second engine and keep the better lines
    use_singing_engines: bool = False        # SOFA / HubertFA when installed
    use_heavy_asr: bool = False              # FireRedASR for extreme vocals
    # Held-note "stretch fix" (alignment/stretch.py). OFF in every tier: measured against human
    # word timing it moved correct word starts 50-80 ms LATER on average and stretched the word
    # before them -- the "delayed words / too long stretches" bug. Kept switchable for experiments.
    stretch_fix: bool = False
    verify_provider_words: bool = False      # check provider word timing against the vocal stem, repair per line
    cross_check_words: bool = False          # also align the text independently and keep what the audio supports
    compare_candidates: int = 1              # >1: let the audio choose between this many word-synced sources

    @classmethod
    def for_tier(cls, tier: AccuracyTier) -> "ProcessingConfig":
        if tier == AccuracyTier.FAST:
            return cls(tier=tier, providers=PROVIDERS_FAST, early_exit=True,
                       duration_tolerance=8.0, duration_soft_tolerance=5.0,
                       karaoke_max_duration_delta=8.0)
        if tier == AccuracyTier.MAXIMUM:
            return cls(tier=tier, audio_language_probe=True, verify_lyrics_with_asr=True,
                       karaoke_max_duration_delta=45.0,
                       verify_against_original=True, alignment_passes=2,
                       use_singing_engines=True, use_heavy_asr=True,
                       verify_provider_words=True, cross_check_words=True, compare_candidates=4)
        return cls(tier=AccuracyTier.BALANCED, audio_language_probe=True,
                   use_singing_engines=True, verify_provider_words=True)

    @classmethod
    def from_value(cls, value: Union[None, int, str, "AccuracyTier"]) -> "ProcessingConfig":
        return cls.for_tier(parse_tier(value))


def parse_tier(value: Union[None, int, str, AccuracyTier]) -> AccuracyTier:
    if isinstance(value, AccuracyTier):
        return value
    if value is None or value == "":
        return AccuracyTier.BALANCED
    if isinstance(value, str):
        key = value.strip().lower().replace(" ", "_")
        if key in _ALIASES:
            return _ALIASES[key]
        try:
            value = int(key)
        except ValueError:
            return AccuracyTier.BALANCED
    try:
        return AccuracyTier(max(0, min(2, int(value))))
    except (TypeError, ValueError):
        return AccuracyTier.BALANCED
