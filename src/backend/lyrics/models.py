# src/backend/lyrics/models.py
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class LyricsWord:
    """A single word with word-level timing (when a source actually provides it)."""
    text: str
    start: float
    end: float
    confidence: float = 1.0
    # False when the next word follows WITHOUT a space (Chinese/Japanese characters, the
    # syllables of one Korean word). Display-only: timing never looks at it.
    space: bool = True


def join_words(words) -> str:
    """Line text from words, honouring `space` (no gap between Han/kana characters)."""
    out = []
    for i, w in enumerate(words):
        out.append(w.text)
        if i + 1 < len(words) and getattr(w, "space", True):
            out.append(" ")
    return "".join(out)


@dataclass
class LyricsLine:
    """A single lyric line. `words` is populated only if the source is word-synced
    (e.g. BetterLyric TTML, Musixmatch rich-sync) or after forced alignment has run."""
    text: str
    start: float
    end: Optional[float] = None
    words: List[LyricsWord] = field(default_factory=list)
    # Backing / background vocals sung on top of (or between) the lead line.
    # Filled by word-synced sources (TTML x-bg spans) or by postprocess.py,
    # which splits "(ooh, yeah)" style segments out of the lead line.
    bg_words: List[LyricsWord] = field(default_factory=list)
    # Singer tag from duet-aware sources (e.g. "v1", "v2", "v1000" = group).
    agent: Optional[str] = None


@dataclass
class LyricsResult:
    """Normalized output shape every providers converts its raw response into,
    so the pipeline and the aligner never need to know which providers a result
    came from."""
    source: str                      # e.g. "lrclib", "simpmusic", "betterlyric", ...
    artist: str                      # artist/title as reported BY THE PROVIDER,
    title: str                       # used for match verification against the request
    lines: List[LyricsLine] = field(default_factory=list)
    plain_text: str = ""             # fallback plain lyrics, no timing at all
    is_word_synced: bool = False     # True if `lines[*].words` is already populated
    is_line_synced: bool = False     # True if lines have real timestamps
    duration_hint: Optional[float] = None
    match_score: float = 0.0         # filled in by the pipeline after verification

    @property
    def has_timing(self) -> bool:
        return self.is_line_synced or self.is_word_synced

    def all_text(self) -> str:
        if self.lines:
            return "\n".join(l.text for l in self.lines if l.text.strip())
        return self.plain_text
