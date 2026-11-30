# src/backend/lyrics/validation.py
"""Candidate validation + scoring for lyrics results (Bug D).

A provider can answer HTTP 200 with confidently wrong data: another song, a
translation, or the right song in the wrong script (Arabic text for
"Bohemian Rhapsody"). `score_candidate` combines

  * artist / title fuzzy match        (matching.metadata_match_score)
  * duration delta vs. the canonical YT Music duration
  * the last timestamp of the lyrics vs. that duration
  * script / language consistency

into one number plus a hard-reject reason. Pure python, no network.
"""
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

from ..search.normalizer import normalized_similarity
from .matching import content_sanity_score, metadata_match_score
from .models import LyricsResult

# (first, last) code point ranges -> script name. Latin is the fallback for
# alphabetic characters that fit nowhere else.
_RANGES = (
    (0x0600, 0x06FF, "arabic"), (0x0750, 0x077F, "arabic"), (0xFB50, 0xFDFF, "arabic"),
    (0xFE70, 0xFEFF, "arabic"), (0x0400, 0x052F, "cyrillic"), (0x0370, 0x03FF, "greek"),
    (0x0590, 0x05FF, "hebrew"), (0x0900, 0x097F, "devanagari"), (0x0E00, 0x0E7F, "thai"),
    (0x3040, 0x30FF, "japanese"), (0x31F0, 0x31FF, "japanese"), (0xAC00, 0xD7AF, "korean"),
    (0x1100, 0x11FF, "korean"), (0x3130, 0x318F, "korean"), (0x4E00, 0x9FFF, "han"),
    (0x3400, 0x4DBF, "han"),
)


def _script_of(ch: str) -> Optional[str]:
    if not ch.isalpha():
        return None
    cp = ord(ch)
    for lo, hi, name in _RANGES:
        if lo <= cp <= hi:
            return name
    return "latin"


def script_histogram(text: str) -> Dict[str, float]:
    counts: Dict[str, int] = {}
    for ch in text or "":
        s = _script_of(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


def dominant_script(text: str) -> Optional[str]:
    hist = script_histogram(text)
    return max(hist, key=hist.get) if hist else None


def _family(script: str) -> str:
    """Japanese lyrics routinely mix kana and kanji; treat CJK as one family."""
    return "cjk" if script in ("japanese", "han") else script


def scripts_of(text: str, min_share: float = 0.2) -> Set[str]:
    return {_family(s) for s, share in script_histogram(text).items() if share >= min_share}


# --- tiny stop-word language guesser (only used when a language is known) ---
_STOP = {
    "en": "the and you i to me my it in of is that for on with was this are be all your".split(),
    "es": "el la los las de que y en un una por con para es no te lo me mi tu se".split(),
    "de": "der die das und ich nicht du ist ein eine zu den mit sie wir es auf mir dir".split(),
    "fr": "le la les de des et un une je tu il elle nous vous est pas que dans pour sur".split(),
    "pt": "o a os as de que e um uma para com não eu você se em do da no na".split(),
    "it": "il lo la gli le di che e un una per con non io tu è mi ti si come".split(),
    "nl": "de het een en ik je jij niet dat is van op te met voor maar als ook".split(),
}


def guess_language(text: str) -> Optional[str]:
    """Latin-script language guess from stop words; None when unsure."""
    words = re.findall(r"[^\W\d_]+", (text or "").casefold())
    if len(words) < 12:
        return None
    scores = {}
    for lang, stops in _STOP.items():
        sset = set(stops)
        scores[lang] = sum(1 for w in words if w in sset) / len(words)
    best = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if best[0][1] < 0.10 or best[0][1] < 1.5 * max(best[1][1], 1e-6):
        return None
    return best[0][0]


@dataclass
class CandidateScore:
    total: float = 0.0
    metadata: float = 0.0
    duration_factor: float = 1.0
    language_factor: float = 1.0
    reject_reason: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def rejected(self) -> bool:
        return self.reject_reason is not None


def expected_scripts(artist: str, title: str, extra: Iterable[str] = ()) -> Set[str]:
    """Scripts the lyrics may plausibly be written in, from metadata text."""
    found = scripts_of(f"{artist} {title}", min_share=0.15)
    for e in extra:
        found |= scripts_of(e, min_share=0.15)
    return found or {"latin"}


def language_factor(result_text: str, expected: Set[str], expected_language: Optional[str] = None,
                    audio_language: Optional[str] = None):
    """Returns (factor, reject_reason|None, note)."""
    hist = {_family(s): 0.0 for s in script_histogram(result_text)}
    for s, share in script_histogram(result_text).items():
        hist[_family(s)] = hist.get(_family(s), 0.0) + share
    if not hist:
        return 1.0, None, ""
    main = max(hist, key=hist.get)
    alien = sum(share for s, share in hist.items() if s not in expected)
    if main not in expected and alien >= 0.5:
        # Latin-titled track with non-Latin lyrics: only the vocal stem's own
        # language can vouch for it (Gangnam Style), otherwise it is a
        # wrong-language hit.
        if audio_language and _lang_script(audio_language) == main:
            return 1.0, None, f"script {main} confirmed by audio language {audio_language}"
        return 0.0, f"lyrics are {main}-script but the track looks {'/'.join(sorted(expected))}", ""
    if expected_language or audio_language:
        want = audio_language or expected_language
        got = guess_language(result_text)
        if got and want in _STOP and got != want:
            return 0.35, None, f"lyrics read as '{got}', expected '{want}'"
    return 1.0, None, ""


def _lang_script(lang: str) -> str:
    lang = (lang or "").lower()[:2]
    return {"ar": "arabic", "ru": "cyrillic", "uk": "cyrillic", "el": "greek", "he": "hebrew",
            "hi": "devanagari", "th": "thai", "ja": "cjk", "zh": "cjk", "ko": "korean"}.get(lang, "latin")


def duration_factor(delta: Optional[float], hard: float, soft: float):
    """Returns (factor, reject_reason|None)."""
    if delta is None:
        return 1.0, None
    if delta > hard:
        return 0.0, f"duration differs by {delta:.1f}s (> {hard:.0f}s)"
    if delta > soft:
        return 0.5, None
    if delta <= 1.5:
        return 1.08, None
    return 1.0, None


def score_candidate(
    result: LyricsResult,
    requested_artist: str,
    requested_title: str,
    canonical_duration: Optional[float],
    *,
    canonical_artist: Optional[str] = None,
    canonical_title: Optional[str] = None,
    hard_tolerance: float = 5.0,
    soft_tolerance: float = 3.0,
    expected_language: Optional[str] = None,
    audio_language: Optional[str] = None,
) -> CandidateScore:
    out = CandidateScore()
    text = result.all_text()
    if not text.strip():
        out.reject_reason = "empty lyrics"
        return out

    meta = metadata_match_score(requested_artist, requested_title, result.artist, result.title)
    if canonical_artist and canonical_title:
        meta = max(meta, metadata_match_score(canonical_artist, canonical_title, result.artist, result.title))
    out.metadata = meta if meta >= 0 else 0.75
    sanity = content_sanity_score(text, None, None)

    # --- duration: provider-reported and, failing that, the lyrics' own span
    deltas: List[float] = []
    if canonical_duration and result.duration_hint:
        deltas.append(abs(result.duration_hint - canonical_duration))
    if canonical_duration and result.lines and result.is_line_synced:
        last = max((l.start for l in result.lines), default=0.0)
        if last > canonical_duration + hard_tolerance:
            deltas.append(last - canonical_duration)
            out.notes.append(f"last lyric at {last:.0f}s but track is {canonical_duration:.0f}s")
    delta = max(deltas) if deltas else None
    out.duration_factor, why = duration_factor(delta, hard_tolerance, soft_tolerance)
    if why:
        out.reject_reason = why

    # --- language / script
    expected = expected_scripts(canonical_artist or requested_artist, canonical_title or requested_title,
                                [requested_artist, requested_title])
    out.language_factor, why, note = language_factor(text, expected, expected_language, audio_language)
    if note:
        out.notes.append(note)
    if why and not out.reject_reason:
        out.reject_reason = why

    out.total = 0.0 if out.rejected else min(1.0, out.metadata * sanity * out.duration_factor * out.language_factor)
    return out
