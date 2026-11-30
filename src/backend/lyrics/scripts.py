# src/backend/lyrics/scripts.py
"""Script handling for the forced aligners.

The MMS aligner only knows the letters a-z and the apostrophe. Without help every Japanese,
Chinese, Korean, Russian, Arabic, Hindi ... word is simply *interpolated* between its
neighbours, i.e. the "word sync" of those songs is fake. Two things fix that:

  * `split_words`  - unspaced scripts (Han / kana) are tokenised one character at a time, which is
                     also how word-synced sources display them; everything else splits on spaces.
  * `romanize`     - turns a non-Latin word into the Latin letters the model was trained on
                     (this is exactly the preprocessing MMS-FA expects: `uroman`). Optional
                     libraries are tried best-first and missing ones are skipped silently:
                     pykakasi (Japanese readings, kanji included) -> uroman -> unidecode.
"""
import functools
import re
from typing import List, Optional

_HAN_KANA = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f]")
_KANA = re.compile(r"[\u3040-\u30ff\uff66-\uff9f]")


def needs_romanization(word: str) -> bool:
    """True when the word has letters outside Latin script (accented Latin is handled elsewhere)."""
    return any(ord(c) > 0x24F and c.isalpha() for c in word)


def split_words(text: str) -> List[str]:
    """Whitespace tokens, with Han/kana runs split into single characters. Punctuation
    between characters sticks to the character before it instead of becoming a word."""
    out: List[str] = []

    def flush(buf: str) -> None:
        if not buf:
            return
        if not any(c.isalnum() for c in buf) and out and _HAN_KANA.search(out[-1][-1:]):
            out[-1] += buf
        else:
            out.append(buf)

    for tok in (text or "").split():
        if not _HAN_KANA.search(tok):
            out.append(tok)
            continue
        buf = ""
        for ch in tok:
            if _HAN_KANA.match(ch):
                flush(buf)
                buf = ""
                out.append(ch)
            else:
                buf += ch
        flush(buf)
    return out


@functools.lru_cache(maxsize=1)
def _backends():
    kks = uro = unid = None
    try:
        import pykakasi
        kks = pykakasi.kakasi()
    except Exception:
        pass
    try:
        import uroman
        uro = uroman.Uroman()
    except Exception:
        pass
    try:
        import unidecode as _u
        unid = _u.unidecode
    except Exception:
        pass
    return kks, uro, unid


def available_backends() -> List[str]:
    kks, uro, unid = _backends()
    return [n for n, b in (("pykakasi", kks), ("uroman", uro), ("unidecode", unid)) if b is not None]


@functools.lru_cache(maxsize=8192)
def romanize(word: str) -> Optional[str]:
    """Latin approximation of `word`, or None when no backend can help."""
    kks, uro, unid = _backends()
    if kks is not None and _KANA.search(word) or (kks is not None and _HAN_KANA.search(word) and not uro):
        try:
            text = "".join(item.get("hepburn") or item.get("orig", "") for item in kks.convert(word))
            if text.strip():
                return text
        except Exception:
            pass
    if uro is not None:
        try:
            text = uro.romanize_string(word)
            if text and text.strip():
                return text
        except Exception:
            pass
    if unid is not None:
        try:
            text = unid(word)
            if text and text.strip():
                return text
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Display romanisation (shared with the aligner, so display and sync use the same text)
# ---------------------------------------------------------------------------
_SCRIPT_RANGES = (
    (0x0041, 0x024F, "Latin"), (0x1E00, 0x1EFF, "Latin"),
    (0x0370, 0x03FF, "Greek"), (0x0400, 0x052F, "Cyrillic"),
    (0x0590, 0x05FF, "Hebrew"), (0x0600, 0x06FF, "Arabic"), (0x0750, 0x077F, "Arabic"),
    (0x0900, 0x097F, "Devanagari"), (0x0E00, 0x0E7F, "Thai"),
    (0x1100, 0x11FF, "Korean"), (0x3130, 0x318F, "Korean"), (0xAC00, 0xD7AF, "Korean"),
    (0x3040, 0x30FF, "Kana"), (0xFF66, 0xFF9F, "Kana"),
    (0x3400, 0x4DBF, "Han"), (0x4E00, 0x9FFF, "Han"), (0xF900, 0xFAFF, "Han"),
)


def script_of(ch: str) -> Optional[str]:
    """Coarse script name of one letter, None for non-letters."""
    if not ch.isalpha():
        return None
    cp = ord(ch)
    for lo, hi, name in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    return "Other"


def detect_scripts(text: str) -> List[str]:
    """Scripts used in `text`, most frequent first. Kana + Han are reported as "Japanese" (kana
    never occurs in Chinese), Han alone as "Chinese"."""
    counts: dict = {}
    for ch in text or "":
        name = script_of(ch)
        if name:
            counts[name] = counts.get(name, 0) + 1
    if counts.get("Kana"):
        counts["Japanese"] = counts.pop("Kana") + counts.pop("Han", 0)
    elif counts.get("Han"):
        counts["Chinese"] = counts.pop("Han")
    return [name for name, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)]


def romanize_token(word: str) -> Optional[str]:
    """Latin reading of one lyric word for *display*, or None when the word is already Latin or
    no backend can romanise it. Same backends and cache as the aligner's `romanize`."""
    if not word or not needs_romanization(word):
        return None
    rom = romanize(word)
    rom = " ".join((rom or "").split())
    return rom or None


def romanization_status() -> dict:
    backends = available_backends()
    return {"available": bool(backends), "backends": backends,
            "japanese_readings": "pykakasi" in backends}


def romanize_words(words) -> dict:
    """{word: romanisation} for every distinct word that needs one and can get one."""
    out = {}
    for w in words:
        if w in out or not isinstance(w, str):
            continue
        rom = romanize_token(w)
        if rom:
            out[w] = rom
    return out


def attach_romanization(lyric_lines: list) -> dict:
    """Add a `rom` field to every non-Latin word of a lyrics payload (lines_to_payload shape),
    in place. The words and their start/end stay untouched, so a romanised word is always the
    same token with the same timing as its original. Returns counters for logging."""
    stats = {"words": 0, "romanized": 0, "missing": 0}

    def visit(words):
        for w in words or []:
            text = w.get("word") if isinstance(w, dict) else None
            if not text or not needs_romanization(text):
                continue
            stats["words"] += 1
            rom = romanize_token(text)
            if rom:
                w["rom"] = rom
                stats["romanized"] += 1
            else:
                stats["missing"] += 1

    for line in lyric_lines or []:
        if not isinstance(line, dict):
            continue
        visit(line.get("words"))
        bg = line.get("bg")
        if isinstance(bg, dict):
            visit(bg.get("words"))
    return stats
