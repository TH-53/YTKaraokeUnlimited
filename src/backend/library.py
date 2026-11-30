# src/backend/library.py
"""Locally generated songs (the "Library" tab).

A song folder lives at  <generated>/<Artist_-_Title>/  and holds the default stems
(vocal.wav, instrumental.wav, lyrics.lyricsfile.yaml). Alternative separations / the existing
karaoke upload live below  <song>/separations/<name>/  with the same three files. Each such
folder with both stems is one library entry; its id is its path relative to <generated>, in
POSIX form ("Queen_-_Bohemian_Rhapsody" or "Queen_-_.../separations/existing-karaoke").

Everything here is read-only except `delete_entry`, which only removes the entry's own files.
`_raw_temp` and the internal studio-"reference" stems are never listed.
"""
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Dict, List, Optional

from . import applog
from .lyrics.scripts import detect_scripts, needs_romanization

RAW_TEMP_NAME = "_raw_temp"
SEPARATIONS = "separations"
HIDDEN_VARIANTS = {"reference"}                 # studio stems used for verification, not a playable song
STEM_FILES = ("vocal.wav", "instrumental.wav")
LYRICS_FILE = "lyrics.lyricsfile.yaml"

_HEADER_RE = {
    "title": re.compile(r'^title:\s*"(.*)"\s*$', re.M),
    "artist": re.compile(r'^artist:\s*"(.*)"\s*$', re.M),
    "separator_selection": re.compile(r'^separator_selection:\s*"(.*)"\s*$', re.M),
    "separator_label": re.compile(r'^separator_label:\s*"(.*)"\s*$', re.M),
    "lyrics_source": re.compile(r'^lyrics_source:\s*"(.*)"\s*$', re.M),
    "source_url": re.compile(r'^source_url:\s*"(.*)"\s*$', re.M),
}
_TIER_RE = re.compile(r"^accuracy_tier:\s*(\d+)", re.M)

_meta_cache: Dict[str, tuple] = {}
_cache_lock = threading.Lock()


class LibraryError(Exception):
    """Bad id / missing entry / refused operation. `status` is the suggested HTTP status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------- paths
def _variant_dirs(song_dir: Path) -> List[Path]:
    dirs = [song_dir]
    sep = song_dir / SEPARATIONS
    try:
        if sep.is_dir() and not sep.is_symlink():
            dirs += sorted(d for d in sep.iterdir() if d.is_dir() and not d.is_symlink()
                           and d.name not in HIDDEN_VARIANTS)
    except OSError:
        pass
    return dirs


def _is_complete(directory: Path) -> bool:
    return all((directory / name).is_file() for name in STEM_FILES)


def resolve_entry_dir(generated_dir: Path, entry_id: str) -> Path:
    """Validated absolute artifact folder for `entry_id`, or LibraryError."""
    if not isinstance(entry_id, str) or not entry_id.strip() or "\x00" in entry_id:
        raise LibraryError("Missing song id")
    parts = [p for p in entry_id.replace("\\", "/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts) or parts[0].startswith("_"):
        raise LibraryError("Invalid song id")
    if len(parts) not in (1, 3) or (len(parts) == 3 and parts[1] != SEPARATIONS) or \
            (len(parts) == 3 and parts[2] in HIDDEN_VARIANTS):
        raise LibraryError("Invalid song id")
    base = Path(generated_dir).resolve()
    target = base.joinpath(*parts)
    if target.is_symlink() or not target.is_dir():
        raise LibraryError("Song not found", 404)
    try:
        resolved = target.resolve()
        resolved.relative_to(base)
    except (OSError, ValueError):
        raise LibraryError("Invalid song id")
    if not _is_complete(resolved):
        raise LibraryError("Song files are missing (vocal/instrumental)", 404)
    return resolved


def _entry_id(generated_dir: Path, directory: Path) -> str:
    return directory.resolve().relative_to(Path(generated_dir).resolve()).as_posix()


# --------------------------------------------------------------------------- metadata
def _parse_lyrics_file(path: Path) -> Dict:
    """Header fields + lyric statistics of one lyricsfile; cached per (path, mtime, size)."""
    try:
        st = path.stat()
    except OSError:
        return {}
    key = str(path)
    with _cache_lock:
        hit = _meta_cache.get(key)
        if hit and hit[0] == (st.st_mtime_ns, st.st_size):
            return hit[1]
    meta: Dict = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        head, sep, tail = text.partition("\nlyrics:\n")
        for name, rx in _HEADER_RE.items():
            m = rx.search(head)
            if m:
                meta[name] = m.group(1)
        m = _TIER_RE.search(head)
        if m:
            meta["accuracy_tier"] = int(m.group(1))
        lines: list = []
        if sep:
            lyrics_part = tail.split("\nalignments:\n", 1)[0]
            try:
                parsed = json.loads(lyrics_part.strip() or "[]")
                lines = parsed if isinstance(parsed, list) else []
            except ValueError:
                lines = []
        content = " ".join(l.get("text", "") for l in lines if isinstance(l, dict))
        meta["line_count"] = sum(1 for l in lines if isinstance(l, dict) and (l.get("text") or "").strip())
        meta["word_synced"] = any(isinstance(l, dict) and l.get("words") for l in lines)
        scripts = detect_scripts(content)
        meta["scripts"] = scripts
        meta["needs_romanization"] = any(needs_romanization(w) for w in content.split())
    except OSError as exc:
        meta["read_error"] = str(exc)
    with _cache_lock:
        _meta_cache[key] = ((st.st_mtime_ns, st.st_size), meta)
    return meta


def _created_at(directory: Path) -> float:
    vocal = directory / "vocal.wav"
    try:
        st = vocal.stat()
        return getattr(st, "st_birthtime", None) or st.st_mtime
    except OSError:
        return 0.0


def _entry(generated_dir: Path, directory: Path) -> Dict:
    lyrics_path = directory / LYRICS_FILE
    meta = _parse_lyrics_file(lyrics_path) if lyrics_path.is_file() else {}
    rel = _entry_id(generated_dir, directory)
    is_variant = "/" in rel
    folder = rel.split("/")[0]
    mtimes = [p.stat().st_mtime for p in (directory / n for n in (*STEM_FILES, LYRICS_FILE)) if p.exists()]
    size = sum(p.stat().st_size for p in (directory / n for n in (*STEM_FILES, LYRICS_FILE)) if p.exists())
    variant_name = directory.name if is_variant else None
    existing_karaoke = variant_name == "existing-karaoke" or meta.get("separator_selection") == "existing-karaoke"
    fallback_title = folder.split("_-_", 1)[-1].replace("_", " ")
    fallback_artist = folder.split("_-_", 1)[0].replace("_", " ") if "_-_" in folder else ""
    scripts = meta.get("scripts") or []
    non_latin = [s for s in scripts if s != "Latin"]
    return {
        "id": rel,
        "title": meta.get("title") or fallback_title,
        "artist": meta.get("artist") or fallback_artist,
        "variant": variant_name,
        "separator_selection": meta.get("separator_selection") or ("existing-karaoke" if existing_karaoke else "local:primary"),
        "separator_label": meta.get("separator_label") or (variant_name or "Primary"),
        "is_existing_karaoke": existing_karaoke,
        "has_lyrics": lyrics_path.is_file() and bool(meta.get("line_count")),
        "lyrics_source": None if meta.get("lyrics_source") in (None, "none") else meta.get("lyrics_source"),
        "word_synced": bool(meta.get("word_synced")),
        "line_count": meta.get("line_count", 0),
        "accuracy_tier": meta.get("accuracy_tier"),
        "scripts": scripts,
        "language": ", ".join(scripts[:2]) if scripts else None,
        "needs_romanization": bool(meta.get("needs_romanization")),
        "romanization": "needed" if non_latin and meta.get("needs_romanization") else ("none" if scripts else "unknown"),
        "source_url": meta.get("source_url") or "",
        "created": _created_at(directory),
        "modified": max(mtimes) if mtimes else 0.0,
        "size_bytes": size,
    }


def get_entry(generated_dir: Path, entry_id: str) -> Dict:
    """Metadata of one entry (validated id)."""
    return _entry(generated_dir, resolve_entry_dir(generated_dir, entry_id))


def scan(generated_dir: Path) -> List[Dict]:
    """All complete local songs, newest first. Unreadable folders are skipped, never fatal."""
    generated_dir = Path(generated_dir)
    entries: List[Dict] = []
    try:
        song_dirs = [d for d in generated_dir.iterdir()
                     if d.is_dir() and not d.is_symlink() and not d.name.startswith("_") and d.name != RAW_TEMP_NAME]
    except OSError as exc:
        applog.warn("library", "Could not read %s: %s", generated_dir, exc)
        return []
    for song_dir in song_dirs:
        for directory in _variant_dirs(song_dir):
            if not _is_complete(directory):
                continue
            try:
                entries.append(_entry(generated_dir, directory))
            except Exception as exc:                          # one broken folder must not hide the rest
                applog.warn("library", "Skipping %s: %s", directory.name, exc)
    entries.sort(key=lambda e: e["modified"], reverse=True)
    applog.debug("library", "Library scan: %d song(s) in %s", len(entries), generated_dir)
    return entries


def load_entry(generated_dir: Path, entry_id: str) -> Dict:
    """Same payload shape as /api/process returns for a cache hit."""
    directory = resolve_entry_dir(generated_dir, entry_id)
    entry = _entry(generated_dir, directory)
    lyrics_path = directory / LYRICS_FILE
    lyrics, alignments, source = [], [], None
    warning = None
    if lyrics_path.is_file():
        try:
            text = lyrics_path.read_text(encoding="utf-8")
            m = re.search(r'^lyrics_source:\s*"([^"]*)"', text, re.M)
            if m and m.group(1) != "none":
                source = m.group(1)
            head, sep, tail = text.partition("\nlyrics:\n")
            if sep:
                if "\nalignments:\n" in tail:
                    lyr, ali = tail.split("\nalignments:\n", 1)
                    lyrics = json.loads(lyr.strip() or "[]")
                    alignments = json.loads(ali.strip() or "[]")
                else:
                    lyrics = json.loads(tail.strip() or "[]")
        except (OSError, ValueError) as exc:
            lyrics, alignments = [], []
            warning = f"Lyrics file is unreadable ({exc}); playing without lyrics."
            applog.warn("library", "%s: %s", entry["id"], warning)
    else:
        warning = "This song has no lyrics file yet; use Refetch to search lyrics."
    return {
        "title": entry["title"], "artist": entry["artist"],
        "separator_selection": entry["separator_selection"], "separator_label": entry["separator_label"],
        "is_existing_karaoke": entry["is_existing_karaoke"],
        "tracks": {"vocal": str(directory / "vocal.wav"), "instrumental": str(directory / "instrumental.wav")},
        "lyrics": {"lyrics": lyrics, "alignments": alignments, "source": source},
        "lyrics_file": str(lyrics_path),
        "source_url": entry["source_url"],
        "processing": {"accuracy_tier": entry["accuracy_tier"] if entry["accuracy_tier"] is not None else 1,
                       "cached": True, "from_library": True},
        "warning": warning,
        "entry": entry,
    }


def delete_entry(generated_dir: Path, entry_id: str) -> Dict:
    """Remove one library entry. Deletes only that entry's own files (a variant folder is removed
    as a whole); the song folder goes too once no playable variant is left in it."""
    directory = resolve_entry_dir(generated_dir, entry_id)
    base = Path(generated_dir).resolve()
    rel = directory.relative_to(base)
    song_dir = base / rel.parts[0]
    removed = 0
    if len(rel.parts) == 3:
        shutil.rmtree(directory)
        removed = 1
    else:
        for child in directory.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()
                removed += 1
    with _cache_lock:
        _meta_cache.pop(str(directory / LYRICS_FILE), None)
    # tidy up: drop the song folder (incl. internal reference stems) when nothing playable remains
    try:
        if not any(_is_complete(d) for d in _variant_dirs(song_dir)):
            shutil.rmtree(song_dir)
    except OSError as exc:
        applog.warn("library", "Deleted %s but could not tidy up its folder: %s", entry_id, exc)
    applog.info("library", "Deleted local song '%s' (%d file(s))", entry_id, removed)
    return {"id": entry_id, "removed": removed}
