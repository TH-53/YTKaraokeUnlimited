import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from .models import ResolvedTrack, KaraokeCandidate
from .normalizer import dedup_key
from .scorer import classify_karaoke_candidate, score_karaoke_candidate


class KaraokeResolver:
    """Find an existing karaoke/instrumental version without downloading it.

    `/api/search` calls `resolve()` once per returned track on every
    keystroke-driven search, and each call used to always run 3 fresh
    `ytsearch6:` look-ups through yt-dlp -- i.e. up to 30 network round-trips
    for one search box query. Most of that is the same handful of songs
    being re-resolved over and over, so results are now cached by
    artist/title for `cache_ttl` seconds; karaoke availability for a given
    song essentially never changes minute to minute, so this is free
    accuracy-for-speed.
    """

    def __init__(self, tools_dir=None, max_workers: int = 4, cache_ttl: float = 6 * 3600,
                 max_cache_entries: int = 500):
        self.tools_dir = tools_dir
        self.max_workers = max_workers
        self.cache_ttl = cache_ttl
        self.max_cache_entries = max_cache_entries
        self._cache: dict[str, tuple[float, list[KaraokeCandidate]]] = {}
        self._cache_lock = threading.Lock()

    def _options(self, limit: int = 6):
        opts = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "skip_download": True,
            "playlistend": limit,
        }
        if self.tools_dir:
            opts["ffmpeg_location"] = str(self.tools_dir)
        return opts

    @staticmethod
    def _queries(track: ResolvedTrack) -> list[str]:
        return [
            f'"{track.artist}" "{track.title}" karaoke',
            f'"{track.artist}" "{track.title}" instrumental',
            f'{track.artist} {track.title} backing track',
        ]

    def _search_one(self, query: str) -> list[KaraokeCandidate]:
        import yt_dlp
        out = []
        with yt_dlp.YoutubeDL(self._options()) as ydl:
            try:
                info = ydl.extract_info(f"ytsearch6:{query}", download=False)
            except Exception:
                return out
            for entry in (info or {}).get("entries", []) or []:
                if not entry or not entry.get("id"):
                    continue
                title = entry.get("title", "")
                channel = entry.get("uploader") or entry.get("channel") or ""
                kind = classify_karaoke_candidate(title, channel)
                out.append(KaraokeCandidate(
                    id=entry["id"],
                    url=f"https://www.youtube.com/watch?v={entry['id']}",
                    title=title,
                    channel=channel,
                    kind=kind,
                    duration=entry.get("duration"),
                    thumbnail=(entry.get("thumbnails") or [{}])[-1].get("url", ""),
                ))
        return out

    def _cache_get(self, key: str) -> list[KaraokeCandidate] | None:
        with self._cache_lock:
            entry = self._cache.get(key)
        if entry is None:
            return None
        timestamp, candidates = entry
        if (time.monotonic() - timestamp) >= self.cache_ttl:
            return None
        return candidates

    def _cache_put(self, key: str, candidates: list[KaraokeCandidate]) -> None:
        with self._cache_lock:
            self._cache[key] = (time.monotonic(), candidates)
            # A long-running desktop session can rack up a lot of distinct
            # searches; the TTL alone only expires an entry the next time
            # it's looked up, so a session that never re-searches the same
            # song again would otherwise keep every entry forever. Sweep
            # expired entries first, then trim the oldest if that alone
            # isn't enough to get back under the cap.
            if len(self._cache) > self.max_cache_entries:
                now = time.monotonic()
                expired = [k for k, (ts, _) in self._cache.items() if now - ts >= self.cache_ttl]
                for k in expired:
                    del self._cache[k]
                if len(self._cache) > self.max_cache_entries:
                    oldest_first = sorted(self._cache.items(), key=lambda kv: kv[1][0])
                    for k, _ in oldest_first[: len(self._cache) - self.max_cache_entries]:
                        del self._cache[k]

    def search(self, track: ResolvedTrack) -> list[KaraokeCandidate]:
        key = dedup_key(track.artist, track.title)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        all_candidates = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(self._queries(track)))) as pool:
            futures = [pool.submit(self._search_one, q) for q in self._queries(track)]
            for future in as_completed(futures):
                all_candidates.extend(future.result())

        seen = set()
        unique = []
        for c in all_candidates:
            if c.id in seen:
                continue
            seen.add(c.id)
            c.confidence = score_karaoke_candidate(track, c)
            unique.append(c)
        result = sorted(unique, key=lambda x: x.confidence, reverse=True)

        self._cache_put(key, result)
        return result

    def resolve(self, track: ResolvedTrack, threshold: float = 0.68,
                max_duration_delta: float | None = None) -> KaraokeCandidate | None:
        """Best karaoke candidate, or None.

        When the studio duration (`track.duration`) is known, candidates whose
        own duration differs by more than `max_duration_delta` seconds are
        dropped (Bug B: extended intros/outros mean the lyric timing of the
        studio recording would not fit), and small deltas lower the score a
        little so an exact-length upload wins over a longer one.
        """
        candidates = self.search(track)
        if track.duration:
            kept = []
            for c in candidates:
                if not c.duration:
                    kept.append(c)            # unknown length: let the audio check decide later
                    continue
                c.duration_delta = abs(float(c.duration) - float(track.duration))
                if max_duration_delta is not None and c.duration_delta > max_duration_delta:
                    continue
                kept.append(c)
            # re-rank on a copy so the shared cache entries keep their base score
            candidates = sorted(
                kept, key=lambda c: c.confidence - min(0.15, (c.duration_delta or 0.0) * 0.01),
                reverse=True)
        return candidates[0] if candidates and candidates[0].confidence >= threshold else None
