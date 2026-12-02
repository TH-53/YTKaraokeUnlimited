import os
import sys
from concurrent.futures import ThreadPoolExecutor

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import logging
import re
import shutil
import threading
import time
import webbrowser
import webview
import numpy as np
import soundfile as sf
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs, urlparse, unquote

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

def _setup_logging() -> None:
    """Console (when there is one) + logs/app.log. Under pythonw there is no console, so the
    file is the only place a user (or a bug report) can look."""
    from logging.handlers import RotatingFileHandler
    handlers = []
    try:
        (PROJECT_ROOT / "logs").mkdir(exist_ok=True)
        handlers.append(RotatingFileHandler(PROJECT_ROOT / "logs" / "app.log", maxBytes=1_000_000,
                                            backupCount=2, encoding="utf-8"))
    except OSError:
        pass
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    for h in handlers:
        h.setLevel(logging.INFO)          # DEBUG entries (ytk.* loggers) only go to the in-app log
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=handlers or None, force=True)
    from backend import applog
    applog.install()

    def _hook(exc_type, exc, tb):
        logging.critical("Uncaught exception", exc_info=(exc_type, exc, tb))
        sys.__excepthook__(exc_type, exc, tb)
    sys.excepthook = _hook


_setup_logging()

from backend.downloader import AudioDownloader
from backend.sanitizer import get_folder_name
from backend.search import ArtistResolver, KaraokeResolver, TrackResolver, parse_search_query
from backend.search.models import ResolvedTrack
from backend.search.youtube import YouTubeSearcher
from backend.alignment import AlignmentContext, AlignmentRouter
from backend.alignment.engines import FireRedEngine, HubertFAEngine, MmsCtcEngine, SOFAEngine
from backend.lyrics.pipeline import LyricsPipeline  # submodule path: independent of the package re-export
from backend.lyrics.validation import guess_language
from backend.pipeline_config import AccuracyTier, ProcessingConfig
from backend import applog, library, spotify_login, ui_settings, user_settings
from backend.cleanup import JobGate, RawTempCleaner
from backend.lyrics.scripts import attach_romanization, romanization_status, romanize_words
from backend.setup import core as setup_core
from backend.setup.components import get_manager as get_component_manager
from backend.setup.store import spotify_cookie
from backend.search.canonical import CanonicalMetadataResolver, VocalStyle
from backend.search.scorer import classify_karaoke_candidate
from backend.sync import compare_durations, map_lines, match_timelines
from backend.lyrics.postprocess import finalize_lines, lines_to_payload
from backend.lyrics.word_verify import choose_candidate
from backend.vocal_activity import VocalEnvelope, load_mono_16k
from backend.resource_manager import gpu_gate, sweeper, LazyResource, monitor as resource_monitor

GENERATED_DIR = PROJECT_ROOT / "content" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

# _raw_temp holds throw-away downloads. It is cleaned on startup and whenever the last running
# pipeline job ends (success or error); see backend/cleanup.py.
RAW_CLEANER = RawTempCleaner(GENERATED_DIR)
JOBS = JobGate(RAW_CLEANER)
STARTUP_CLEAN_MIN_AGE_S = 120     # leave files a second running copy of the app may still be writing

UI_DIR = SRC_DIR / "web" if (SRC_DIR / "web" / "index.html").exists() else SRC_DIR

_YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})")

# How many search results get an eager (blocking) karaoke-availability check
# inline in /api/search. Kept small and cheap on purpose -- the rest of the
# visible rows are checked afterwards via GET /api/karaoke-check, called by
# the frontend once results are already on screen (see script.js). Search
# used to eagerly enrich up to 5 candidates, each firing up to 3 more YouTube
# searches on a cold cache -- up to ~15-20 network round trips before the
# user saw a single result. Decoupling this is the main fix for "search is
# slow": the ranked list now renders after just the catalog search itself,
# and karaoke availability fills in a moment later per-row.
EAGER_ENRICH_LIMIT = 0

# "Load more" in the search list: results per page, and how many recent queries / artists keep
# their already-shown results in memory (so page 2 never repeats page 1).
SEARCH_PAGE_SIZE = 10
ARTIST_PAGE_SIZE = 25
SEARCH_SESSIONS = 24


AUDIO_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg",
               ".m4a": "audio/mp4", ".opus": "audio/ogg", ".webm": "audio/webm"}


def _safe_audio_path(raw: str) -> "Path | None":
    """/api/audio may only stream audio files of generated songs. It used to serve ANY path on
    the disk (e.g. ?path=C:/Users/me/Documents/passwords.txt)."""
    try:
        path = Path(unquote(raw or "")).resolve()
        root = GENERATED_DIR.resolve()
    except (OSError, ValueError):
        return None
    if path.suffix.lower() not in AUDIO_TYPES or not path.is_file():
        return None
    try:
        path.relative_to(root)
    except ValueError:
        return None
    return path


def extract_video_id(url: str) -> str | None:
    """Best-effort YouTube video id extraction. SimpMusic and the YT-transcript
    providers are keyed by video id, not text search, so this matters even
    though the resolver already picked the URL for us."""
    if not url:
        return None
    match = _YT_ID_RE.search(url)
    return match.group(1) if match else None


class LyricsNotFound(Exception):
    """A manually chosen lyrics provider returned nothing usable; the existing lyrics stay untouched."""

    def __init__(self, message: str, attempts: list):
        super().__init__(message)
        self.attempts = attempts


class GlobalPipeline:
    def __init__(self):
        self.output_dir = GENERATED_DIR
        self.downloader = AudioDownloader(output_dir=self.output_dir)
        tools_dir = PROJECT_ROOT / "bin" / "tools"
        self.track_resolver = TrackResolver(youtube=YouTubeSearcher(tools_dir=tools_dir))
        self.karaoke_resolver = KaraokeResolver(tools_dir=tools_dir)
        # Reuses the TrackResolver's own YTMusic client instead of spinning up
        # a second one -- artist search and track search hit the same catalog.
        self.artist_resolver = ArtistResolver(ytmusic=self.track_resolver.ytmusic)
        self.lyrics_pipeline = LyricsPipeline()
        self.canonical = CanonicalMetadataResolver(self.track_resolver.ytmusic)
        self._alignment_router: AlignmentRouter | None = None
        self._search_sessions: dict = {}           # "load more": what each recent query already showed
        self._search_lock = threading.Lock()
        from backend.separator import HybridStemSeparator
        self.separator = HybridStemSeparator()
        # WhisperAligner (tier-3 + tier-2 fallback only) is genuinely heavy
        # (loads a real ASR model onto GPU/CPU) and, once a song needs it,
        # used to stay resident forever. It's now a LazyResource registered
        # with the same idle-unload sweeper separator.py already uses, so it
        # frees its memory after a period of not being needed instead of
        # pinning it for the rest of the session.
        self._aligner_resource: LazyResource | None = None
        self._lyrics_aligner = None   # LyricsAligner (forced-align facade); manages its own sweeper registration.
        ffmpeg_bin_path = tools_dir

        if ffmpeg_bin_path.exists():
            ffmpeg_dir = str(ffmpeg_bin_path.resolve())
            current_path = os.environ.get("PATH", "")
            if ffmpeg_dir not in current_path.split(os.pathsep):
                os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
            if os.name == "nt":
                try:
                    os.add_dll_directory(ffmpeg_dir)
                except (AttributeError, FileNotFoundError, OSError):
                    pass
            logging.info("Bundled tool directory added to PATH: %s", ffmpeg_dir)

    def get_separator(self):
        return self.separator

    def get_separator_options(self) -> dict:
        """Return local + official separator choices for the UI."""
        return self.separator.options()

    @property
    def aligner(self):
        """WhisperAligner -- only loaded when something actually needs free
        transcription: tier-3 (no lyrics found anywhere) or tier-2's
        WhisperTextAligner fallback (forced alignment failed)."""
        if self._aligner_resource is None:
            def _build():
                try:
                    import torch
                except ImportError:
                    raise ImportError("PyTorch is not installed. Please run: pip install torch torchaudio")
                from backend.aligner import WhisperAligner
                device = "cuda" if (torch.cuda.is_available() and _ctranslate2_cuda()) else "cpu"
                model_size = user_settings.transcription_model_path() or resource_monitor.recommended_whisper_model(device)
                logging.info(f"Initializing Whisper Aligner on device: {device} (model={model_size})")
                return WhisperAligner(model_size=model_size, device=device)

            self._aligner_resource = LazyResource("whisper-aligner", _build)
            sweeper.register(self._aligner_resource, idle_timeout=900)
        return self._aligner_resource.get()

    def reload_aligner(self) -> None:
        """Drop the loaded Whisper model so the next use picks up a changed model setting."""
        if self._aligner_resource is not None:
            self._aligner_resource.unload()

    @property
    def lyrics_aligner(self):
        if self._lyrics_aligner is None:
            from backend.aligner import LyricsAligner
            self._lyrics_aligner = LyricsAligner()
        return self._lyrics_aligner

    def _track_dict(self, track, local: bool) -> dict:
        """Shared JSON shape for a search result row, used by both
        /api/search and /api/artist-songs. `is_existing_karaoke` starts
        False and `karaoke_check_pending` tells the frontend to call
        /api/karaoke-check for this row once it's rendered (skipped
        entirely for rows we already know are locally cached)."""
        return {
            "id": track.id,
            "url": track.url,
            "title": track.title,
            "artist": track.artist,
            "duration": (
                f"{int(track.duration // 60)}:{int(track.duration % 60):02d}"
                if track.duration is not None else "YouTube"
            ),
            "duration_seconds": track.duration,
            "thumbnail": track.thumbnail or "",
            "action": "play" if local else "generate",
            "is_generated": local,
            "is_existing_karaoke": False,
            "karaoke_check_pending": not local,
            "source": track.source,
            "channel": track.channel,
            "confidence": round(track.confidence, 3),
            "karaoke_kind": None,
        }

    def _search_session(self, key, reset: bool) -> dict:
        """Per-query memory of what the user has already been shown (bounded LRU)."""
        with self._search_lock:
            state = None if reset else self._search_sessions.pop(key, None)
            if state is None:
                state = {"keys": set(), "items": None}
            self._search_sessions[key] = state                     # most recent last
            while len(self._search_sessions) > SEARCH_SESSIONS:
                self._search_sessions.pop(next(iter(self._search_sessions)))
            return state

    def search_tracks(self, query: str, mode: str, page: int = 0) -> dict:
        """One page of ranked results. Page 0 starts a fresh search; later pages return only
        tracks that were not shown yet (more catalog results, then ordinary YouTube)."""
        from backend.search.normalizer import dedup_key
        request = parse_search_query(query, mode=mode)
        page = max(0, int(page or 0))
        state = self._search_session(("tracks", mode, " ".join(query.lower().split())), reset=page == 0)
        shown = set(state["keys"])
        tracks = self.track_resolver.resolve(request, limit=SEARCH_PAGE_SIZE + 1, exclude=shown)
        has_more = len(tracks) > SEARCH_PAGE_SIZE
        tracks = tracks[:SEARCH_PAGE_SIZE]
        with self._search_lock:
            state["keys"].update(dedup_key(t.artist, t.title) for t in tracks)

        def enrich(index, track):
            local = self.downloader._is_local_generated(track.artist, track.title)
            result = self._track_dict(track, local)
            # A handful of top results still get an eager check so the very
            # first row or two can show "Play" immediately without a visible
            # pop-in; everything else is left to the frontend's follow-up
            # /api/karaoke-check calls once results are on screen.
            if not local and page == 0 and index < EAGER_ENRICH_LIMIT:
                karaoke = self.karaoke_resolver.resolve(track)
                if karaoke:
                    result.update({
                        "url": karaoke.url,
                        "action": "play",
                        "is_existing_karaoke": True,
                        "karaoke_check_pending": False,
                        "karaoke_kind": karaoke.kind,
                    })
                else:
                    result["karaoke_check_pending"] = False
            return result

        if EAGER_ENRICH_LIMIT > 0 and page == 0:
            with ThreadPoolExecutor(max_workers=resource_monitor.max_io_workers()) as pool:
                items = list(pool.map(lambda pair: enrich(*pair), enumerate(tracks)))
        else:
            items = [enrich(i, t) for i, t in enumerate(tracks)]
        return {"type": "tracks", "tracks": items, "page": page, "has_more": has_more}

    def check_karaoke(self, artist: str, title: str, duration: float | None = None,
                      accuracy_tier=None) -> dict:
        """Single-track, on-demand version of the enrichment /api/search used
        to do eagerly for every result. With the studio duration known, karaoke
        uploads of a clearly different length are not offered (Bug B); the limit
        depends on the speed/accuracy tier (Maximum can verify by audio instead)."""
        config = ProcessingConfig.from_value(accuracy_tier)
        probe = ResolvedTrack(id="", url="", artist=artist, title=title, source="", confidence=1.0,
                              duration=duration)
        karaoke = self.karaoke_resolver.resolve(probe, max_duration_delta=config.karaoke_max_duration_delta)
        return {
            "found": bool(karaoke),
            "url": karaoke.url if karaoke else None,
            "kind": karaoke.kind if karaoke else None,
            "confidence": round(karaoke.confidence, 3) if karaoke else 0.0,
            "duration_delta": karaoke.duration_delta if karaoke else None,
        }

    def search_by_artist(self, query: str) -> dict:
        """Artist Search mode: resolve the typed name to an artist channel
        (auto if unambiguous) or return candidates for the UI to show as a
        disambiguation step."""
        candidates = self.artist_resolver.resolve_candidates(query)
        auto = self.artist_resolver.auto_resolved(candidates)
        if auto is not None:
            return self._artist_songs_payload(auto.id, auto.name, auto.thumbnail)
        return {
            "type": "candidates",
            "candidates": [
                {"id": c.id, "name": c.name, "thumbnail": c.thumbnail,
                 "subscribers": c.subscribers, "confidence": round(c.confidence, 3)}
                for c in candidates
            ],
        }

    def artist_songs(self, channel_id: str, page: int = 0) -> dict:
        """Song list for a channel id the user explicitly picked from the
        Artist Search disambiguation step (or the next page of it)."""
        return self._artist_songs_payload(channel_id, "", "", page)

    def _artist_songs_payload(self, channel_id: str, name: str, thumbnail: str, page: int = 0) -> dict:
        """The artist's catalog can hold hundreds of songs. It is fetched once, kept for a while,
        and handed out in pages -- rendering (and karaoke-checking) 500 rows at once froze the UI."""
        page = max(0, int(page or 0))
        state = self._search_session(("artist", channel_id), reset=page == 0)
        if state["items"] is None:
            state["items"] = self.artist_resolver.songs_for_artist(channel_id)
        tracks = state["items"]
        chunk = tracks[page * ARTIST_PAGE_SIZE:(page + 1) * ARTIST_PAGE_SIZE]
        return {
            "type": "songs",
            "artist": {"id": channel_id, "name": name, "thumbnail": thumbnail},
            "tracks": [
                self._track_dict(t, self.downloader._is_local_generated(t.artist, t.title))
                for t in chunk
            ],
            "page": page,
            "total": len(tracks),
            "has_more": (page + 1) * ARTIST_PAGE_SIZE < len(tracks),
        }

    @staticmethod
    def _write_lyrics_file(path, title, artist, separator_info, lyrics_source, synced_lyrics, word_alignments, tier=AccuracyTier.BALANCED, source_url=""):
        source_url = (source_url or "").replace('"', "%22").strip()
        if not source_url and Path(path).exists():          # a re-fetch without a url keeps the stored one
            try:
                m = re.search(r'^source_url:\s*"([^"]*)"', Path(path).read_text(encoding="utf-8"), re.MULTILINE)
                source_url = m.group(1) if m else ""
            except OSError:
                pass
        yaml_content = (
            f"title: \"{title}\"\n"
            f"artist: \"{artist}\"\n"
            f"separator_selection: \"{separator_info['selection']}\"\n"
            f"separator_source: \"{separator_info['source']}\"\n"
            f"separator_label: \"{separator_info['label']}\"\n"
            f"lyrics_source: \"{lyrics_source or 'none'}\"\n"
            f"source_url: \"{source_url}\"\n"
            f"accuracy_tier: {int(tier)}\n"
            f"lyrics:\n" + json.dumps(synced_lyrics, indent=2) + "\n"
            f"alignments:\n" + json.dumps(word_alignments, indent=2)
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(yaml_content)

    @staticmethod
    def _read_lyrics_tier(path) -> AccuracyTier:
        """Tier the cached lyrics file was built at; legacy files count as Balanced."""
        try:
            m = re.search(r"^accuracy_tier:\s*(\d+)", Path(path).read_text(encoding="utf-8"), re.MULTILINE)
            return AccuracyTier(max(0, min(2, int(m.group(1))))) if m else AccuracyTier.BALANCED
        except Exception:
            return AccuracyTier.BALANCED

    @staticmethod
    def _read_lyrics_file(path):
        """Returns (lyrics, alignments, source) from the cached lyricsfile."""
        synced_lyrics, word_alignments, source = [], [], None
        try:
            content = Path(path).read_text(encoding="utf-8")
            m = re.search(r'^lyrics_source:\s*"([^"]*)"', content, re.MULTILINE)
            if m:
                source = None if m.group(1) == "none" else m.group(1)
            head, sep, tail = content.partition("\nlyrics:\n")
            if sep:
                if "\nalignments:\n" in tail:
                    lyrics_part, align_part = tail.split("\nalignments:\n", 1)
                    synced_lyrics = json.loads(lyrics_part.strip() or "[]")
                    word_alignments = json.loads(align_part.strip() or "[]")
                else:
                    synced_lyrics = json.loads(tail.strip() or "[]")
        except Exception as e:
            logging.warning(f"Could not read existing lyrics file: {e}")
        return synced_lyrics, word_alignments, source

    # ------------------------------------------------------------------ #
    # alignment routing / language probe / canonical metadata
    # ------------------------------------------------------------------ #
    @property
    def alignment_router(self) -> AlignmentRouter:
        if self._alignment_router is None:
            mms = MmsCtcEngine(lambda: self.lyrics_aligner)
            self._alignment_router = AlignmentRouter(
                [SOFAEngine(), HubertFAEngine(), FireRedEngine(), mms], fallback=mms)
        return self._alignment_router

    def _canonical_for(self, artist, title, duration, video_id=None):
        try:
            return self.canonical.resolve(artist, title, duration_hint=duration, video_id=video_id)
        except Exception as e:
            logging.warning(f"Canonical metadata lookup failed: {e}")
            return None

    def _probe_language(self, vocal_path) -> str | None:
        """Language the singer is actually singing (Whisper language ID on 30 s
        of the vocal stem). Only called when the script check is ambiguous."""
        try:
            x = load_mono_16k(str(vocal_path))
            if x.size < 16000 * 5:
                return None
            mid = x.size // 2
            seg = x[max(0, mid - 15 * 16000): mid + 15 * 16000]
            with gpu_gate.slot():
                result = self.aligner.model.detect_language(audio=seg)
            lang, prob = result[0], float(result[1])
            return lang if prob >= 0.6 else None
        except Exception as e:
            logging.info(f"Language probe unavailable: {e}")
            return None

    def _transcribe_sample(self, vocal_path, seconds: float = 40.0) -> str:
        """Whisper transcript of ~40 s from the middle of the vocal stem; used only to
        sanity-check lyrics candidates (Maximum Accuracy)."""
        import tempfile
        from scipy.io import wavfile
        x = load_mono_16k(str(vocal_path))
        n = int(seconds * 16000)
        mid = x.size // 2
        clip = x[max(0, mid - n // 2): mid + n // 2]
        if clip.size < 16000 * 5:
            return ""
        language = self._probe_language(vocal_path)      # known sung language beats Whisper's auto-detect on singing
        with tempfile.TemporaryDirectory(prefix="asrcheck_") as tmp:
            path = Path(tmp) / "clip.wav"
            wavfile.write(str(path), 16000, (np.clip(clip, -1, 1) * 32767).astype(np.int16))
            with gpu_gate.slot():
                words = self.aligner.transcribe_with_timestamps(str(path), language=language, beam_size=5)
        return " ".join(str(w.get("word", "")) for w in words)

    @staticmethod
    def _audio_duration(path) -> float | None:
        try:
            return float(sf.info(str(path)).duration)
        except Exception:
            return None

    # A vocal stem this far below the mix is separator residue, not singing.
    EMPTY_STEM_DB_BELOW_MIX = 30.0

    @classmethod
    def _vocal_stem_is_empty(cls, vocal_path, mix_path) -> bool:
        """Absolute level test (stem vs. the mix it came from). Deliberately not
        VocalEnvelope.has_vocals: that one is relative to the stem's own
        loudness and would call continuous, pause-free singing 'empty'."""
        try:
            def rms_db(path):
                x = load_mono_16k(str(path))
                return 20.0 * np.log10(max(float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0, 1e-9))
            return rms_db(vocal_path) < rms_db(mix_path) - cls.EMPTY_STEM_DB_BELOW_MIX
        except Exception:
            return False

    @staticmethod
    def _title_says_karaoke(artist: str, title: str) -> bool:
        """Bug A: a karaoke/instrumental upload picked straight from search
        never carried the is_existing_karaoke flag; the title still says so."""
        kind = classify_karaoke_candidate(title, artist)
        return kind in ("karaoke", "instrumental", "vocal_removal", "sing_along")

    # ------------------------------------------------------------------ #
    # lyrics
    # ------------------------------------------------------------------ #
    def _acquire_lyrics(self, artist, title, duration, video_id, vocal_path, is_existing_karaoke,
                        spotify_token=None, config=None, canonical=None,
                        align_vocal_path=None, sync=None, provider=None):
        """Fetch + validate lyrics, route alignment, split lead/backing vocals.

        `align_vocal_path` is the vocal stem to align against. For a plain song
        that is `vocal_path`; for a karaoke track it is None (its vocal stem is
        silence) unless Maximum Accuracy separated the STUDIO recording, in
        which case lyrics are aligned there and mapped onto the karaoke timeline
        through `sync` (a sync.SyncResult).

        Returns (payload_lines, flat_word_alignments, source, info) where
        info = {engines, notes, karaoke_rejected, sync_quality}."""
        config = config or ProcessingConfig.from_value(None)
        spotify_token = spotify_token or spotify_cookie()        # saved by Setup -> Spotify verbinden
        info = {"engines": [], "notes": [], "karaoke_rejected": False, "sync_quality": None, "attempts": [],
                "word_sync": None}
        if align_vocal_path is None and not is_existing_karaoke:
            align_vocal_path = vocal_path
        probe_path = align_vocal_path

        report = self.lyrics_pipeline.fetch_report(
            artist=artist, title=title, duration=duration,
            video_id=video_id, spotify_token=spotify_token,
            config=config, canonical=canonical,
            audio_language_probe=(lambda: self._probe_language(probe_path)) if probe_path else None,
            prefs=user_settings.lyrics_prefs(forced_provider=provider),
            asr_text=(lambda: self._transcribe_sample(probe_path)) if probe_path and config.verify_lyrics_with_asr else None,
        )
        lyrics_result = report.result
        info["attempts"] = report.attempts

        lyrics_source = None
        lines = []
        env = VocalEnvelope.try_from_file(align_vocal_path) if align_vocal_path else None
        style = canonical.style if canonical is not None else VocalStyle.SINGING

        # Several providers returned word timing? Let the vocal stem decide instead of list order.
        if lyrics_result and config.compare_candidates > 1 and env is not None and env.has_vocals:
            try:
                picked, cnotes = choose_candidate(report.candidates, env, config.compare_candidates)
                if picked is not None:
                    lyrics_result = picked
                info["notes"].extend(cnotes)
                for n in cnotes:
                    logging.info(f"[lyrics] {n}")
            except Exception as e:
                logging.warning(f"Candidate comparison failed ({e}); keeping the top-ranked source.")

        def ctx_for(text_sample: str) -> AlignmentContext:
            return AlignmentContext(vocal_path=str(align_vocal_path), config=config, style=style,
                                    language=guess_language(text_sample), env=env,
                                    whisper_factory=lambda: self.aligner,
                                    preferred_engine=user_settings.preferred_aligner())

        if lyrics_result and lyrics_result.lines:
            lyrics_source = lyrics_result.source
            lines = lyrics_result.lines
            # Where the word timing comes from: the provider itself ("provider"), or -- when only
            # line timing exists -- the local forced aligner ("local_alignment").
            info["word_sync"] = "provider" if lyrics_result.is_word_synced else "local_alignment"
            if align_vocal_path:
                try:
                    with gpu_gate.slot():
                        routed = self.alignment_router.align(lines, ctx_for(lyrics_result.all_text()))
                    lines = routed.lines
                    info["engines"], info["notes"] = routed.engines_used, info["notes"] + routed.notes
                    info["word_sync_quality"] = None if routed.quality is None else round(routed.quality, 3)
                    info["word_sync_agreement"] = None if routed.agreement is None else round(routed.agreement, 3)
                    if not any(l.words for l in lines):
                        info["word_sync"] = "estimated"
                except Exception as e:
                    logging.warning(f"Alignment crashed ({e}); using estimated word timing.")
                    info["word_sync"] = "estimated"
            elif not lyrics_result.is_word_synced:
                info["word_sync"] = "estimated"          # no vocal stem to align against
        elif align_vocal_path and not provider:
            logging.warning(f"No lyrics found anywhere for '{artist} - {title}'; "
                            f"falling back to full Whisper transcription.")
            try:
                with gpu_gate.slot():
                    lines = self.aligner.transcribe_as_lines(str(align_vocal_path))
                    lines = self.lyrics_aligner.refine_transcribed(str(align_vocal_path), lines, env=env)
                lyrics_source = "whisper_fallback"
            except Exception as e:
                logging.warning(f"Whisper fallback transcription failed or was skipped: {e}")
            if lyrics_source == "whisper_fallback":
                info["word_sync"] = "whisper_transcription"

        # Karaoke playback with lyrics aligned on the studio vocals: move the
        # lines onto the karaoke timeline -- but only where the mapping is sane.
        if sync is not None and lines:
            reliability = sync.line_reliability(lines)
            info["sync_quality"] = round(min(sync.match_quality, reliability), 3)
            if sync.ok and reliability >= 0.9:
                lines = map_lines(lines, sync.tmap)
                env = None                      # the envelope belongs to the studio timeline now
                info["notes"].append(f"mapped to karaoke timeline ({'; '.join(sync.notes)})")
            else:
                info["karaoke_rejected"] = True
                info["notes"].append(f"karaoke arrangement differs (line reliability {reliability:.2f}); "
                                     f"using the studio recording instead")

        lines = finalize_lines(lines, env=env)
        synced_lyrics = lines_to_payload(lines)
        word_alignments = [
            {"word": w.text, "start": w.start, "end": w.end, "confidence": w.confidence}
            for line in lines for w in line.words
        ]
        return synced_lyrics, word_alignments, lyrics_source, info

    def _artifact_dir(self, artist, title, separator_selection, is_existing_karaoke):
        from backend.separator import LOCAL_PRIMARY_SELECTION, normalize_selection
        selection = normalize_selection(separator_selection)
        song_dir = self.output_dir / get_folder_name(artist, title)
        if is_existing_karaoke:
            return song_dir / "separations" / "existing-karaoke", "existing-karaoke"
        if selection == LOCAL_PRIMARY_SELECTION:
            return song_dir, selection
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", selection).strip("._-")
        return song_dir / "separations" / (safe or "separator"), selection

    @staticmethod
    def _write_guide_vocals(ref_vocal, sync, karaoke_audio, out_path) -> bool:
        """Maximum Accuracy already separated the studio recording to verify the karaoke track.
        Reuse its vocals as the karaoke's vocal stem ("Hear vocals" in the player): re-timed onto
        the karaoke timeline, so the guide vocals line up with the karaoke backing. False when
        there is no trustworthy mapping (the caller then writes a silent stem as before)."""
        if ref_vocal is None or sync is None or not sync.ok or sync.tmap is None:
            return False
        try:
            from backend.sync.audio_sync import warp_to_target
            data, sr = sf.read(str(ref_vocal), dtype="float32", always_2d=True)
            target_seconds = float(sf.info(str(karaoke_audio)).duration)
            sf.write(str(out_path), warp_to_target(data, sr, sync.tmap, target_seconds), sr)
            logging.info("[karaoke] guide vocals from the studio recording saved as the vocal stem")
            return True
        except Exception as e:                                      # noqa: BLE001
            logging.warning(f"Could not build guide vocals from the studio recording ({e})")
            return False

    # ---- studio reference (Maximum Accuracy / karaoke fallback) ---------------
    def _prepare_reference(self, artist, title, selection, canonical, original_url):
        """Studio recording separated into stems, cached under
        <song>/separations/reference. Returns (vocal_path, instrumental_path) or None."""
        ref_dir = self.output_dir / get_folder_name(artist, title) / "separations" / "reference"
        vocal, instr = ref_dir / "vocal.wav", ref_dir / "instrumental.wav"
        if vocal.exists() and instr.exists():
            return vocal, instr
        url = original_url or (canonical.url if canonical is not None else None)
        if not url:
            return None
        try:
            ref_dir.mkdir(parents=True, exist_ok=True)
            raw = self.downloader.download_audio(url)
            with gpu_gate.slot():
                self.get_separator().separate_vocals(raw, str(vocal), str(instr), selection=selection)
            return vocal, instr
        except Exception as e:
            logging.warning(f"Could not prepare the studio reference ({e})")
            return None

    @staticmethod
    def _add_romanization(result: dict, force: bool = False) -> dict:
        """Attach `rom` (Latin reading) to every non-Latin word of result["lyrics"]["lyrics"], using
        the same romanizer the aligner uses for its CTC text, so what is shown and what was timed
        are the same tokens. Derived data: added to the API response only, never to the cache file."""
        status = romanization_status()
        stats = attach_romanization((result.get("lyrics") or {}).get("lyrics"))
        info = {"forced": bool(force), **status, **stats}
        if stats["words"] or force:
            result.setdefault("processing", {})["romanization"] = info
        if stats["missing"] and (force or not status["available"]):
            applog.warn("lyrics", "Romanisation: %d of %d non-Latin word(s) could not be romanised "
                        "(engines available: %s). Install pykakasi / uroman / unidecode for full coverage.",
                        stats["missing"], stats["words"], ", ".join(status["backends"]) or "none")
        elif stats["words"]:
            applog.debug("lyrics", "Romanisation: %d/%d non-Latin word(s) romanised (%s)",
                         stats["romanized"], stats["words"], ", ".join(status["backends"]))
        return result

    def refetch_lyrics(self, url, artist, title, separator_selection="local:primary",
                       is_existing_karaoke=False, duration=None, spotify_token=None,
                       accuracy_tier=None, original_url=None, provider=None, force_romanization=False):
        """Re-run only the lyrics step for an already generated track (new
        provider results, better matching) without touching the stems."""
        config = ProcessingConfig.from_value(accuracy_tier)
        artifact_dir, cache_key = self._artifact_dir(artist, title, separator_selection, is_existing_karaoke)
        vocal_path = artifact_dir / "vocal.wav"
        if not vocal_path.exists():
            raise FileNotFoundError("Track has not been generated yet.")
        canonical = self._canonical_for(artist, title, duration, extract_video_id(url or ""))
        align_vocal, sync = None, None
        if is_existing_karaoke and config.verify_against_original:
            align_vocal, sync = self._verify_karaoke_against_original(
                artist, title, separator_selection, canonical, original_url, artifact_dir / "instrumental.wav")
            if align_vocal is not None:      # a silent stem from an earlier run becomes real guide vocals
                self._write_guide_vocals(align_vocal, sync, artifact_dir / "instrumental.wav", vocal_path)
        synced_lyrics, word_alignments, source, info = self._acquire_lyrics(
            artist=artist, title=title, duration=duration, video_id=extract_video_id(url or ""),
            vocal_path=vocal_path, is_existing_karaoke=is_existing_karaoke, spotify_token=spotify_token,
            config=config, canonical=canonical, align_vocal_path=align_vocal, sync=sync,
            provider=provider if provider not in (None, "", "auto") else None,
        )
        if provider not in (None, "", "auto") and not synced_lyrics:
            from backend.lyrics.pipeline import PROVIDER_LABELS
            detail = "; ".join(f"{PROVIDER_LABELS.get(a['provider'], a['provider'])}: {a.get('detail') or a['status']}"
                               for a in info.get("attempts", [])) or "no result"
            raise LyricsNotFound(f"No lyrics from the chosen provider ({detail}). Existing lyrics were kept.",
                                 info.get("attempts", []))
        sep_info = {"selection": cache_key, "source": "cached", "label": cache_key}
        self._write_lyrics_file(artifact_dir / "lyrics.lyricsfile.yaml", title, artist, sep_info,
                               source, synced_lyrics, word_alignments, tier=config.tier, source_url=url or "")
        applog.info("lyrics", "Refetch done for '%s - %s': %d line(s) from %s", artist, title,
                    len(synced_lyrics), source or "no source")
        result = {"lyrics": synced_lyrics, "alignments": word_alignments, "source": source,
                  "processing": self._processing_payload(config, canonical, info)}
        # refetch returns the lyrics container itself, so wrap it for the shared helper
        wrapper = {"lyrics": result, "processing": result["processing"]}
        self._add_romanization(wrapper, force_romanization)
        return result

    def _verify_karaoke_against_original(self, artist, title, selection, canonical, original_url, karaoke_audio):
        """Maximum Accuracy: separate the studio recording, DTW-match its
        instrumental against the karaoke audio. Returns (ref_vocal, SyncResult)
        or (None, None) when no studio recording could be obtained."""
        from backend.separator import normalize_selection
        ref = self._prepare_reference(artist, title, normalize_selection(selection), canonical, original_url)
        if ref is None:
            logging.warning("No studio recording available to verify the karaoke track against; "
                            "its timing is unverified.")
            return None, None
        ref_vocal, ref_instr = ref
        sync = match_timelines(load_mono_16k(str(ref_instr)), load_mono_16k(str(karaoke_audio)))
        logging.info(f"[sync] karaoke vs studio: ok={sync.ok}; {'; '.join(sync.notes)}")
        return ref_vocal, sync

    @staticmethod
    def _processing_payload(config, canonical, info) -> dict:
        return {
            "accuracy_tier": int(config.tier),
            "accuracy_label": config.tier.label,
            "engines": info.get("engines", []),
            "notes": info.get("notes", []),
            "karaoke_rejected": info.get("karaoke_rejected", False),
            "sync_quality": info.get("sync_quality"),
            "lyrics_attempts": info.get("attempts", []),
            "word_sync": info.get("word_sync"),
            "word_sync_quality": info.get("word_sync_quality"),
            "word_sync_agreement": info.get("word_sync_agreement"),
            "canonical_duration": getattr(canonical, "duration", None),
            "vocal_style": getattr(getattr(canonical, "style", None), "value", None),
        }

    # ---- main entry point -----------------------------------------------------------
    def process_url(self, url: str, artist: str, title: str, separator_selection: str = "local:primary",
                     is_existing_karaoke: bool = False, spotify_token: str | None = None,
                     duration: float | None = None, accuracy_tier=None,
                     original_url: str | None = None, force_romanization: bool = False,
                     force_refresh: bool = False) -> dict:
        from backend.separator import normalize_selection

        config = ProcessingConfig.from_value(accuracy_tier)
        started = time.time()
        applog.info("generation", "Generate: '%s - %s' (quality %s, separator %s%s%s)", artist, title,
                    config.tier.label, separator_selection, ", forced re-generation" if force_refresh else "",
                    ", force romanisation" if force_romanization else "")
        selection = normalize_selection(separator_selection)
        song_dir = self.output_dir / get_folder_name(artist, title)

        canonical = self._canonical_for(artist, title, duration, extract_video_id(url))
        studio_duration = canonical.duration if canonical is not None and canonical.duration else duration

        # Bug A: a karaoke upload picked directly from search is still a karaoke upload.
        if not is_existing_karaoke and self._title_says_karaoke(artist, title):
            logging.info(f"'{artist} - {title}' looks like a karaoke/instrumental upload; treating it as one.")
            is_existing_karaoke = True

        artifact_dir, cache_key = self._artifact_dir(artist, title, selection, is_existing_karaoke)
        vocal_path = artifact_dir / "vocal.wav"
        instrumental_path = artifact_dir / "instrumental.wav"
        yaml_lyrics_path = artifact_dir / "lyrics.lyricsfile.yaml"

        # Cache hit, unless a higher accuracy tier than the cached one was asked for.
        if artifact_dir.exists() and vocal_path.exists() and instrumental_path.exists():
            cached_tier = self._read_lyrics_tier(yaml_lyrics_path)
            if cached_tier >= config.tier and not force_refresh:
                applog.info("cache", "Cache HIT for '%s - %s' (built at %s): skipping download, separation and lyrics.",
                            artist, title, cached_tier.label)
                synced_lyrics, word_alignments, cached_source = [], [], None
                if yaml_lyrics_path.exists():
                    synced_lyrics, word_alignments, cached_source = self._read_lyrics_file(yaml_lyrics_path)
                else:
                    applog.warn("cache", "Cached song '%s - %s' has no lyrics file.", artist, title)
                return self._add_romanization({
                    "title": title, "artist": artist, "separator_selection": cache_key,
                    "tracks": {"vocal": str(vocal_path), "instrumental": str(instrumental_path)},
                    "lyrics": {"lyrics": synced_lyrics, "alignments": word_alignments, "source": cached_source},
                    "lyrics_file": str(yaml_lyrics_path),
                    "processing": {"accuracy_tier": int(cached_tier), "cached": True},
                }, force_romanization)
            reason = ("forced refresh" if force_refresh else
                      f"cached copy was built at a lower tier ({cached_tier.label} < {config.tier.label})")
            applog.info("cache", "Cache BYPASS for '%s - %s' (%s): re-running the lyrics step at '%s'.",
                        artist, title, reason, config.tier.label)
            data = self.refetch_lyrics(url, artist, title, selection, is_existing_karaoke, duration,
                                       spotify_token, accuracy_tier=config.tier, original_url=original_url,
                                       force_romanization=force_romanization)
            return {
                "title": title, "artist": artist, "separator_selection": cache_key,
                "tracks": {"vocal": str(vocal_path), "instrumental": str(instrumental_path)},
                "lyrics": {k: data[k] for k in ("lyrics", "alignments", "source")},
                "lyrics_file": str(yaml_lyrics_path), "processing": data["processing"],
            }
        applog.info("cache", "Cache MISS for '%s - %s': running the full pipeline (download, separation, lyrics).",
                    artist, title)

        if url.startswith("local://"):
            # a Library row without a stored source url: only the local copy can be used
            raise FileNotFoundError("The local files of this song are gone and its source link is unknown. "
                                    "Search for the song again to regenerate it.")

        # Fresh processing if not cached
        song_dir.mkdir(parents=True, exist_ok=True)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        raw_audio = self.downloader.download_audio(url)
        video_id = extract_video_id(url)
        notes: list[str] = []
        align_vocal, sync = None, None
        studio_stems = None            # (vocal, instrumental) of the studio recording, when used as playback

        # ---- Bug B: is this karaoke track usable for THIS song's lyric timing? ----
        if is_existing_karaoke:
            verdict = compare_durations(studio_duration, self._audio_duration(raw_audio),
                                        config.karaoke_max_duration_delta)
            logging.info(f"[karaoke] duration check: {verdict.note}")
            if not verdict.ok:
                notes.append(f"karaoke rejected: {verdict.note}")
                is_existing_karaoke = False
            elif config.verify_against_original:
                align_vocal, sync = self._verify_karaoke_against_original(
                    artist, title, selection, canonical, original_url, raw_audio)
                if sync is not None and not sync.ok:
                    notes.append("karaoke rejected: " + "; ".join(sync.notes))
                    is_existing_karaoke = False
                    studio_stems = self._prepare_reference(artist, title, selection, canonical, original_url)
                    align_vocal, sync = None, None

            if not is_existing_karaoke:
                # Fall back to the studio recording + stem separation, in the normal cache slot.
                artifact_dir, cache_key = self._artifact_dir(artist, title, selection, False)
                artifact_dir.mkdir(parents=True, exist_ok=True)
                vocal_path = artifact_dir / "vocal.wav"
                instrumental_path = artifact_dir / "instrumental.wav"
                yaml_lyrics_path = artifact_dir / "lyrics.lyricsfile.yaml"
                fallback_url = original_url or (canonical.url if canonical is not None else None)
                if fallback_url and fallback_url != url:
                    raw_audio = self.downloader.download_audio(fallback_url)
                    video_id = extract_video_id(fallback_url)
                else:
                    notes.append("no studio recording found; separating the uploaded track instead")

        separator_info = {
            "selection": "existing-karaoke" if is_existing_karaoke else selection,
            "source": "existing-karaoke" if is_existing_karaoke else "unknown",
            "label": "Existing Karaoke" if is_existing_karaoke else selection,
        }

        if is_existing_karaoke:
            # Bug A: no separation for a track that has no vocals to remove.
            logging.info(f"Karaoke track detected for '{artist} - {title}'. Skipping stem separation.")
            shutil.copy(raw_audio, instrumental_path)
            if not self._write_guide_vocals(align_vocal, sync, raw_audio, vocal_path):
                try:
                    data, sr = sf.read(raw_audio)
                    sf.write(vocal_path, np.zeros_like(data), sr)
                except Exception as e:
                    logging.warning(f"Could not write silent vocal WAV: {e}")
                    shutil.copy(raw_audio, vocal_path)
        elif studio_stems is not None:
            shutil.copy(studio_stems[0], vocal_path)
            shutil.copy(studio_stems[1], instrumental_path)
            separator_info["source"] = "reference"
        else:
            with gpu_gate.slot():
                separator_info = self.get_separator().separate_vocals(
                    raw_audio, str(vocal_path), str(instrumental_path), selection=selection)
            # Safety net for sources whose title gave nothing away: a "vocal" stem
            # with no singing means the upload was already an instrumental.
            if self._vocal_stem_is_empty(vocal_path, raw_audio):
                logging.info("Separated vocal stem is empty: the source was already an instrumental; "
                             "keeping the original audio as the backing track.")
                shutil.copy(raw_audio, instrumental_path)
                separator_info = {"selection": "existing-karaoke", "source": "existing-karaoke",
                                  "label": "Existing Karaoke"}
                is_existing_karaoke = True

        # ---- Lyrics: all providers in parallel; word-synced results win ----
        synced_lyrics, word_alignments, lyrics_source, info = self._acquire_lyrics(
            artist=artist, title=title, duration=studio_duration, video_id=video_id,
            vocal_path=vocal_path, is_existing_karaoke=is_existing_karaoke,
            spotify_token=spotify_token, config=config, canonical=canonical,
            align_vocal_path=align_vocal, sync=sync,
        )
        info["notes"] = notes + info["notes"]
        info["karaoke_rejected"] = info["karaoke_rejected"] or any("karaoke rejected" in n for n in notes)
        self._write_lyrics_file(
            yaml_lyrics_path, title, artist, separator_info, lyrics_source,
            synced_lyrics, word_alignments, tier=config.tier, source_url=url,
        )
        applog.info("generation", "Finished '%s - %s' in %.1fs (%d lyric line(s) from %s).", artist, title,
                    time.time() - started, len(synced_lyrics), lyrics_source or "no source")

        return self._add_romanization({
            "title": title,
            "artist": artist,
            "separator_selection": separator_info["selection"],
            "separator_source": separator_info["source"],
            "separator_label": separator_info["label"],
            "tracks": {"vocal": str(vocal_path), "instrumental": str(instrumental_path)},
            "lyrics": {
                "lyrics": synced_lyrics,
                "alignments": word_alignments,
                "source": lyrics_source,
            },
            "lyrics_file": str(yaml_lyrics_path),
            "processing": self._processing_payload(config, canonical, info),
        }, force_romanization)


PIPELINE = None
_PIPELINE_LOCK = threading.Lock()  # threading is already imported

def get_pipeline():
    global PIPELINE
    if PIPELINE is None:
        with _PIPELINE_LOCK:
            if PIPELINE is None:
                PIPELINE = GlobalPipeline()
    return PIPELINE


class IntegratedRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def _set_headers(self, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_OPTIONS(self):
        # No cross-origin access is offered: the UI is served by this same server.
        self._set_headers(403 if self._foreign_origin() else 204)

    def _foreign_origin(self) -> bool:
        """True when a web page from another site is calling the local API. The server only
        listens on 127.0.0.1, but any website open in the user's browser can still send requests
        to it; without this check (and with the old `Access-Control-Allow-Origin: *`) such a page
        could start installs, delete songs or read files."""
        origin = self.headers.get("Origin")
        if not origin:
            return False                     # same-origin GETs, the embedded webview, curl
        host = self.headers.get("Host", "")
        return origin.rstrip("/") not in (f"http://{host}", f"https://{host}")

    def _reject_foreign(self) -> bool:
        if not self.path.startswith("/api/"):
            return False
        if self._foreign_origin() or self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._send_json({"error": "Cross-origin requests are not allowed."}, 403)
            return True
        return False

    # -- small JSON helpers used by the newer endpoints ------------------------
    def _send_json(self, payload, status=200):
        self._set_headers(status)
        self.wfile.write(json.dumps(payload).encode())

    def _json_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}
        except (ValueError, TypeError):
            return {}
        return body if isinstance(body, dict) else {}

    def _handle_library_error(self, exc):
        self._send_json({"error": str(exc)}, getattr(exc, "status", 500))

    def _handle_extra_get(self, parsed, params) -> bool:
        """Logs, library and UI-settings endpoints. Returns True when the path was handled."""
        path = parsed.path
        if path == "/api/logs":
            try:
                since = int(params.get("since", ["0"])[0] or 0)
                limit = int(params.get("limit", ["500"])[0] or 500)
            except ValueError:
                since, limit = 0, 500
            buf = applog.BUFFER
            self._send_json({
                "entries": buf.entries(since, params.get("level", ["DEBUG"])[0], params.get("cat", [None])[0],
                                       max(1, min(limit, 2000))),
                "last_id": buf.last_id(), "epoch": buf.epoch, "counts": buf.counts(),
                "verbose": applog.is_verbose(), "levels": list(applog.LEVELS),
                "categories": list(applog.CATEGORIES),
            })
        elif path == "/api/logs/export":
            text = applog.BUFFER.export_text(params.get("level", ["DEBUG"])[0], params.get("cat", [None])[0])
            data = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="ytkaraoke-program-log.txt"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/library":
            try:
                self._send_json({"songs": library.scan(GENERATED_DIR)})
            except Exception as e:                                       # noqa: BLE001
                applog.error("library", "Library scan failed: %s", e)
                self._send_json({"error": str(e)}, 500)
        elif path == "/api/library/load":
            try:
                entry_id = params.get("id", [""])[0]
                if not entry_id and params.get("artist") and params.get("title"):
                    entry_id = get_folder_name(params["artist"][0], params["title"][0])   # default separation
                data = library.load_entry(GENERATED_DIR, entry_id)
                applog.info("library", "Loaded local song '%s'", data["entry"]["id"])
                self._add_rom_to_loaded(data)
                self._send_json(data)
            except library.LibraryError as e:
                applog.warn("library", "Could not load local song: %s", e)
                self._handle_library_error(e)
            except Exception as e:                                       # noqa: BLE001
                applog.error("library", "Loading a local song failed: %s", e)
                self._send_json({"error": str(e)}, 500)
        elif path == "/api/ui-settings":
            self._send_json({"settings": ui_settings.load(), "stored": ui_settings.is_stored(),
                             "romanization": romanization_status()})
        else:
            return False
        return True

    @staticmethod
    def _add_rom_to_loaded(data: dict) -> None:
        GlobalPipeline._add_romanization(data)

    def _handle_extra_post(self, path) -> bool:
        if path == "/api/logs":
            # client-side events (playback / fetch) so they show up beside the server's own
            body = self._json_body()
            level = applog.normalize_level(body.get("level"))
            if level == "DEBUG" and not applog.is_verbose():
                self._send_json({"ok": True, "dropped": True})
                return True
            applog.event(level, applog.normalize_category(body.get("cat") or "playback"),
                         str(body.get("msg", ""))[:1000])
            self._send_json({"ok": True})
        elif path == "/api/logs/clear":
            n = applog.BUFFER.clear()
            applog.info("app", "Program log cleared (%d entr%s).", n, "y" if n == 1 else "ies")
            self._send_json({"ok": True, "cleared": n, "epoch": applog.BUFFER.epoch})
        elif path == "/api/logs/verbose":
            on = bool(self._json_body().get("on"))
            applog.set_verbose(on)
            applog.info("app", "Verbose (DEBUG) logging %s.", "enabled" if on else "disabled")
            self._send_json({"ok": True, "verbose": applog.is_verbose()})
        elif path == "/api/cleanup":
            res = JOBS.cleaner.run(reason="manual", min_age_s=0) if not JOBS.active_labels() else None
            if res is None:
                applog.info("cleanup", "Manual cleanup skipped: a generation is running.")
                self._send_json({"ok": False, "error": "A generation is running; try again when it finishes."}, 409)
            else:
                self._send_json({"ok": not res.errors, **res.to_dict()})
        elif path == "/api/library/delete":
            body = self._json_body()
            try:
                entry_id = str(body.get("id", ""))
                info = library.get_entry(GENERATED_DIR, entry_id)                # validates the id first
                if JOBS.is_busy_with(f"{info['artist']} - {info['title']}"):
                    self._send_json({"error": "This song is being generated right now."}, 409)
                else:
                    self._send_json({"ok": True, **library.delete_entry(GENERATED_DIR, entry_id)})
            except library.LibraryError as e:
                self._handle_library_error(e)
            except OSError as e:
                applog.error("library", "Could not delete local song: %s", e)
                self._send_json({"error": f"Could not delete (file in use?): {e}"}, 500)
        elif path == "/api/ui-settings":
            body = self._json_body()
            patch = body.get("settings") if isinstance(body.get("settings"), dict) else body
            self._send_json({"settings": ui_settings.update(patch)})
        elif path == "/api/romanize":
            words = self._json_body().get("words")
            words = [w for w in words if isinstance(w, str)][:5000] if isinstance(words, list) else []
            self._send_json({"map": romanize_words(words), **romanization_status()})
        else:
            return False
        return True

    def _send_audio_file(self, file_path: Path):
        """Serve WAV audio with finite metadata and byte-range support.

        Media elements rely on Content-Length / Range for stable duration
        discovery and responsive seeking. The old endpoint streamed the entire
        file without those headers, which could leave the browser reporting an
        infinite duration until the track reached EOF.
        """
        file_size = file_path.stat().st_size
        range_header = self.headers.get("Range")

        start = 0
        end = file_size - 1
        status = 200

        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
            if match:
                start_text, end_text = match.groups()

                if start_text:
                    start = int(start_text)
                elif end_text:
                    suffix_length = int(end_text)
                    start = max(0, file_size - suffix_length)

                if end_text:
                    end = min(file_size - 1, int(end_text))

                if start > end or start >= file_size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return

                status = 206

        content_length = end - start + 1
        if start == 0:
            applog.debug("fetch", "Audio stream: %s (%.1f MB)", file_path.parent.name + "/" + file_path.name,
                         file_size / 1e6)

        self.send_response(status)
        self.send_header("Content-Type", AUDIO_TYPES.get(file_path.suffix.lower(), "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))

        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")

        self.end_headers()

        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = content_length
            while remaining > 0:
                chunk = f.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self):
        if self._reject_foreign():
            return
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/api/search":
            query = params.get("q", [""])[0]
            mode = params.get("mode", ["top"])[0]
            if mode not in ("top", "title", "artist"):
                mode = "top"
            try:
                page = max(0, min(50, int(params.get("page", ["0"])[0] or 0)))
            except ValueError:
                page = 0
            if not query:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Missing query parameter 'q'"}).encode())
                return

            try:
                pipeline = get_pipeline()
                if mode == "artist":
                    # Artist Search: either auto-resolves straight to a song
                    # list, or returns candidates for the UI to disambiguate.
                    payload = pipeline.search_by_artist(query)
                else:
                    # Top / Title Search: a ranked track list, fast -- no
                    # inline karaoke-availability network calls (see
                    # EAGER_ENRICH_LIMIT / /api/karaoke-check).
                    payload = pipeline.search_tracks(query, mode, page)
                self._set_headers(200)
                self.wfile.write(json.dumps(payload).encode())
            except Exception as e:
                logging.error(f"Search error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())

        elif parsed.path == "/api/karaoke-check":
            # Progressive enrichment: the frontend calls this per visible row
            # right after rendering search results, instead of /api/search
            # itself blocking on every row's karaoke lookup before the user
            # sees anything.
            artist = params.get("artist", [""])[0]
            title = params.get("title", [""])[0]
            if not artist or not title:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Missing 'artist' or 'title'"}).encode())
                return
            try:
                pipeline = get_pipeline()
                try:
                    duration = float(params.get("duration", [""])[0])
                except ValueError:
                    duration = None
                tier = params.get("tier", [None])[0]
                self._set_headers(200)
                self.wfile.write(json.dumps(pipeline.check_karaoke(artist, title, duration, tier)).encode())
            except Exception as e:
                logging.error(f"Karaoke check error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())

        elif parsed.path == "/api/artist-songs":
            # Step 2 of Artist Search: the user picked one candidate from the
            # disambiguation list returned by /api/search?mode=artist.
            channel_id = params.get("channel_id", [""])[0]
            if not channel_id:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Missing 'channel_id'"}).encode())
                return
            try:
                pipeline = get_pipeline()
                self._set_headers(200)
                try:
                    page = max(0, int(params.get("page", ["0"])[0] or 0))
                except ValueError:
                    page = 0
                self.wfile.write(json.dumps(pipeline.artist_songs(channel_id, page)).encode())
            except Exception as e:
                logging.error(f"Artist songs error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())

        elif parsed.path == "/api/ping":
            global LAST_PING
            LAST_PING = time.time()
            self._set_headers(200)
            self.wfile.write(b'{"ok": true}')

        elif parsed.path == "/api/settings":
            self._set_headers(200)
            self.wfile.write(json.dumps(user_settings.payload()).encode())

        elif parsed.path == "/api/setup/status":
            try:
                self._set_headers(200)
                self.wfile.write(json.dumps(setup_status()).encode())
            except Exception as e:
                logging.error(f"Setup status error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())

        elif parsed.path == "/api/separators":
            try:
                pipeline = get_pipeline()
                self._set_headers(200)
                self.wfile.write(json.dumps(pipeline.get_separator_options()).encode())
            except Exception as e:
                logging.error(f"Separator options error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())

        elif self._handle_extra_get(parsed, params):
            pass

        elif parsed.path == "/api/audio":
            file_path = _safe_audio_path(params.get("path", [""])[0])
            if file_path is not None:
                try:
                    self._send_audio_file(file_path)
                except (BrokenPipeError, ConnectionResetError):
                    # Browser cancelled/replaced a range request while seeking.
                    pass
                except Exception as e:
                    logging.error(f"Audio streaming error: {e}")
            else:
                self._set_headers(404)
                self.wfile.write(json.dumps({"error": "Audio file not found"}).encode())
        else:
            super().do_GET()

    def do_POST(self):
        if self._reject_foreign():
            return
        if self._handle_extra_post(urlparse(self.path).path):
            return

        if self.path == "/api/settings":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}
            changed = user_settings.update(body)
            if "transcription_model" in changed and PIPELINE is not None:
                PIPELINE.reload_aligner()
            self._set_headers(200)
            self.wfile.write(json.dumps({"changed": changed, **user_settings.payload()}).encode())
            return

        if self.path.startswith("/api/setup/") or self.path.startswith("/api/spotify/"):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}
            try:
                payload = handle_setup_action(self.path, body)
                self._set_headers(200 if payload.get("ok", True) else 409)
                self.wfile.write(json.dumps(payload).encode())
            except Exception as e:
                logging.error(f"Setup action error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())
            return

        if self.path == "/api/process":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}

            url = body.get("url")
            artist = body.get("artist", "Unknown Artist")
            title = body.get("title", "Unknown Track")
            # New API name; `tier` remains accepted for older frontends.
            separator_selection = body.get("separator_selection") or body.get("tier", "local:primary")
            is_existing_karaoke = body.get("is_existing_karaoke", False)
            # Populated once the user pastes their sp_dc cookie into Settings ->
            # "Spotify login" in the UI. Left unset, the Spotify providers is
            # simply skipped in the fallback chain (see SpotifyProvider.is_available).
            spotify_token = body.get("spotify_sp_dc")
            duration = body.get("duration_seconds")
            accuracy_tier = body.get("accuracy_tier")
            # The studio track's own URL; the frontend replaces `url` with the
            # karaoke upload, but Maximum Accuracy needs the original to verify against.
            original_url = body.get("original_url")

            if not url:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Missing URL"}).encode())
                return

            try:
                pipeline = get_pipeline()
                with JOBS.job(f"{artist} - {title}"):      # _raw_temp is cleaned when the last job ends
                    data = pipeline.process_url(
                        url,
                        artist,
                        title,
                        separator_selection=separator_selection,
                        is_existing_karaoke=is_existing_karaoke,
                        spotify_token=spotify_token,
                        duration=duration,
                        accuracy_tier=accuracy_tier,
                        original_url=original_url,
                        force_romanization=bool(body.get("force_romanization", False)),
                        force_refresh=bool(body.get("force_refresh", False)),
                    )
                self._set_headers(200)
                self.wfile.write(json.dumps(data).encode())
            except Exception as e:
                logging.error(f"Processing error for '{artist} - {title}': {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        elif self.path == "/api/refetch-lyrics":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}
            try:
                pipeline = get_pipeline()
                label = f"{body.get('artist', 'Unknown Artist')} - {body.get('title', 'Unknown Track')}"
                applog.info("lyrics", "Refetch lyrics requested: '%s' (provider: %s)", label,
                            body.get("provider") or "auto")
                with JOBS.job(label):                       # a refetch can download the studio reference
                    data = pipeline.refetch_lyrics(
                        body.get("url"),
                        body.get("artist", "Unknown Artist"),
                        body.get("title", "Unknown Track"),
                        separator_selection=body.get("separator_selection") or "local:primary",
                        is_existing_karaoke=bool(body.get("is_existing_karaoke", False)),
                        duration=body.get("duration_seconds"),
                        spotify_token=body.get("spotify_sp_dc"),
                        accuracy_tier=body.get("accuracy_tier"),
                        original_url=body.get("original_url"),
                        provider=body.get("provider"),
                        force_romanization=bool(body.get("force_romanization", False)),
                    )
                self._set_headers(200)
                self.wfile.write(json.dumps(data).encode())
            except LyricsNotFound as e:
                self._set_headers(422)
                self.wfile.write(json.dumps({"error": str(e), "attempts": e.attempts}).encode())
            except Exception as e:
                logging.error(f"Lyrics refetch error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        else:
            self._set_headers(404)


# ---- Setup dialog backend --------------------------------------------------------
_repair = {"state": "idle", "fraction": 0.0, "message": "", "error": ""}


def _run_repair():
    def report(f, m):
        _repair.update(fraction=f, message=m)
    try:
        setup_core.CoreSetup(python=sys.executable, report=report,
                             log=lambda l: logging.info(f"[setup] {l}")).ensure_all()
        _repair.update(state="done", fraction=1.0, message="Alles bereit.", error="")
    except Exception as e:
        _repair.update(state="failed", error=str(e), message="Fehlgeschlagen")


def _open_folder(folder: Path) -> bool:
    """Show a folder in the system file manager."""
    import subprocess
    try:
        folder.mkdir(exist_ok=True)
        if os.name == "nt":
            os.startfile(str(folder))                                   # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
        return True
    except Exception as e:
        logging.error(f"Could not open {folder}: {e}")
        return False


def setup_status() -> dict:
    return {
        "core": setup_core.CoreSetup(python=sys.executable).status(),
        "system": setup_core.system_info(),
        "repair": dict(_repair),
        "components": get_component_manager().status(),
        "spotify": spotify_login.status(),
    }


def handle_setup_action(path: str, body: dict) -> dict:
    manager = get_component_manager()
    if path == "/api/setup/install":
        return {"ok": manager.install(str(body.get("id", "")))}
    if path == "/api/setup/remove":
        return {"ok": manager.remove(str(body.get("id", "")))}
    if path == "/api/setup/repair":
        if _repair["state"] == "running":
            return {"ok": False}
        _repair.update(state="running", fraction=0.0, message="Starte ...", error="")
        threading.Thread(target=_run_repair, daemon=True, name="repair").start()
        return {"ok": True}
    if path == "/api/setup/open-logs":
        return {"ok": _open_folder(PROJECT_ROOT / "logs")}
    if path == "/api/spotify/connect":
        threading.Thread(target=spotify_login.connect, daemon=True, name="spotify-login").start()
        return {"ok": True}
    if path == "/api/spotify/disconnect":
        spotify_login.disconnect()
        return {"ok": True}
    if path == "/api/spotify/manual":
        spotify_login.save_cookie(str(body.get("sp_dc", "")))
        return {"ok": True}
    return {"ok": False, "error": "unknown action"}


def _ctranslate2_cuda() -> bool:
    """faster-whisper (CTranslate2) can only use NVIDIA CUDA. Torch alone is not proof: a ROCm build of
    torch also answers cuda.is_available() == True, and CTranslate2 would then crash."""
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


LAST_PING = 0.0
PREFERRED_PORT = 8000


def bind_server(first_port: int = PREFERRED_PORT, tries: int = 20):
    """Bind the local HTTP server on the first free port, so a second copy or any other program
    on port 8000 can never stop the app from starting. Returns (server, port)."""
    last = None
    for port in range(first_port, first_port + tries):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", port), IntegratedRequestHandler)
            httpd.daemon_threads = True  # don't block process exit on a stuck request
            return httpd, port
        except OSError as e:
            last = e
    raise RuntimeError(f"No free local port between {first_port} and {first_port + tries - 1}: {last}")


def run_in_browser(url: str, idle_exit_s: int = 90) -> None:
    """Fallback when no native window is possible (no WebView2 / GTK / Qt): open the default browser
    and keep running until the page stops sending its heartbeat."""
    logging.warning("Native window unavailable, opening %s in the browser", url)
    webbrowser.open(url)
    started = time.time()
    while True:
        time.sleep(5)
        if LAST_PING and time.time() - LAST_PING > idle_exit_s:
            logging.info("Browser tab closed; exiting.")
            return
        if not LAST_PING and time.time() - started > 600:
            logging.info("No browser connected; exiting.")
            return


if __name__ == "__main__":
    applog.info("app", "YTKaraoke Unlimited starting (log level INFO; python %s)", sys.version.split()[0])
    RAW_CLEANER.run(reason="startup", min_age_s=STARTUP_CLEAN_MIN_AGE_S)
    httpd, port = bind_server()
    url = f"http://127.0.0.1:{port}/"
    logging.info(f"Background Server running at {url}")
    threading.Thread(target=httpd.serve_forever, daemon=True, name="http").start()

    try:
        webview.create_window(
            title="YTKaraoke Unlimited",
            url=url,
            width=1280,
            height=720,
            resizable=True
        )
        webview.start()
    except Exception:
        logging.exception("webview failed")
        run_in_browser(url)
