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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from backend.downloader import AudioDownloader
from backend.sanitizer import get_folder_name
from backend.search import ArtistResolver, KaraokeResolver, TrackResolver, parse_search_query
from backend.search.models import ResolvedTrack
from backend.search.youtube import YouTubeSearcher
from backend.lyrics import LyricsPipeline
from backend.resource_manager import gpu_gate, sweeper, LazyResource, monitor as resource_monitor

GENERATED_DIR = PROJECT_ROOT / "content" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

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


def extract_video_id(url: str) -> str | None:
    """Best-effort YouTube video id extraction. SimpMusic and the YT-transcript
    providers are keyed by video id, not text search, so this matters even
    though the resolver already picked the URL for us."""
    if not url:
        return None
    match = _YT_ID_RE.search(url)
    return match.group(1) if match else None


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
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model_size = resource_monitor.recommended_whisper_model(device)
                logging.info(f"Initializing Whisper Aligner on device: {device} (model={model_size})")
                return WhisperAligner(model_size=model_size, device=device)

            self._aligner_resource = LazyResource("whisper-aligner", _build)
            sweeper.register(self._aligner_resource, idle_timeout=900)
        return self._aligner_resource.get()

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

    def search_tracks(self, query: str, mode: str) -> dict:
        request = parse_search_query(query, mode=mode)
        tracks = self.track_resolver.resolve(request, limit=10)

        def enrich(index, track):
            local = self.downloader._is_local_generated(track.artist, track.title)
            result = self._track_dict(track, local)
            # A handful of top results still get an eager check so the very
            # first row or two can show "Play" immediately without a visible
            # pop-in; everything else is left to the frontend's follow-up
            # /api/karaoke-check calls once results are on screen.
            if not local and index < EAGER_ENRICH_LIMIT:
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

        if EAGER_ENRICH_LIMIT > 0:
            with ThreadPoolExecutor(max_workers=resource_monitor.max_io_workers()) as pool:
                items = list(pool.map(lambda pair: enrich(*pair), enumerate(tracks)))
        else:
            items = [enrich(i, t) for i, t in enumerate(tracks)]
        return {"type": "tracks", "tracks": items}

    def check_karaoke(self, artist: str, title: str) -> dict:
        """Single-track, on-demand version of the enrichment /api/search used
        to do eagerly for every result. Called by the frontend per visible
        row after the initial (fast) search response is already rendered."""
        probe = ResolvedTrack(id="", url="", artist=artist, title=title, source="", confidence=1.0)
        karaoke = self.karaoke_resolver.resolve(probe)
        return {
            "found": bool(karaoke),
            "url": karaoke.url if karaoke else None,
            "kind": karaoke.kind if karaoke else None,
            "confidence": round(karaoke.confidence, 3) if karaoke else 0.0,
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

    def artist_songs(self, channel_id: str) -> dict:
        """Song list for a channel id the user explicitly picked from the
        Artist Search disambiguation step."""
        return self._artist_songs_payload(channel_id, "", "")

    def _artist_songs_payload(self, channel_id: str, name: str, thumbnail: str) -> dict:
        tracks = self.artist_resolver.songs_for_artist(channel_id)
        return {
            "type": "songs",
            "artist": {"id": channel_id, "name": name, "thumbnail": thumbnail},
            "tracks": [
                self._track_dict(t, self.downloader._is_local_generated(t.artist, t.title))
                for t in tracks
            ],
        }

    def process_url(self, url: str, artist: str, title: str, separator_selection: str = "local:primary",
                     is_existing_karaoke: bool = False, spotify_token: str | None = None,
                     duration: float | None = None) -> dict:
        from backend.separator import LOCAL_PRIMARY_SELECTION, normalize_selection

        selection = normalize_selection(separator_selection)
        folder_name = get_folder_name(artist, title)
        song_dir = self.output_dir / folder_name

        # The original bundled-primary cache layout is preserved for backward
        # compatibility. Downloaded/alternative separators receive their own
        # subdirectory so selecting another model never returns the wrong stem.
        if is_existing_karaoke:
            artifact_dir = song_dir / "separations" / "existing-karaoke"
            cache_key = "existing-karaoke"
        elif selection == LOCAL_PRIMARY_SELECTION:
            artifact_dir = song_dir
            cache_key = selection
        else:
            safe_selection = re.sub(r"[^A-Za-z0-9_.-]+", "_", selection).strip("._-")
            artifact_dir = song_dir / "separations" / (safe_selection or "separator")
            cache_key = selection

        vocal_path = artifact_dir / "vocal.wav"
        instrumental_path = artifact_dir / "instrumental.wav"
        yaml_lyrics_path = artifact_dir / "lyrics.lyricsfile.yaml"

        # Check if this exact separator choice has already been generated.
        if artifact_dir.exists() and vocal_path.exists() and instrumental_path.exists():
            logging.info(f"Local track cache hit for: '{artist} - {title}'. Skipping processing pipeline.")
            synced_lyrics = []
            word_alignments = []

            if yaml_lyrics_path.exists():
                try:
                    with open(yaml_lyrics_path, "r", encoding="utf-8") as f:
                        content = f.read()
                    if "lyrics:" in content:
                        parts = content.split("lyrics:")
                        after_lyrics = parts[1]
                        if "alignments:" in after_lyrics:
                            lyrics_part, align_part = after_lyrics.split("alignments:")
                            synced_lyrics = json.loads(lyrics_part.strip())
                            word_alignments = json.loads(align_part.strip())
                        else:
                            synced_lyrics = json.loads(after_lyrics.strip())
                except Exception as e:
                    logging.warning(f"Could not read existing lyrics file: {e}")

            return {
                "title": title,
                "artist": artist,
                "separator_selection": cache_key,
                "tracks": {
                    "vocal": str(vocal_path),
                    "instrumental": str(instrumental_path)
                },
                "lyrics": {
                    "lyrics": synced_lyrics,
                    "alignments": word_alignments
                },
                "lyrics_file": str(yaml_lyrics_path)
            }

        # Fresh processing if not cached
        song_dir.mkdir(parents=True, exist_ok=True)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        raw_audio = self.downloader.download_audio(url)
        video_id = extract_video_id(url)

        separator_info = {
            "selection": "existing-karaoke" if is_existing_karaoke else selection,
            "source": "existing-karaoke" if is_existing_karaoke else "unknown",
            "label": "Existing Karaoke" if is_existing_karaoke else selection,
        }

        # NOTE: this `else` used to be indented one level deeper, attached to
        # the try/except below instead of to `if is_existing_karaoke`. That
        # meant (a) whenever the trivial silent-vocal write succeeded --
        # effectively always -- a pre-made karaoke video got put through full
        # stem separation anyway, overwriting the silent vocal.wav and the
        # freshly-copied instrumental.wav with the separator's own (much
        # noisier, since there's no real vocal to extract) output, directly
        # contradicting the "Skipping stem separation" log line right above
        # it; and (b) a NORMAL, non-karaoke song -- the default, by far most
        # common path -- never called stem separation at all, since that call
        # only existed inside the `if is_existing_karaoke:` block. That is
        # almost certainly a major contributor to "pipeline complexity flaws"
        # and inconsistent generation quality: restoring this as the actual
        # else-branch of `is_existing_karaoke` is what makes normal songs get
        # separated at all, and stops karaoke picks from being separated when
        # they explicitly shouldn't be.
        if is_existing_karaoke:
            logging.info(f"YouTube Karaoke track detected for '{artist} - {title}'. Skipping stem separation.")
            shutil.copy(raw_audio, instrumental_path)
            try:
                data, sr = sf.read(raw_audio)
                silent_data = np.zeros_like(data)
                sf.write(vocal_path, silent_data, sr)
            except Exception as e:
                logging.warning(f"Could not write silent vocal WAV: {e}")
                shutil.copy(raw_audio, vocal_path)
        else:
            separator = self.get_separator()
            with gpu_gate.slot():
                separator_info = separator.separate_vocals(
                    raw_audio, str(vocal_path), str(instrumental_path),
                    selection=selection,
                )

        # --- Lyrics: LRCLIB -> SimpMusic -> BetterLyric -> KuGou -> Spotify -> YT transcript ---
        lyrics_result = self.lyrics_pipeline.fetch(
            artist=artist, title=title, duration=duration,
            video_id=video_id, spotify_token=spotify_token,
        )

        lyrics_source = None
        lines = []

        if lyrics_result and lyrics_result.lines:
            lyrics_source = lyrics_result.source
            lines = lyrics_result.lines

            # Word-by-word alignment: skip entirely for pre-existing karaoke
            # tracks (the "vocal" stem there is silence, nothing to align
            # against). Otherwise run the forced-align -> whisper-text-align
            # cascade against the isolated vocal stem.
            if not is_existing_karaoke:
                with gpu_gate.slot():
                    lines = self.lyrics_aligner.align(
                        str(vocal_path), lines,
                        whisper_aligner_factory=lambda: self.aligner,
                    )
        elif not is_existing_karaoke:
            # Tier 3, last resort: nothing in the whole fallback chain found
            # this song's lyrics. Free-transcribe the isolated vocal stem.
            logging.warning(f"No lyrics found anywhere for '{artist} - {title}'; "
                             f"falling back to full Whisper transcription.")
            try:
                with gpu_gate.slot():
                    lines = self.aligner.transcribe_as_lines(str(vocal_path))
                lyrics_source = "whisper_fallback"
            except Exception as e:
                logging.warning(f"Whisper fallback transcription failed or was skipped: {e}")

        synced_lyrics = [
            {
                "time": line.start,
                "text": line.text,
                "words": [{"word": w.text, "start": w.start, "end": w.end} for w in line.words],
            }
            for line in lines
        ]
        # Flat word list kept for backward compatibility with older frontend
        # builds / cached files that only understand a top-level `alignments`
        # array; the new frontend prefers each line's own embedded `words`.
        word_alignments = [
            {"word": w.text, "start": w.start, "end": w.end, "confidence": w.confidence}
            for line in lines for w in line.words
        ]

        yaml_content = (
            f"title: \"{title}\"\n"
            f"artist: \"{artist}\"\n"
            f"separator_selection: \"{separator_info['selection']}\"\n"
            f"separator_source: \"{separator_info['source']}\"\n"
            f"separator_label: \"{separator_info['label']}\"\n"
            f"lyrics_source: \"{lyrics_source or 'none'}\"\n"
            f"lyrics:\n" + json.dumps(synced_lyrics, indent=2) + "\n"
            f"alignments:\n" + json.dumps(word_alignments, indent=2)
        )
        with open(yaml_lyrics_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)

        return {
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
            "lyrics_file": str(yaml_lyrics_path)
        }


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
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(200)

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
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    return

                status = 206

        content_length = end - start + 1

        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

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
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/api/search":
            query = params.get("q", [""])[0]
            mode = params.get("mode", ["top"])[0]
            if mode not in ("top", "title", "artist"):
                mode = "top"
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
                    payload = pipeline.search_tracks(query, mode)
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
                self._set_headers(200)
                self.wfile.write(json.dumps(pipeline.check_karaoke(artist, title)).encode())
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
                self.wfile.write(json.dumps(pipeline.artist_songs(channel_id)).encode())
            except Exception as e:
                logging.error(f"Artist songs error: {e}")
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

        elif parsed.path == "/api/audio":
            file_path_param = params.get("path", [""])[0]
            file_path = Path(unquote(file_path_param))
            if file_path.exists() and file_path.is_file():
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

            if not url:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Missing URL"}).encode())
                return

            try:
                pipeline = get_pipeline()
                data = pipeline.process_url(
                    url,
                    artist,
                    title,
                    separator_selection=separator_selection,
                    is_existing_karaoke=is_existing_karaoke,
                    spotify_token=spotify_token,
                    duration=duration,
                )
                self._set_headers(200)
                self.wfile.write(json.dumps(data).encode())
            except Exception as e:
                logging.error(f"Processing error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        else:
            self._set_headers(404)


def start_server(port=8000):
    server_address = ("127.0.0.1", port)
    httpd = ThreadingHTTPServer(server_address, IntegratedRequestHandler)
    httpd.daemon_threads = True  # don't block process exit on a stuck request
    logging.info(f"Background Server running at http://127.0.0.1:{port}")
    httpd.serve_forever()


if __name__ == "__main__":
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    webview.create_window(
        title="YTKaraoke Unlimited",
        url="http://127.0.0.1:8000/",
        width=1280,
        height=720,
        resizable=True
    )

    webview.start()
