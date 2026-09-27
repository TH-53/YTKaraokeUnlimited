import os
import sys

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import logging
import shutil
import threading
import webview
import numpy as np
import soundfile as sf
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs, urlparse, unquote

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from backend.downloader import AudioDownloader
from backend.sanitizer import get_folder_name

GENERATED_DIR = PROJECT_ROOT / "content" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

UI_DIR = SRC_DIR / "web" if (SRC_DIR / "web" / "index.html").exists() else SRC_DIR


class GlobalPipeline:
    def __init__(self):
        self.output_dir = GENERATED_DIR
        self.downloader = AudioDownloader(output_dir=self.output_dir)
        self._separators = {}
        self._aligner = None

    def get_separator(self, tier: str):
        tier_key = tier.lower()
        if tier_key not in self._separators:
            from backend.separator import StemSeparator
            self._separators[tier_key] = StemSeparator(tier=tier_key)
        return self._separators[tier_key]

    @property
    def aligner(self):
        if self._aligner is None:
            try:
                import torch
            except ImportError:
                raise ImportError(
                    "PyTorch is not installed. Please run: pip install torch torchaudio"
                )

            from backend.aligner import WhisperAligner
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logging.info(f"Initializing Whisper Aligner on device: {device}")
            self._aligner = WhisperAligner(model_size="small", device=device)
        return self._aligner

    def process_url(self, url: str, artist: str, title: str, tier: str = "primary", is_existing_karaoke: bool = False) -> dict:
        from backend.lyrics import LyricsService

        folder_name = get_folder_name(artist, title)
        song_dir = self.output_dir / folder_name
        vocal_path = song_dir / "vocal.wav"
        instrumental_path = song_dir / "instrumental.wav"
        yaml_lyrics_path = song_dir / "lyrics.lyricsfile.yaml"

        # Check if track is already generated locally
        if song_dir.exists() and vocal_path.exists() and instrumental_path.exists():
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
                "tier": tier,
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
        raw_audio = self.downloader.download_audio(url)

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
            separator = self.get_separator(tier)
            separator.separate_vocals(raw_audio, str(vocal_path), str(instrumental_path))

        lyrics_service = LyricsService()
        lyrics_data = lyrics_service.fetch_lyrics(track_name=title, artist_name=artist)
        synced_lyrics = (
            lyrics_service.parse_lrc(lyrics_data.get("syncedLyrics", ""))
            if lyrics_data.get("syncedLyrics")
            else []
        )

        word_alignments = []
        if not is_existing_karaoke:
            try:
                word_alignments = self.aligner.transcribe_with_timestamps(str(vocal_path))
            except Exception as e:
                logging.warning(f"Whisper alignment skipped or failed: {e}")

        # Save output structured YAML lyrics file
        yaml_content = (
            f"title: \"{title}\"\n"
            f"artist: \"{artist}\"\n"
            f"model_tier: \"{tier}\"\n"
            f"lyrics:\n" + json.dumps(synced_lyrics, indent=2) + "\n"
            f"alignments:\n" + json.dumps(word_alignments, indent=2)
        )
        with open(yaml_lyrics_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)

        return {
            "title": title,
            "artist": artist,
            "tier": tier,
            "tracks": {"vocal": str(vocal_path), "instrumental": str(instrumental_path)},
            "lyrics": {
                "lyrics": synced_lyrics,
                "alignments": word_alignments
            },
            "lyrics_file": str(yaml_lyrics_path)
        }


PIPELINE = None

def get_pipeline():
    global PIPELINE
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

    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/api/search":
            query = params.get("q", [""])[0]
            if not query:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Missing query parameter 'q'"}).encode())
                return

            try:
                pipeline = get_pipeline()
                results = pipeline.downloader.search_youtube_music(query, limit=20)
                self._set_headers(200)
                self.wfile.write(json.dumps(results).encode())
            except Exception as e:
                logging.error(f"Search error: {e}")
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": str(e)}).encode())

        elif parsed.path == "/api/audio":
            file_path_param = params.get("path", [""])[0]
            file_path = Path(unquote(file_path_param))
            if file_path.exists() and file_path.is_file():
                self._set_headers(200, content_type="audio/wav")
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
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
            tier = body.get("tier", "primary")
            is_existing_karaoke = body.get("is_existing_karaoke", False)

            if not url:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Missing URL"}).encode())
                return

            try:
                pipeline = get_pipeline()
                data = pipeline.process_url(url, artist, title, tier=tier, is_existing_karaoke=is_existing_karaoke)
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
    httpd = HTTPServer(server_address, IntegratedRequestHandler)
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