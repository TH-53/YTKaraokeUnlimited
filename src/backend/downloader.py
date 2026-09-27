import os
from pathlib import Path
import yt_dlp
from .sanitizer import get_folder_name

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS_DIR = PROJECT_ROOT / "bin" / "tools"
CONTENT_DIR = PROJECT_ROOT / "content" / "generated"


class AudioDownloader:
    """Download audio after the search pipeline has already selected a source."""

    def __init__(self, output_dir: Path = CONTENT_DIR):
        self.output_dir = Path(output_dir)
        self.raw_dir = self.output_dir / "_raw_temp"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.ffmpeg_path = str(TOOLS_DIR / "ffmpeg.exe") if (TOOLS_DIR / "ffmpeg.exe").exists() else None

    def _is_local_generated(self, artist: str, title: str) -> bool:
        song_dir = self.output_dir / get_folder_name(artist, title)
        return (song_dir / "vocal.wav").exists() and (song_dir / "instrumental.wav").exists()

    def download_audio(self, query_or_url: str) -> str:
        out_template = os.path.join(self.raw_dir, "%(id)s.%(ext)s")
        base_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }],
            "quiet": True,
            "no_warnings": True,
        }
        if self.ffmpeg_path:
            base_opts["ffmpeg_location"] = str(TOOLS_DIR)

        # Do not force the `tv` client. In current yt-dlp releases, YouTube can
        # downgrade that request to `tv_downgraded` and return
        # "The page needs to be reloaded" even for ordinary public videos.
        # Start with yt-dlp's current default client negotiation, then use an
        # anonymous fallback client if the first attempt cannot extract formats.
        client_attempts = [
            None,
            {"youtube": {"player_client": ["android_vr"]}},
            {"youtube": {"player_client": ["web_embedded"]}},
        ]

        errors: list[str] = []
        last_exc: Exception | None = None
        for extractor_args in client_attempts:
            ydl_opts = dict(base_opts)
            if extractor_args:
                ydl_opts["extractor_args"] = extractor_args
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(query_or_url, download=True)
                    if "entries" in info and info["entries"]:
                        info = info["entries"][0]
                    video_id = info["id"]
                return os.path.join(self.raw_dir, f"{video_id}.wav")
            except Exception as exc:
                last_exc = exc
                errors.append(str(exc))
                message = str(exc).casefold()
                # Fallback only for YouTube extraction failures that are plausibly
                # client-specific. Auth/private/geo errors should not be retried
                # three times with identical semantics.
                retryable = any(token in message for token in (
                    "page needs to be reloaded",
                    "no video formats found",
                    "requested format is not available",
                    "http error 403",
                    "forbidden",
                ))
                if not retryable:
                    raise

        message = errors[-1] if errors else str(last_exc or "unknown yt-dlp error")
        lower = message.casefold()
        if "page needs to be reloaded" in lower:
            raise RuntimeError(
                'YouTube rejected the selected extraction clients ("The page needs '
                'to be reloaded"). The app no longer forces the broken tv client and '
                "tried yt-dlp's default client plus anonymous fallbacks. If this still "
                "fails, the video/session likely needs a browser cookie or a current "
                "yt-dlp JavaScript runtime/PO-token setup. Original error: " + message
            ) from last_exc
        if "403" in lower or "forbidden" in lower:
            raise RuntimeError(
                "YouTube rejected the audio download with HTTP 403 after trying "
                "multiple yt-dlp clients. This video/session may require browser "
                "cookies or a PO-token provider. Original error: " + message
            ) from last_exc
        raise RuntimeError("yt-dlp could not download the source audio: " + message) from last_exc
