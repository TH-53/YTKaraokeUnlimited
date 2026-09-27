import os
from pathlib import Path
import yt_dlp
from .sanitizer import parse_artist_and_title, get_dedup_key, get_folder_name
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS_DIR = PROJECT_ROOT / "bin" / "tools"
CONTENT_DIR = PROJECT_ROOT / "content" / "generated"

class AudioDownloader:
    def __init__(self, output_dir: Path = CONTENT_DIR):
        self.output_dir = Path(output_dir)
        self.raw_dir = self.output_dir / "_raw_temp"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.ffmpeg_path = str(TOOLS_DIR / "ffmpeg.exe") if (TOOLS_DIR / "ffmpeg.exe").exists() else None

    def _is_local_generated(self, artist: str, title: str) -> bool:
        song_folder = get_folder_name(artist, title)
        song_dir = self.output_dir / song_folder
        vocal_file = song_dir / "vocal.wav"
        inst_file = song_dir / "instrumental.wav"
        return vocal_file.exists() and inst_file.exists()

    def _find_yt_karaoke_version(self, artist: str, title: str) -> str | None:
        query = f"ytsearch1:{artist} {title} karaoke instrumental"
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': True,
            'skip_download': True
        }
        if self.ffmpeg_path:
            ydl_opts['ffmpeg_location'] = str(TOOLS_DIR)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(query, download=False)
                entries = info.get('entries', []) if info else []
                if entries:
                    entry = entries[0]
                    k_title = entry.get('title', '').lower()
                    if any(k in k_title for k in ['karaoke', 'instrumental', 'sing along']):
                        return f"https://www.youtube.com/watch?v={entry.get('id')}"
        except Exception:
            pass
        return None

    def search_youtube_music(self, query: str, limit: int = 8) -> list:
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': True,
            'skip_download': True
        }
        if self.ffmpeg_path:
            ydl_opts['ffmpeg_location'] = str(TOOLS_DIR)

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
            raw_entries = info.get('entries', []) if info else []

        seen_keys = set()
        results = []

        for entry in raw_entries:
            if not entry:
                continue

            raw_title = entry.get('title', '')
            channel = entry.get('uploader') or entry.get('channel') or ''
            artist, title = parse_artist_and_title(raw_title, channel)

            dedup_key = get_dedup_key(artist, title)
            if dedup_key in seen_keys or not title:
                continue
            seen_keys.add(dedup_key)

            is_generated = self._is_local_generated(artist, title)
            karaoke_url = None if is_generated else self._find_yt_karaoke_version(artist, title)

            action_type = "play" if (is_generated or karaoke_url) else "generate"
            final_url = karaoke_url if karaoke_url else f"https://www.youtube.com/watch?v={entry.get('id')}"

            duration_sec = entry.get('duration', 0) or 0
            mins = int(duration_sec // 60)
            secs = int(duration_sec % 60)

            results.append({
                'id': entry.get('id'),
                'url': final_url,
                'title': title,
                'artist': artist,
                'duration': f"{mins}:{secs:02d}",
                'thumbnail': entry.get('thumbnails', [{}])[-1].get('url', '') if entry.get('thumbnails') else '',
                'action': action_type,
                'is_generated': is_generated,
                'is_existing_karaoke': bool(karaoke_url)
            })

        return results

    def download_audio(self, query_or_url: str) -> str:
        out_template = os.path.join(self.raw_dir, '%(id)s.%(ext)s')
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': out_template,
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],
            'quiet': True,
            'no_warnings': True,
        }
        if self.ffmpeg_path:
            ydl_opts['ffmpeg_location'] = str(TOOLS_DIR)

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(query_or_url, download=True)
            if 'entries' in info and info['entries']:
                info = info['entries'][0]
            video_id = info['id']

        return os.path.join(self.raw_dir, f"{video_id}.wav")