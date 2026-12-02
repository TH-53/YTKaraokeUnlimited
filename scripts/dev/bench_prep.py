"""Download + separate one song and fetch word-synced reference lyrics. usage: bench_prep.py <outdir> <artist> <title>"""
import sys, pickle, shutil
from pathlib import Path
sys.path.insert(0, "src")
out = Path(sys.argv[1]); artist, title = sys.argv[2], sys.argv[3]
slug = (artist + "_" + title).replace(" ", "_")
d = out / slug; d.mkdir(parents=True, exist_ok=True)
from backend.lyrics.providers.base import LyricsRequest
from backend.lyrics.providers.betterlyric import BetterLyricProvider
from backend.lyrics.providers.lyricsplus import LyricsPlusProvider
from backend.lyrics.providers.lrclib import LRCLibProvider
from backend.lyrics.providers.unison import UnisonProvider
from backend.lyrics.providers.netease import NetEaseProvider
from backend.lyrics.providers.kugou import KuGouProvider
from ytmusicapi import YTMusic
yt = YTMusic()
hits = yt.search(f"{artist} {title}", filter="songs", limit=3)
h = hits[0]; vid = h["videoId"]; dur = h.get("duration_seconds")
print("track:", h["title"], "-", h["artists"][0]["name"], vid, dur)
req = LyricsRequest(artist=artist, title=title, duration=dur, video_id=vid)
ref = None
for P in (BetterLyricProvider, LyricsPlusProvider, UnisonProvider, NetEaseProvider, KuGouProvider):
    try:
        r = P().fetch(req)
    except Exception as e:
        print(P.__name__, "error", e); continue
    print(P.__name__, "word_synced" if r and r.is_word_synced else ("lines" if r else "none"))
    if r and r.is_word_synced and ref is None:
        ref = r
if ref is None:
    sys.exit("no word-synced reference")
(d / "ref.pkl").write_bytes(pickle.dumps(ref.lines))
if not (d / "vocal.wav").exists():
    from backend.downloader import AudioDownloader
    raw = AudioDownloader(output_dir=d).download_audio(f"https://www.youtube.com/watch?v={vid}")
    from backend.separator import HybridStemSeparator
    HybridStemSeparator().separate_vocals(raw, str(d / "vocal.wav"), str(d / "instrumental.wav"), selection="local:primary")
print("ok", d)
