# Karaoke Program

This project is intended for private Karaoke entertainment only and only for Songs that you own.

## Search flow

```text
user query
  -> normalizer/parser
  -> YouTube Music catalog
  -> standard YouTube fallback
  -> candidate scoring + deduplication
  -> karaoke resolver
  -> URL + processing decision
  -> existing audio pipeline
```

### Backend modules

- `src/backend/search/normalizer.py`: Unicode, punctuation, token and fuzzy normalization.
- `src/backend/search/parser.py`: free-form query parsing into `SearchRequest`.
- `src/backend/search/scorer.py`: artist/title/source/karaoke scoring and penalties.
- `src/backend/search/ytmusic.py`: YouTube Music catalog lookup through `ytmusicapi`.
- `src/backend/search/youtube.py`: ordinary YouTube fallback and metadata extraction.
- `src/backend/search/track_resolver.py`: combines sources, ranks and deduplicates tracks.
- `src/backend/search/karaoke_resolver.py`: searches and ranks existing karaoke/instrumental candidates without downloading them.
- `src/backend/downloader.py`: now download-only.

## Install

Use Python 3.10+ and install `requirements.txt`. `ytmusicapi` is used without authentication for public catalog search. YouTube search/download continues to use `yt-dlp`.
Also download the recomended Separator Model(https://huggingface.co/Politrees/UVR_resources/blob/83719e1e624d07842f914d856722af6f463e88cb/models/MDXNet/Kim_Inst.onnx) and ffmpeg and put them into their appropriate files:

bin/models/Primary/mdx_net.onnx
bin/tools/ffmpeg.exe
bin/tools/ffprobe.exe
