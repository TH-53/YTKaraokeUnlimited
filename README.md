# Karaoke Program — Search Pipeline Refactor

This project is the uploaded karaoke program refactored around a dedicated search/resolution pipeline. The existing audio separation, lyrics, queue, and web UI are preserved.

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

## Notes

The search layer does not download audio. `/api/search` returns a selected URL and flags such as `is_existing_karaoke`; `/api/process` continues to invoke the existing separation/lyrics pipeline.

The karaoke resolver uses heuristic confidence thresholds. A low-confidence karaoke candidate is ignored, allowing the normal original-track processing path to run instead.
