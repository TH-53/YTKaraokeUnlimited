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

## Install & start (nothing to install by hand)

1. **Download** the project from GitHub (*Code → Download ZIP*) and **extract the whole zip** (right-click → *Extract All*).
2. **Windows:** double-click **`run.bat`**.  **Linux / macOS:** run `bash run.sh` in the folder.

That is all. You do **not** need Python, pip, ffmpeg or any model beforehand. On the first start:

| Step | What happens | Size |
|---|---|---|
| 1 | A private **Python 3.11** is downloaded into `runtime/` (via the small tool `uv`; no installer, no admin rights, nothing outside this folder) | ~50 MB |
| 2 | A progress window installs every Python package into `.venv` (the CUDA build of PyTorch is chosen automatically when an NVIDIA GPU is found; otherwise the lighter CPU packages) | 2–4 GB |
| 3 | **ffmpeg** and the default **stem-separation model** are downloaded into `bin/` | ~200 MB |
| 4 | The app opens | |

Later starts skip all of this and open in about a second. Everything optional is installed later, with one click, under **Settings → Add-ons** (more Whisper models, SOFA alignment, extra separation models, ...).

Good to know:

- **Needs internet and ~8 GB free disk space** for the first start. The launcher checks both and tells you if something is missing; a failed download offers a *Retry* button and continues where it stopped.
- **Windows SmartScreen** may warn about `run.bat` because it came from the internet: *More info → Run anyway*. (Or: right-click the zip → *Properties → Unblock* before extracting.)
- If you start `run.bat` from *inside* the zip viewer it tells you to extract first.
- Do not move the folder after the first start (the environment remembers its location). If you must, delete `.venv` and start again; downloads are cached.
- An existing `venv/` or `.venv/` folder is reused, and already installed packages (e.g. your torch build) are never replaced.
- The app picks a free local port itself (8000 and up), so another program on port 8000 cannot stop it. If no native window can be opened (no WebView2 / GTK / Qt), it opens your browser instead and exits when you close the tab.
- **Something does not work?** `run-debug.bat` shows a console. Logs are in `logs/` (`setup.log`, `app.log`, `app-stderr.log`; also *Settings → Basics → Open log files*). Known problems get a plain-language hint: a missing *Visual C++ Runtime* or *WebView2* on Windows, a full disk, no internet, a firewall or proxy.
- On Linux/macOS a downloaded zip loses the executable bit, hence `bash run.sh`. Linux gets its window component (Qt) through pip as well, so no `apt install` is needed; ffmpeg comes from pip too.
- The setup texts follow your system language (German / English); set `YTK_LANG=en` or `de` to force one.

### Graphics cards (GPU acceleration)

The setup detects the graphics card (cached for a day in `config/gpu.json`) and installs the matching build. Settings → Basics shows what is really in use.

| Hardware | Stem separation (the heavy part) | Lyric alignment (MMS) | Whisper transcription |
|---|---|---|---|
| **NVIDIA** (Windows / Linux) | CUDA (`onnxruntime-gpu`) | CUDA | CUDA |
| **AMD Radeon / Intel Arc, Windows** | **DirectML** (`onnxruntime-directml`, any DirectX 12 GPU) | CPU (about 1 s per song, so no GPU needed) | CPU |
| AMD on Linux | CPU (no ready-made pip build of the ROCm provider) | CPU | CPU |
| Apple Silicon | CPU | CPU | CPU |

- If a GPU run fails (out of memory, unsupported operation) the song is finished on the CPU instead of failing.
- Whisper uses CTranslate2, which only supports NVIDIA CUDA; everywhere else it runs on the CPU with `int8`. A ROCm build of PyTorch is *not* mistaken for CUDA.
- On Linux without NVIDIA the smaller CPU-only PyTorch is installed (saves about 3 GB).
- DirectML is in maintenance mode at Microsoft but works with current Radeon drivers; keep the graphics driver up to date.

### Settings dialog (button "Settings" next to the search)

- **Playback**: *Hear vocals* mixes the separated vocal stem quietly back in (with its own volume). Karaoke uploads have no vocal stem.
- **Lyrics sources**: reorder the providers with the arrows and untick the ones you do not want asked (Spotify, NetEase, Musixmatch, BetterLyrics, KuGou, LRCLIB, SimpMusic, YouTube subtitles). "Always prefer word-synced lyrics" (Metrolist-style) lets word-level timing win over the order; if no source has word timing, the local aligner computes it from the vocals. Each source shows a word-synced / line badge, and "Recommended order" resets the list to best-word-timing-first. New sources: **LyricsPlus** and **Unison** (BetterLyrics community, looked up by YouTube video id first); LRCLIB's word-synced *Lyricsfile* and enhanced-LRC tags are now used too. YouTube subtitles are a last resort and never outrank a dedicated source. For a single song, the lyrics menu has a source picker next to *Search lyrics again*: that forces exactly one provider; if it has nothing, your current lyrics stay untouched and the status line says why.
- **Quality**: the Fast / Balanced / Maximum Accuracy slider (also next to the search).
- **Transcription**: choose which Whisper model is used for transcription and for checking lyrics against the audio ("Automatic" picks by free GPU memory).
- **Add-ons** (one click each, used automatically afterwards): **More vocal-separation models** (the `audio-separator` package, about 300 MB; it used to be installed for everybody), SOFA (singing-aware alignment, English), **HubertFA** (second singing-alignment engine, English; about 0.5 GB), **FireRedASR** (speech recognition with word timing for screams/growls, English and Mandarin; about 4.7 GB; used from the Maximum Accuracy tier on extreme-vocal songs), Whisper large-v3 turbo (about 1.6 GB), Whisper large-v3 (about 3 GB), Distil-Whisper large-v3 (about 1.5 GB, English only). Both new add-ons download their upstream project, install only the Python packages that are missing (never torch, numpy or onnxruntime), and only count as installed after a real self-test run; if that fails, the card shows the tool's own error and nothing is left behind. Downloads resume after a dropped connection. SOFA's model is CC BY-NC-SA (non-commercial); FireRedASR is Apache-2.0; for HubertFA check the licence of the model on its GitHub release.
- **Accounts**: *Connect Spotify* opens Spotify's own login in a window and keeps only the session cookie on this computer (`config/settings.json`); a manual cookie field is the fallback.
- **Basics**: shows whether packages, ffmpeg and the separation model are present; one button installs what is missing.

The lyrics offset ("Realignment") has no limit any more; it is remembered per song.

## Maximum word-sync accuracy

Word timing from a provider is no longer taken on faith. The vocal stem is the judge:

- **Balanced**: provider word timing is checked per line against the vocal stem (drift shift, broken words re-laid); a line only changes when the audio says it improved.
- **Maximum accuracy**: additionally the lyrics text is aligned from scratch by the local engines and compared word by word -- words both agree on are confirmed, disagreements go to whichever the audio supports. If several providers returned word timing, the one that fits the vocals best wins (list order only breaks ties); if all fit badly, a line-synced source is re-aligned locally instead.
- The result reports `word_sync` (provider / local_alignment / estimated), `word_sync_quality` (0-1 audio agreement) and `word_sync_agreement` (share of confirmed words).
- Non-Latin songs: Han/kana are aligned one character at a time and non-Latin words are romanized (`pykakasi` for Japanese, `uroman` otherwise) before CTC alignment. Without these packages such words are only interpolated.
- Chinese/Japanese words are displayed without spaces; Korean syllable-timed words are glued back into words.

## Lyrics & karaoke display

- Providers run in parallel; a word-synced result (BetterLyrics TTML) beats line-synced LRC, which beats plain text. The query ends as soon as a word-synced hit cannot be outranked by any still-running provider; in Fast a quick line-synced hit waits a few seconds for a word-synced upgrade.
- `lyrics/postprocess.py` makes every result uniform: estimated word timing for untimed lines, sane/monotonic word times, "(backing vocals)" split off the lead line.
- Backing vocals (TTML `x-bg` spans or "(...)" in the text) and duet singers are kept separate and shown in their own style.
- Styles (Lyrics settings -> Style): **Karaoke Stage** (two-line karaoke, countdown, backing vocals above), **Party** (big glowing lines, music-reactive background), **Mental Overload** (everything at once: 12 randomly switching audio-reactive canvas scenes, lasers, shockwaves, confetti, fireworks, keyword emojis, screen shake, glitch, RGB split, random per-line and per-word effects, beat/BPM/drop/chorus detection; intensity slider, switch for text overlays, hard-strobe opt-in, flashing capped at 3/s by default), **Streaming** (classic scrolling lyrics).
- Sync offset is remembered per song. "Search lyrics again" re-runs only the lyrics step for an already generated song.

## Word timing

Word-synced sources are preferred (BetterLyrics TTML, KuGou **KRC**, NetEase **YRC**, Spotify/Musixmatch if logged in); all free, no quota. Their word timing is sanity-checked and thrown away if it is implausible.

Everything else is aligned against the vocal stem:

- `backend/vocal_activity.py` -- voiced/unvoiced mask and syllable-attack strength of the vocal stem (numpy only, <0.2 s per song).
- `backend/lyrics/timing.py` -- corrects provider timestamps against the stem (global offset + per-line drift), lays words over the *voiced* audio instead of at one fixed speed, keeps held notes lit and pauses dark, and re-cuts lines at real pauses (`RESEGMENT_LINES` in `postprocess.py` turns this off).
- `backend/aligner.py` -- ONE global CTC alignment of the known text over the whole song (MMS wav2vec2, own numpy Viterbi, ~1 s per song), guided by a soft time prior from the provider's line times, so words can neither be crushed against window edges nor jump to a repeated chorus.
- `backend/lyrics/alignment_check.py` -- the checker: flags words that start in silence, pile up, or swallow their neighbours, treats the rest as anchors and re-lays the broken runs over the voiced audio; mostly-broken lines are placed from the audio alone. A summary is logged per song (`[align] check: ...`).
- Fallback/other:  Lines with a degenerate result fall back to the envelope-guided estimate. With no lyrics anywhere, Whisper (large-v3-turbo when VRAM allows) provides the text and the CTC aligner re-times it.

Tests (no torch/network needed): `python tests/test_timing.py`


## Speed / accuracy tiers

The **Quality** slider next to the search box (Fast / Balanced / Maximum Accuracy) is sent as `accuracy_tier`
(0-2) with every process / refetch / karaoke-check request and turned into one `ProcessingConfig`
(`backend/pipeline_config.py`).

| | Fast | Balanced | Maximum Accuracy |
|---|---|---|---|
| Lyrics providers | LRCLIB, SimpMusic, NetEase, Spotify; first clean line-synced hit wins | all enabled ones in your Settings order; word-synced beats line-synced unless turned off | same, plus Whisper language ID on script conflicts and a Whisper transcript check of every candidate (a text that does not match what is sung is demoted) |
| Candidate limits | 8 s duration delta | 5 s (3 s soft) | 5 s (3 s soft) |
| Karaoke upload | metadata duration gate (8 s) | metadata duration gate (6 s) | studio track is downloaded + separated; DTW maps timing onto the karaoke track; rejected if the arrangement differs |
| Alignment | MMS-CTC | MMS-CTC; installed SOFA / HubertFA fill the lines MMS cannot place | as Balanced, FireRedASR first for extreme vocals |

A cached song remembers the tier it was built at; asking for a higher tier re-runs only the lyrics step.

### Where things live

- `backend/search/canonical.py` - studio duration / album / tags / vocal style from YouTube Music (`ytmusicapi`). It has no genre or language field: style is derived from tags and keywords, language only from the script of title/artist.
- `backend/lyrics/validation.py` - artist/title/duration/script/language scoring and hard rejects (wrong-script lyrics, duration delta, lyrics running past the track end).
- `backend/lyrics/providers/musixmatch.py` - new; `spotify.py` now picks the best of 5 search hits by title, artist and duration.
- `backend/alignment/` - `AlignerEngine` interface, `AlignmentRouter`, engines (`mms_ctc`, `sofa`, `hubertfa`, `firered`) and `stretch.py` (held-note correction; switched off in every tier, see *Word-sync accuracy* below).
- `backend/sync/audio_sync.py` - duration gate and chroma-DTW timeline mapping (numpy/scipy only).
- `backend/setup/` - launcher/Setup-dialog backend (stdlib only): core install, component manager, add-ons (`sofa.py`, `hubertfa.py`, `firered.py` + `firered_worker.py`, shared installer helpers in `pyreq.py`), settings store. `launcher.py` is the start script; `run.bat` / `run.sh` + `scripts/bootstrap.ps1` fetch Python first.

Tests (no torch/network): `python tests/test_timing.py`, `test_upgrade.py`, `test_orchestration.py`, `test_setup.py`, `test_bootstrap.py`

## Word-sync accuracy (measured)

Word timing was benchmarked against human-timed Apple-Music TTML (BetterLyrics) on two songs, with
the line timings jittered by ±0.3 s like a typical LRCLIB file (Balanced tier, SOFA installed):

| | before | now |
|---|---|---|
| median word-start error | 126-239 ms | 52-54 ms |
| average late bias | +259 to +389 ms | +3 to +21 ms |
| words within 250 ms | 51-62 % | 96-97 % |
| line-final word held too long (median) | +583 to +686 ms | -86 to +46 ms |

What caused the delay and the over-long words:

- **SOFA got 16 kHz audio.** Its model works on 44.1 kHz mel spectrograms up to 16 kHz; everything above 8 kHz (the consonant
  attacks) was missing, so words started on the vowel - late. Clips are now cut from the stem at its own sample rate.
- **SOFA clips ran 0.6 s into the next line**, so the next line's first syllables were stretched onto this line's last word (or
  words were crushed to 0 ms at the clip edge). Clips are now cut at the quietest point near each line boundary and stop at a long
  instrumental break.
- **The "stretch fix" pushed correct word starts later** (moved ~34 words per song, +50-80 ms average bias for SOFA *and* MMS)
  and extended the word before. It is now off in every tier.
- **Held notes followed reverb tails / separator bleed** for up to 2 s. A held note now ends when the level drops 18 dB below the word's own peak.
- **Routing:** the global MMS alignment + repair was more accurate than SOFA on its own and than any per-line mix of both,
  so it is the primary engine; SOFA/HubertFA fill the lines MMS gives up on. *Settings -> Word alignment* can make SOFA or HubertFA the primary engine.
- HubertFA retries on the CPU when the GPU run fails (e.g. missing cuDNN) instead of failing the song.

## Search

- Scroll to the bottom of the results (or click *Load more results*) for the next page: more YouTube Music matches first, then
  ordinary YouTube results. Results already shown never repeat. Artist pages are loaded 25 songs at a time.
- Karaoke-version checks run three at a time instead of one request per row at once.
- Recent searches are suggested in the search box. Songs already generated on this computer show a *Ready* badge.

## Keyboard shortcuts (press `?` in the app)

| Key | Action |
|---|---|
| Space / ← → | play-pause / seek 5 s |
| ↑ ↓ | volume |
| N / P | next / previous song in the queue |
| [ / ] (Shift: ×5) | lyrics 50 ms earlier / later (saved per song); `\` resets |
| V | hear vocals on/off |
| F | fullscreen lyrics |
| / or Ctrl+K | search |

Media keys and the OS media overlay work too (Media Session API). Queue rows have *play next* and *remove* buttons.

## Program log, library and display options

- **Program log** (top bar, `Ctrl+Shift+L`): generation requests, cache hits/misses, sync, cleanup, playback and fetch events. Filter by level/category/text, copy, export, clear; `app.log` keeps the persistent copy. *Verbose* adds DEBUG detail.
- **Generate / Play / Refetch**: split button on every result and library row. *Play* never starts the pipeline; *Refetch* skips the local copy and fetches lyrics fresh (stems are kept).
- **Library tab**: lists songs already generated in `content/generated` (metadata, script/romanisation status), plays them instantly, refetches or deletes them.
- **`content/generated/_raw_temp`** is emptied at startup (files older than 2 min), and after the last running generate/refetch job ends (success or error). Finished songs are never touched.
- **Local server**: only answers the app itself. Requests from other websites are refused, and `/api/audio` only streams audio files of generated songs (it used to serve any file on the disk to any web page).
- Moving or copying the project folder no longer disables installed add-ons: their recorded paths are re-based onto the new folder.
- **Lyrics settings**: line placement, *Force romanisation* (needs `pykakasi` / `uroman` / `unidecode` for real readings) and letter-by-letter highlighting. All UI settings persist in `config/settings.json` (key `ui`).
