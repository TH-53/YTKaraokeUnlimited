"""Offline test of GlobalPipeline.process_url with fake downloader / separator /
lyrics providers and synthetic audio. Covers the karaoke decisions (Bug A/B),
the Maximum-Accuracy studio verification and the tier-aware cache.

    python tests/test_orchestration.py
"""
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

sys.path.insert(0, os.path.dirname(__file__))
from _stubs import install_stubs  # noqa: E402

install_stubs()
from scipy.io import wavfile as _wf  # noqa: E402

import main as M                                                        # noqa: E402
from backend.lyrics.models import LyricsLine, LyricsResult             # noqa: E402
from backend.pipeline_config import AccuracyTier                        # noqa: E402
from backend.search.canonical import CanonicalTrack                     # noqa: E402

SR = 16000


def song(dur, seed):
    r = np.random.default_rng(seed)
    parts = []
    for _ in range(int(dur / 0.5)):
        f = 220 * 2 ** (r.integers(0, 24) / 12)
        t = np.arange(int(0.5 * SR)) / SR
        parts.append(0.3 * np.sin(2 * np.pi * f * t) + 0.15 * np.sin(4 * np.pi * f * t))
    return np.concatenate(parts).astype(np.float32)


def write(path, x):
    _wf.write(str(path), SR, (x * 32767).astype(np.int16))


STUDIO = "https://www.youtube.com/watch?v=AAAAAAAAAAA"
KARAOKE = "https://www.youtube.com/watch?v=KKKKKKKKKKK"


class FakeDownloader:
    def __init__(self, files):
        self.files, self.calls = files, []

    def download_audio(self, url):
        self.calls.append(url)
        return self.files[url]


class FakeSeparator:
    """'Separates' by writing the studio music as instrumental and a tone as vocal."""
    def __init__(self, music):
        self.music, self.calls = music, 0

    def separate_vocals(self, raw, vocal, instr, selection="local:primary"):
        self.calls += 1
        write(Path(instr), self.music)
        write(Path(vocal), 0.2 * np.sin(2 * np.pi * 300 * np.arange(self.music.size) / SR).astype(np.float32))
        return {"selection": selection, "source": "fake", "label": "fake"}


class FakeLyrics:
    def __init__(self):
        self.calls = 0

    def fetch_report(self, **kw):
        self.calls += 1
        self.kw = kw
        res = LyricsResult("lrclib", "A", "T", is_line_synced=True,
                           lines=[LyricsLine("hello there world", 10.0, 14.0)])
        return types.SimpleNamespace(result=res, attempts=[{"provider": "lrclib", "status": "accepted"}])


class FakeRouter:
    def __init__(self):
        self.calls = 0

    def align(self, lines, ctx):
        self.calls += 1
        return types.SimpleNamespace(lines=lines, engines_used=["fake"], notes=[])


class FakeCanonical:
    def __init__(self, duration):
        self.t = CanonicalTrack("A", "T", duration=duration, video_id="AAAAAAAAAAA")

    def resolve(self, *a, **k):
        return self.t


def make_pipeline(tmp, studio_len, karaoke_audio, studio_music):
    studio_raw = Path(tmp, "studio_raw.wav")
    write(studio_raw, studio_music)
    kar_raw = Path(tmp, "karaoke_raw.wav")
    write(kar_raw, karaoke_audio)
    p = object.__new__(M.GlobalPipeline)
    p.output_dir = Path(tmp, "generated")
    p.output_dir.mkdir()
    p.downloader = FakeDownloader({STUDIO: str(studio_raw), KARAOKE: str(kar_raw)})
    p.separator = FakeSeparator(studio_music)
    p.get_separator = lambda: p.separator
    p.lyrics_pipeline = FakeLyrics()
    p._alignment_router = FakeRouter()
    p.canonical = FakeCanonical(studio_len)
    return p


def run(p, url, tier, karaoke=False, title="T", original=None):
    return p.process_url(url, "A", title, is_existing_karaoke=karaoke, duration=None,
                         accuracy_tier=tier, original_url=original)


def test_karaoke_with_matching_length_skips_separation_and_alignment():
    with tempfile.TemporaryDirectory() as tmp:
        music = song(30, 1)
        p = make_pipeline(tmp, 30.0, music, music)
        out = run(p, KARAOKE, 1, karaoke=True, original=STUDIO)
        assert p.separator.calls == 0 and p._alignment_router.calls == 0
        assert out["separator_source"] == "existing-karaoke" and not out["processing"]["karaoke_rejected"]


def test_karaoke_flag_is_detected_from_title():
    with tempfile.TemporaryDirectory() as tmp:
        music = song(30, 1)
        p = make_pipeline(tmp, 30.0, music, music)
        out = run(p, KARAOKE, 1, karaoke=False, title="T (Karaoke Version)")
        assert p.separator.calls == 0 and out["separator_source"] == "existing-karaoke"


def test_karaoke_with_wrong_length_is_dropped_for_studio_audio():
    with tempfile.TemporaryDirectory() as tmp:
        music = song(30, 1)
        long_karaoke = np.concatenate([np.zeros(20 * SR, np.float32), music])       # 50 s vs 30 s studio
        p = make_pipeline(tmp, 30.0, long_karaoke, music)
        out = run(p, KARAOKE, 1, karaoke=True, original=STUDIO)
        assert out["processing"]["karaoke_rejected"] and p.separator.calls == 1
        assert p.downloader.calls == [KARAOKE, STUDIO]
        assert out["separator_source"] != "existing-karaoke"
        assert p._alignment_router.calls == 1             # real stems exist now, lyrics get aligned


def test_maximum_accuracy_verifies_against_studio_and_maps_timing():
    with tempfile.TemporaryDirectory() as tmp:
        music = song(30, 1)
        karaoke = np.concatenate([np.zeros(5 * SR, np.float32), music])             # +5 s count-in
        p = make_pipeline(tmp, 35.0, karaoke, music)    # canonical 35 s: metadata gate is lenient at MAX
        out = run(p, KARAOKE, 2, karaoke=True, original=STUDIO)
        proc = out["processing"]
        assert not proc["karaoke_rejected"], proc
        assert out["separator_source"] == "existing-karaoke"
        assert p.separator.calls == 1 and STUDIO in p.downloader.calls      # studio separated for reference
        assert p._alignment_router.calls == 1                               # aligned on the STUDIO vocal
        first = out["lyrics"]["lyrics"][0]
        start = first.get("start", first.get("time"))
        assert abs(start - 15.0) < 0.6, first                               # 10 s + 5 s count-in


def test_maximum_accuracy_rejects_karaoke_with_different_music():
    with tempfile.TemporaryDirectory() as tmp:
        music = song(30, 1)
        p = make_pipeline(tmp, 30.0, song(30, 99), music)
        out = run(p, KARAOKE, 2, karaoke=True, original=STUDIO)
        assert out["processing"]["karaoke_rejected"]
        assert out["separator_source"] == "reference"
        assert out["lyrics"]["lyrics"][0].get("start", 10.0) == 10.0         # unmapped: studio timeline


def test_cache_is_reused_at_same_tier_and_upgraded_for_higher_tier():
    with tempfile.TemporaryDirectory() as tmp:
        music = song(30, 1)
        p = make_pipeline(tmp, 30.0, music, music)
        run(p, STUDIO, 0)
        n_dl, n_lyrics = len(p.downloader.calls), p.lyrics_pipeline.calls
        again = run(p, STUDIO, 0)
        assert again["processing"].get("cached") and len(p.downloader.calls) == n_dl
        run(p, STUDIO, 2)
        assert p.lyrics_pipeline.calls == n_lyrics + 1 and len(p.downloader.calls) == n_dl   # lyrics only
        assert p._read_lyrics_tier(next(p.output_dir.rglob("lyrics.lyricsfile.yaml"))) == AccuracyTier.MAXIMUM


def test_empty_vocal_stem_means_source_was_already_instrumental():
    with tempfile.TemporaryDirectory() as tmp:
        music = song(30, 1)
        p = make_pipeline(tmp, 30.0, music, music)

        class QuietSeparator(FakeSeparator):
            def separate_vocals(self, raw, vocal, instr, selection="local:primary"):
                self.calls += 1
                write(Path(instr), self.music)
                write(Path(vocal), 1e-4 * self.music)          # -70 dB: residue only
                return {"selection": selection, "source": "fake", "label": "fake"}

        p.separator = QuietSeparator(music)
        out = run(p, STUDIO, 1)
        assert out["separator_source"] == "existing-karaoke"   # backing track = untouched original


def test_config_reaches_lyrics_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        music = song(30, 1)
        p = make_pipeline(tmp, 30.0, music, music)
        run(p, STUDIO, 0)
        assert p.lyrics_pipeline.kw["config"].tier == AccuracyTier.FAST
        assert p.lyrics_pipeline.kw["canonical"].duration == 30.0


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:                       # noqa: BLE001
                import traceback
                failed += 1
                print(f"FAIL {name}: {exc!r}")
                traceback.print_exc()
    sys.exit(1 if failed else 0)
