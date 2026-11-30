"""Tests for: YouTube subtitles provider, provider order / disabled / forced choice,
ASR lyrics verification, Whisper model components, user settings and the manual
per-song provider refetch.

    python tests/test_settings.py
"""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from _stubs import install_stubs                                           # noqa: E402

install_stubs()

from backend import user_settings                                          # noqa: E402
from backend.lyrics.asr_verify import asr_factor, asr_overlap             # noqa: E402
from backend.lyrics.models import LyricsLine, LyricsResult                # noqa: E402
from backend.lyrics.pipeline import LyricsPipeline, LyricsPrefs           # noqa: E402
from backend.lyrics.providers.base import LyricsProvider, LyricsRequest   # noqa: E402
from backend.lyrics.providers import youtube_subtitles as yts             # noqa: E402
from backend.pipeline_config import ProcessingConfig                      # noqa: E402
from backend.setup import components as C, store                          # noqa: E402
from backend.setup.hf_models import HFSnapshotComponent                   # noqa: E402

LINES = [LyricsLine("Is this the real life", 1.0, 4.0), LyricsLine("Is this just fantasy", 5.0, 8.0),
         LyricsLine("Caught in a landslide", 9.0, 12.0), LyricsLine("No escape from reality", 13.0, 16.0)]


def res(source, word=False, text=None):
    from backend.lyrics.models import LyricsWord
    lines = [LyricsLine(l.text, l.start, l.end) for l in (text or LINES)]
    if word:
        for l in lines:
            toks = l.text.split()
            l.words = [LyricsWord(t, l.start + 0.4 * k, l.start + 0.4 * k + 0.35) for k, t in enumerate(toks)]
    return LyricsResult(source, "Queen", "Bohemian Rhapsody", lines=list(lines), is_line_synced=True,
                        is_word_synced=word, duration_hint=355.0)


class Fake(LyricsProvider):
    def __init__(self, name, result=None, boom=False):
        self.name, self.result, self.boom = name, result, boom

    def fetch(self, request):
        if self.boom:
            raise RuntimeError("down")
        return self.result


def pipeline(*providers):
    pl = LyricsPipeline(spotify_enabled=False)
    pl.providers = list(providers)
    return pl


def fetch(pl, prefs=None, tier=1, **kw):
    return pl.fetch_report("Queen", "Bohemian Rhapsody", 355.0, config=ProcessingConfig.from_value(tier),
                           prefs=prefs, **kw)


# ----------------------------------------------------------- YouTube subtitles --
def test_subtitle_track_choice_and_cleanup():
    info = {"language": "en",
            "subtitles": {"de": [{"ext": "json3", "url": "de"}], "en": [{"ext": "vtt", "url": "x"}, {"ext": "json3", "url": "en"}]},
            "automatic_captions": {"en": [{"ext": "json3", "url": "auto"}]}}
    track, auto, lang = yts.pick_track(info)
    assert track["url"] == "en" and not auto and lang == "en"                 # manual beats auto, own language first
    info["subtitles"] = {}
    info["automatic_captions"] = {"en": [{"ext": "json3", "url": "a"}], "en-orig": [{"ext": "json3", "url": "orig"}]}
    assert yts.pick_track(info)[0]["url"] == "orig"                           # original-language auto track first
    assert yts.pick_track({"language": "en"})[0] is None
    assert yts.clean_caption_text("[Music] ♪ Hello  world ♪ >> (applause)") == "Hello world"


def test_subtitle_json3_parsing_dedupes_rolling_captions():
    ev = lambda t, d, s: {"tStartMs": t, "dDurationMs": d, "segs": [{"utf8": s}]}     # noqa: E731
    data = {"events": [ev(0, 2000, "[Music]"), ev(2000, 3000, "Hello there"), ev(3000, 3000, "Hello there"),
                       ev(6000, 2000, "General Kenobi\n")]}
    lines = yts.parse_json3(data)
    assert [l.text for l in lines] == ["Hello there", "General Kenobi"] and lines[0].end <= lines[1].start


def test_subtitle_provider_end_to_end_with_fake_ytdlp():
    events = [{"tStartMs": i * 3000, "dDurationMs": 2500, "segs": [{"utf8": f"line number {i}"}]} for i in range(6)]
    fake_ytdlp = types.ModuleType("yt_dlp")

    class YDL:
        def __init__(self, opts): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download=False):
            return {"language": "en", "subtitles": {"en": [{"ext": "json3", "url": "http://x/sub"}]}}
    fake_ytdlp.YoutubeDL = YDL
    fake_requests = types.ModuleType("requests")
    fake_requests.get = lambda url, timeout=0: types.SimpleNamespace(json=lambda: {"events": events})
    old = {k: sys.modules.get(k) for k in ("yt_dlp", "requests")}
    sys.modules["yt_dlp"], sys.modules["requests"] = fake_ytdlp, fake_requests
    try:
        out = yts.YouTubeSubtitlesProvider().fetch(LyricsRequest("A", "T", video_id="abc"))
    finally:
        for k, v in old.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v
    assert out.source == "youtube_subtitles" and len(out.lines) == 6 and out.is_line_synced
    assert yts.YouTubeSubtitlesProvider().is_available(LyricsRequest("A", "T")) is False


# --------------------------------------------------------- provider order etc. --
def test_user_order_decides_between_equal_candidates():
    pl = pipeline(Fake("lrclib", res("lrclib")), Fake("netease", res("netease")))
    assert fetch(pl, LyricsPrefs(order=["netease", "lrclib"])).result.source == "netease"
    assert fetch(pl, LyricsPrefs(order=["lrclib", "netease"])).result.source == "lrclib"


def test_disabled_provider_is_not_asked():
    asked = []

    class Rec(Fake):
        def fetch(self, request):
            asked.append(self.name)
            return self.result
    pl = pipeline(Rec("lrclib", res("lrclib")), Rec("netease", res("netease")))
    fetch(pl, LyricsPrefs(order=["netease", "lrclib"], disabled={"netease"}))
    assert asked == ["lrclib"]


def test_word_sync_preference_can_be_turned_off():
    pl = pipeline(Fake("lrclib", res("lrclib")), Fake("netease", res("netease", word=False)),
                  Fake("kugou", res("kugou", word=True)))
    order = ["lrclib", "kugou", "netease"]
    assert fetch(pl, LyricsPrefs(order=order, prefer_word_synced=True)).result.source == "kugou"
    assert fetch(pl, LyricsPrefs(order=order, prefer_word_synced=False)).result.source == "lrclib"


def test_youtube_subtitles_never_beat_real_sources_unless_forced():
    pl = pipeline(Fake("youtube_subtitles", res("youtube_subtitles")), Fake("lrclib", res("lrclib")))
    assert fetch(pl, LyricsPrefs(order=["youtube_subtitles", "lrclib"])).result.source == "lrclib"
    pl2 = pipeline(Fake("youtube_subtitles", res("youtube_subtitles")), Fake("lrclib", None))
    assert fetch(pl2).result.source == "youtube_subtitles"                    # last resort works
    assert fetch(pl, LyricsPrefs(forced_provider="youtube_subtitles")).result.source == "youtube_subtitles"


def test_forced_provider_only_asks_that_one_and_is_lenient():
    asked = []

    class Rec(Fake):
        def fetch(self, request):
            asked.append(self.name)
            return self.result
    wrong_duration = res("netease")
    wrong_duration.duration_hint = 500.0                                       # would be hard-rejected normally
    pl = pipeline(Rec("lrclib", res("lrclib")), Rec("netease", wrong_duration))
    normal = fetch(pl)
    assert normal.result.source == "lrclib" and any(a["status"] == "rejected" for a in normal.attempts)
    asked.clear()
    forced = fetch(pl, LyricsPrefs(forced_provider="netease"))
    assert asked == ["netease"] and forced.result.source == "netease"
    assert forced.attempts[0]["status"] == "accepted" and forced.attempts[0]["detail"].startswith("warning")


def test_forced_provider_without_result_and_unavailable_are_reported():
    pl = pipeline(Fake("netease", None))
    rep = fetch(pl, LyricsPrefs(forced_provider="netease"))
    assert rep.result is None and rep.attempts[0]["status"] == "no_result"
    rep2 = fetch(pipeline(Fake("netease", None, boom=True)), LyricsPrefs(forced_provider="netease"))
    assert rep2.attempts[0]["status"] == "error"

    class NeedsLogin(Fake):
        def is_available(self, request): return False
    rep3 = fetch(pipeline(NeedsLogin("spotify", res("spotify"))), LyricsPrefs(forced_provider="spotify"))
    assert rep3.attempts[0]["status"] == "unavailable" and "Spotify" in rep3.attempts[0]["detail"]


# ---------------------------------------------------------------- ASR verification --
def test_asr_overlap_and_factor():
    heard = "is this the real life is this just fantasy caught in a landslide no escape"
    assert asr_overlap(heard, "Is this the real life? Is this just fantasy? Caught in a landslide") > 0.7
    assert asr_overlap("too short", "x") is None
    assert asr_factor(None) == 1.0 and asr_factor(0.5) == 1.0 and asr_factor(0.15) == 0.8 and asr_factor(0.02) == 0.5


def test_pipeline_demotes_lyrics_that_do_not_match_what_is_sung():
    other_song = [LyricsLine(t, 1.0 + 4 * i, 4.0 + 4 * i) for i, t in enumerate(
        ["Yesterday all my troubles seemed so far away", "Now it looks as though they are here to stay",
         "Oh I believe in yesterday", "Suddenly I am not half the man I used to be"])]
    pl = pipeline(Fake("netease", res("netease", text=other_song)), Fake("lrclib", res("lrclib")))
    heard = "is this the real life is this just fantasy caught in a landslide no escape from reality"
    rep = fetch(pl, LyricsPrefs(order=["netease", "lrclib"]), tier=2, asr_text=lambda: heard)
    assert rep.result.source == "lrclib"
    low = next(a for a in rep.attempts if a["provider"] == "netease")
    assert low["status"] in ("low_score", "rejected") and "audio check" in low["detail"]


# ------------------------------------------------------------- whisper components --
def _serve(root):
    import http.server, threading
    h = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(root), **k)    # noqa: E731
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def test_hf_snapshot_component_installs_and_verifies_sizes():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        repo = "org/model"
        files = {"model.bin": os.urandom(300_000), "config.json": b"{}", "README.md": b"x", "vocabulary.json": b"[]"}
        (tmp / "srv" / "api" / "models" / "org" / "model" / "tree").mkdir(parents=True)
        (tmp / "srv" / repo / "resolve" / "main").mkdir(parents=True)
        listing = [{"type": "file", "path": n, "size": len(b)} for n, b in files.items()]
        (tmp / "srv" / "api" / "models" / "org" / "model" / "tree" / "main").write_text(json.dumps(listing))
        for n, b in files.items():
            (tmp / "srv" / repo / "resolve" / "main" / n).write_bytes(b)
        srv, base = _serve(tmp / "srv")

        comp = HFSnapshotComponent("m", "M", "d", repo, "1 MB", hf_base=base)
        comp.__class__.dir = property(lambda self: tmp / "comp")               # keep test files out of the project
        mgr = C.ComponentManager([comp], tmp / "manifest.json")
        assert mgr.install("m", background=False)
        st = mgr.status()[0]
        assert st["state"] == "installed", st
        rt = mgr.runtime("m")
        assert (Path(rt["model_path"]) / "model.bin").stat().st_size == 300_000
        assert not (Path(rt["model_path"]) / "README.md").exists()
        (Path(rt["model_path"]) / "model.bin").unlink()                         # damaged -> not installed anymore
        assert mgr.runtime("m") is None
        srv.shutdown()
        del comp.__class__.dir


def test_hf_snapshot_component_fails_when_required_file_missing():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "srv" / "api" / "models" / "o" / "m" / "tree").mkdir(parents=True)
        (tmp / "srv" / "api" / "models" / "o" / "m" / "tree" / "main").write_text(json.dumps([{"type": "file", "path": "config.json", "size": 2}]))
        srv, base = _serve(tmp / "srv")
        comp = HFSnapshotComponent("m2", "M", "d", "o/m", "1 MB", hf_base=base)
        comp.__class__.dir = property(lambda self: tmp / "comp")
        mgr = C.ComponentManager([comp], tmp / "m.json")
        mgr.install("m2", background=False)
        st = mgr.status()[0]
        assert st["state"] == "failed" and "model.bin" in st["error"]
        srv.shutdown()
        del comp.__class__.dir


# ------------------------------------------------------------------ user settings --
def test_user_settings_validation_and_model_choice():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        store.settings.path = tmp / "s.json"
        model_dir = tmp / "wm"; model_dir.mkdir()
        (model_dir / "model.bin").write_bytes(b"x"); (model_dir / "config.json").write_bytes(b"{}")
        comp = HFSnapshotComponent("whisper-large-v3-turbo", "Turbo", "d", "o/m", "1 GB")
        mgr = C.ComponentManager([comp], tmp / "m.json")
        mgr._write({"whisper-large-v3-turbo": {"model_path": str(model_dir)}})
        C._manager = mgr

        assert user_settings.transcription_model_path() is None                  # default: automatic
        changed = user_settings.update({"transcription_model": "whisper-large-v3-turbo",
                                        "lyrics_provider_order": ["lrclib", "nonsense"],
                                        "lyrics_providers_disabled": ["kugou", "nonsense"],
                                        "prefer_word_synced": False, "unknown": 1})
        assert set(changed) == {"transcription_model", "lyrics_provider_order", "lyrics_providers_disabled", "prefer_word_synced"}
        assert user_settings.transcription_model_path() == str(model_dir)
        p = user_settings.payload()
        assert [x["id"] for x in p["lyrics_providers"]][0] == "lrclib" and "nonsense" not in [x["id"] for x in p["lyrics_providers"]]
        assert next(x for x in p["lyrics_providers"] if x["id"] == "kugou")["enabled"] is False
        assert p["prefer_word_synced"] is False and p["transcription_model"] == "whisper-large-v3-turbo"
        assert {"auto", "whisper-large-v3-turbo"} <= {m["id"] for m in p["transcription_models"]}
        assert user_settings.update({"transcription_model": "bogus"}) == []
        shutil_target = model_dir / "model.bin"; shutil_target.unlink()           # uninstalled model -> back to auto
        assert user_settings.transcription_model_path() is None and user_settings.payload()["transcription_model"] == "auto"
        assert user_settings.lyrics_prefs("netease").forced_provider == "netease"
        assert user_settings.lyrics_prefs("bogus").forced_provider is None


# ----------------------------------------------------- manual per-song refetch -------
def test_manual_refetch_keeps_existing_lyrics_when_provider_has_nothing():
    import test_orchestration as O
    with tempfile.TemporaryDirectory() as tmp:
        store.settings.path = Path(tmp) / "s.json"
        music = O.song(30, 1)
        p = O.make_pipeline(tmp, 30.0, music, music)
        O.run(p, O.STUDIO, 1)
        yaml_path = next(p.output_dir.rglob("lyrics.lyricsfile.yaml"))
        before = yaml_path.read_text(encoding="utf-8")

        calls = {}

        def fetch_report(**kw):
            calls["prefs"] = kw["prefs"]
            return types.SimpleNamespace(result=None, attempts=[{"provider": "netease", "status": "no_result", "detail": ""}])
        p.lyrics_pipeline.fetch_report = fetch_report
        import main as M
        try:
            p.refetch_lyrics(O.STUDIO, "A", "T", provider="netease")
            raise AssertionError("expected LyricsNotFound")
        except M.LyricsNotFound as exc:
            assert "kept" in str(exc) and exc.attempts[0]["provider"] == "netease"
        assert calls["prefs"].forced_provider == "netease"
        assert yaml_path.read_text(encoding="utf-8") == before                     # nothing overwritten

        # "auto" is the normal path and does not force anything
        p.lyrics_pipeline = O.FakeLyrics()
        out = p.refetch_lyrics(O.STUDIO, "A", "T", provider="auto")
        assert out["source"] == "lrclib" and out["processing"]["lyrics_attempts"]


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
