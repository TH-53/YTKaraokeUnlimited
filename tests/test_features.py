"""Tests for the in-app log, _raw_temp cleanup, local-song library, persistent UI settings and
display romanisation.

    python -m pytest tests/test_features.py
"""
import json
import logging
import os
import sys
import tempfile
import threading
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from _stubs import install_stubs                                           # noqa: E402

install_stubs()

from backend import applog, library, ui_settings                           # noqa: E402
from backend.cleanup import JobGate, RawTempCleaner                        # noqa: E402
from backend.lyrics import scripts                                         # noqa: E402
from backend.setup import store as store_mod                               # noqa: E402


# ------------------------------------------------------------------ applog
def test_log_buffer_levels_categories_and_clear():
    buf = applog.LogBuffer(capacity=5)
    log = logging.getLogger("test.applog")
    log.propagate = False
    log.setLevel(logging.DEBUG)
    log.addHandler(buf)
    log.info("[sync] aligned 12 words")
    log.warning("plain warning")
    log.debug("noisy", extra={"cat": "cache"})
    entries = buf.entries()
    assert [e["level"] for e in entries] == ["INFO", "WARN", "DEBUG"]
    assert entries[0]["cat"] == "sync" and entries[1]["cat"] == "app" and entries[2]["cat"] == "cache"
    assert [e["level"] for e in buf.entries(min_level="WARN")] == ["WARN"]
    assert len(buf.entries(category="cache")) == 1
    first_id = entries[-1]["id"]
    for i in range(10):                                   # ring buffer drops the oldest
        log.info("m%d", i)
    assert len(buf.entries()) == 5 and buf.entries()[0]["id"] > first_id
    epoch = buf.epoch
    buf.clear()
    assert buf.entries() == [] and buf.epoch == epoch + 1
    log.info("after clear")
    assert buf.entries()[0]["id"] > first_id                # ids never restart


def test_event_helper_and_verbose_switch():
    applog.install()
    before = applog.BUFFER.last_id()
    applog.set_verbose(False)
    applog.debug("library", "hidden")
    applog.info("cleanup", "visible")
    applog.set_verbose(True)
    applog.debug("library", "now shown")
    applog.set_verbose(False)
    new = applog.BUFFER.entries(since=before)
    assert [e["msg"] for e in new] == ["visible", "now shown"]
    assert new[0]["cat"] == "cleanup"
    assert applog.normalize_level("warning") == "WARN" and applog.normalize_category("nope") == "app"


# ------------------------------------------------------------------ cleanup
def _gen(tmp):
    g = Path(tmp) / "generated"
    (g / "_raw_temp" / "sub").mkdir(parents=True)
    (g / "_raw_temp" / "a.webm").write_bytes(b"x" * 100)
    (g / "_raw_temp" / "sub" / "b.part").write_bytes(b"y" * 50)
    (g / "Artist_-_Song").mkdir()
    (g / "Artist_-_Song" / "vocal.wav").write_bytes(b"keep")
    return g


def test_cleanup_removes_only_raw_temp_contents():
    with tempfile.TemporaryDirectory() as tmp:
        g = _gen(tmp)
        res = RawTempCleaner(g).run("test")
        assert res.files == 2 and res.dirs == 1 and res.bytes == 150 and not res.errors
        assert (g / "_raw_temp").is_dir() and not any((g / "_raw_temp").iterdir())
        assert (g / "Artist_-_Song" / "vocal.wav").read_bytes() == b"keep"


def test_cleanup_missing_dir_and_min_age():
    with tempfile.TemporaryDirectory() as tmp:
        g = Path(tmp) / "generated"
        g.mkdir()
        assert RawTempCleaner(g).run("t").existed is False
        g = _gen(tmp + "/x")
        res = RawTempCleaner(g).run("t", min_age_s=3600)            # everything is brand new
        assert res.files == 0 and res.skipped >= 2
        assert (g / "_raw_temp" / "a.webm").exists()


def test_cleanup_does_not_follow_symlinks():
    with tempfile.TemporaryDirectory() as tmp:
        g = _gen(tmp)
        outside = Path(tmp) / "outside"
        outside.mkdir()
        (outside / "precious.txt").write_text("hi")
        try:
            os.symlink(outside, g / "_raw_temp" / "link")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable")
        RawTempCleaner(g).run("t")
        assert (outside / "precious.txt").exists() and not (g / "_raw_temp" / "link").exists()
        # _raw_temp itself being a symlink -> refuse
        import shutil
        shutil.rmtree(g / "_raw_temp")
        os.symlink(outside, g / "_raw_temp")
        res = RawTempCleaner(g).run("t")
        assert res.errors and (outside / "precious.txt").exists()


def test_cleanup_survives_permission_errors(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        g = _gen(tmp)
        real = os.unlink

        def flaky(path, *a, **k):
            if str(path).endswith("a.webm"):
                raise PermissionError(13, "Permission denied")
            return real(path, *a, **k)
        monkeypatch.setattr(os, "unlink", flaky)
        res = RawTempCleaner(g).run("t")
        monkeypatch.undo()                                  # let the temp dir be removed normally
        assert res.files == 1 and res.errors and (g / "_raw_temp" / "a.webm").exists()


def test_job_gate_cleans_after_last_job_even_on_error():
    with tempfile.TemporaryDirectory() as tmp:
        g = _gen(tmp)
        gate = JobGate(RawTempCleaner(g))
        with gate.job("one"):
            with gate.job("two"):
                pass
            assert (g / "_raw_temp" / "a.webm").exists()              # "one" still running: deferred
            assert gate.is_busy_with("ONE")
        assert not (g / "_raw_temp" / "a.webm").exists()
        (g / "_raw_temp" / "again.tmp").write_bytes(b"1")
        with pytest.raises(RuntimeError):
            with gate.job("failing"):
                raise RuntimeError("boom")
        assert not (g / "_raw_temp" / "again.tmp").exists() and gate.active_labels() == []


# ------------------------------------------------------------------ library
HEADER = ('title: "{t}"\nartist: "{a}"\nseparator_selection: "local:primary"\nseparator_label: "Primary"\n'
          'lyrics_source: "LRCLIB"\nsource_url: "https://youtu.be/abc"\naccuracy_tier: 1\n')


def _song(g, folder, title, artist, words, variant=None):
    d = g / folder if not variant else g / folder / "separations" / variant
    d.mkdir(parents=True, exist_ok=True)
    (d / "vocal.wav").write_bytes(b"v")
    (d / "instrumental.wav").write_bytes(b"i")
    lines = [{"time": 1.0, "end": 3.0, "text": " ".join(w["word"] for w in words), "words": words}]
    (d / "lyrics.lyricsfile.yaml").write_text(
        HEADER.format(t=title, a=artist) + "lyrics:\n" + json.dumps(lines) + "\nalignments:\n[]\n", encoding="utf-8")
    return d


def test_library_scan_load_delete_and_traversal():
    with tempfile.TemporaryDirectory() as tmp:
        g = Path(tmp)
        (g / "_raw_temp").mkdir()
        (g / "_raw_temp" / "vocal.wav").write_bytes(b"x")
        _song(g, "Queen_-_Bohemian", "Bohemian", "Queen", [{"word": "Is", "start": 1, "end": 2}])
        _song(g, "Yoasobi_-_Idol", "Idol", "YOASOBI", [{"word": "アイドル", "start": 1, "end": 2}])
        _song(g, "Queen_-_Bohemian", "Bohemian", "Queen", [{"word": "Is", "start": 1, "end": 2}], variant="existing-karaoke")
        (g / "Broken").mkdir()                                            # incomplete folder is ignored
        (g / "Broken" / "vocal.wav").write_bytes(b"x")

        songs = library.scan(g)
        ids = {s["id"] for s in songs}
        assert ids == {"Queen_-_Bohemian", "Yoasobi_-_Idol", "Queen_-_Bohemian/separations/existing-karaoke"}
        idol = next(s for s in songs if s["title"] == "Idol")
        assert idol["scripts"][0] == "Japanese" and idol["romanization"] == "needed" and idol["word_synced"]
        assert idol["source_url"] == "https://youtu.be/abc"
        kar = next(s for s in songs if s["variant"] == "existing-karaoke")
        assert kar["is_existing_karaoke"]

        data = library.load_entry(g, "Yoasobi_-_Idol")
        assert data["lyrics"]["lyrics"][0]["words"][0]["word"] == "アイドル"
        assert data["tracks"]["vocal"].endswith("vocal.wav") and data["processing"]["cached"]

        for bad in ("../x", "_raw_temp", "a/../../b", "", "Queen_-_Bohemian/separations/reference", "x/y"):
            with pytest.raises(library.LibraryError):
                library.resolve_entry_dir(g, bad)

        library.delete_entry(g, "Queen_-_Bohemian/separations/existing-karaoke")
        assert (g / "Queen_-_Bohemian" / "vocal.wav").exists()
        library.delete_entry(g, "Queen_-_Bohemian")
        assert not (g / "Queen_-_Bohemian").exists()                      # nothing playable left -> folder tidied
        assert (g / "_raw_temp" / "vocal.wav").exists()                   # never touched
        assert {s["id"] for s in library.scan(g)} == {"Yoasobi_-_Idol"}


def test_library_corrupt_lyrics_file_still_playable():
    with tempfile.TemporaryDirectory() as tmp:
        g = Path(tmp)
        d = _song(g, "A_-_B", "B", "A", [{"word": "x", "start": 1, "end": 2}])
        (d / "lyrics.lyricsfile.yaml").write_text('title: "B"\nartist: "A"\nlyrics:\n{not json', encoding="utf-8")
        data = library.load_entry(g, "A_-_B")
        assert data["lyrics"]["lyrics"] == [] and data["warning"]


# ------------------------------------------------------------------ ui settings
def test_ui_settings_sanitize_and_defaults():
    out, bad = ui_settings.sanitize({"lineAnchor": 999, "lyricsStyle": "nope", "letterSync": "yes",
                                     "lineContextBefore": None, "lineSpacing": "1.5", "bogus": 1})
    assert out["lineAnchor"] == 90 and out["lyricsStyle"] == "stage" and out["letterSync"] is False
    assert out["lineContextBefore"] is None and out["lineSpacing"] == 1.5 and "bogus" not in out
    assert set(bad) == {"lyricsStyle", "letterSync"}
    assert ui_settings.sanitize("garbage")[0] == ui_settings.defaults()


def test_ui_settings_persist_and_survive_corruption(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "settings.json"
        monkeypatch.setattr(ui_settings, "_store", store_mod.JsonStore(path))
        assert not ui_settings.is_stored() and ui_settings.load() == ui_settings.defaults()
        merged = ui_settings.update({"forceRomanization": True, "lineAnchor": 30, "letterSync": True, "bad": 1})
        assert merged["forceRomanization"] and merged["lineAnchor"] == 30
        assert ui_settings.is_stored()
        again = ui_settings.load()                                          # "restart"
        assert again["forceRomanization"] and again["letterSync"] and again["lineAnchor"] == 30
        ui_settings.update({"lineAnchor": "abc"})                           # invalid patch keeps old value
        assert ui_settings.load()["lineAnchor"] == 30
        path.write_text("{ definitely not json", encoding="utf-8")
        assert ui_settings.load() == ui_settings.defaults()
        assert path.with_suffix(".json.corrupt").exists()                   # kept for manual recovery
        path.write_text(json.dumps({"ui": {"lineAnchor": 20, "lyricsMode": 7}}), encoding="utf-8")
        loaded = ui_settings.load()                                         # per-field fallback
        assert loaded["lineAnchor"] == 20 and loaded["lyricsMode"] == "word"


# ------------------------------------------------------------------ romanisation
def test_script_detection():
    assert scripts.detect_scripts("愛してる hello")[0:2] == ["Latin", "Japanese"] or "Japanese" in scripts.detect_scripts("愛してる")
    assert scripts.detect_scripts("你好") == ["Chinese"]
    assert scripts.detect_scripts("привет") == ["Cyrillic"] and scripts.detect_scripts("hello 123") == ["Latin"]


def test_attach_romanization_keeps_tokens_and_timing(monkeypatch):
    monkeypatch.setattr(scripts, "romanize", lambda w: {"愛": "ai", "привет": "privet"}.get(w))
    lines = [{"text": "愛 hi", "words": [{"word": "愛", "start": 1.0, "end": 2.0}, {"word": "hi", "start": 2, "end": 3}],
              "bg": {"words": [{"word": "привет", "start": 1, "end": 2}]}},
             {"text": "?", "words": [{"word": "未知", "start": 3, "end": 4}]}]
    stats = scripts.attach_romanization(lines)
    assert stats == {"words": 3, "romanized": 2, "missing": 1}
    w = lines[0]["words"]
    assert w[0] == {"word": "愛", "start": 1.0, "end": 2.0, "rom": "ai"} and "rom" not in w[1]
    assert lines[0]["bg"]["words"][0]["rom"] == "privet" and "rom" not in lines[1]["words"][0]
    assert scripts.romanize_words(["愛", "hi", "愛", "未知"]) == {"愛": "ai"}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
