"""Tests for the Metrolist-style word-by-word lyrics fetching: enhanced LRC / Lyricsfile parsers,
LRCLIB word-synced records, Unison + LyricsPlus providers, the parallel "prefer word-synced"
pipeline (early stop, grace window) and the stored-order migration.

    python tests/test_metrolist.py
"""
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from _stubs import install_stubs                                           # noqa: E402

install_stubs()

import requests                                                            # noqa: E402

from backend import user_settings                                          # noqa: E402
from backend.lyrics.models import LyricsLine, LyricsResult, LyricsWord    # noqa: E402
from backend.lyrics.pipeline import LyricsPipeline, LyricsPrefs           # noqa: E402
from backend.lyrics.providers.base import LyricsProvider, LyricsRequest   # noqa: E402
from backend.lyrics.providers.lrclib import LRCLibProvider                # noqa: E402
from backend.lyrics.providers.lyricsplus import LyricsPlusProvider        # noqa: E402
from backend.lyrics.providers.unison import UnisonProvider                # noqa: E402
from backend.lyrics.wordsync import parse_enhanced_lrc, parse_lyricsfile  # noqa: E402
from backend.pipeline_config import ProcessingConfig                      # noqa: E402
from backend.setup import store                                           # noqa: E402

LYRICSFILE = """version: '1.0'
lines:
  - text: 'Is this the real life'
    start_ms: 1000
    end_ms: 4000
    words:
      - text: 'Is '
        start_ms: 1000
        end_ms: 1400
      - text: 'this '
        start_ms: 1400
      - text: 'the '
        start_ms: 2000
        end_ms: 2300
      - text: 'real '
        start_ms: 2300
        end_ms: 3000
      - text: 'life'
        start_ms: 3000
        end_ms: 4000
  - text: 'Is this just fantasy'
    start_ms: 5000
    end_ms: 8000
    words:
      - {text: 'Is ', start_ms: 5000, end_ms: 5400}
      - {text: 'this ', start_ms: 5400, end_ms: 6000}
      - {text: 'just ', start_ms: 6000, end_ms: 6800}
      - {text: 'fantasy', start_ms: 6800, end_ms: 8000}
"""
SYNCED = "[00:01.00]Is this the real life\n[00:05.00]Is this just fantasy"
ELRC = ("[00:01.00]<00:01.00>Is <00:01.40>this <00:02.00>the <00:02.30>real <00:03.00>life<00:04.00>\n"
        "[00:05.00]<00:05.00>Is <00:05.40>this <00:06.00>just <00:06.80>fantasy<00:08.00>")


class Resp:
    def __init__(self, payload, status=200):
        self.status_code = status
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self._p = payload

    def json(self):
        return self._p if not isinstance(self._p, str) else json.loads(self._p)


def patched_get(handler):
    class _Ctx:
        def __enter__(self):
            self.old = requests.get
            requests.get = handler
        def __exit__(self, *a):
            requests.get = self.old
    return _Ctx()


# ------------------------------------------------------------------ parsers -------
def test_enhanced_lrc_words_syllables_agents_and_line_only():
    lines = parse_enhanced_lrc("[00:12.00]<00:12.00>Hel<00:12.30>lo <00:12.60>world<00:13.00>\n"
                               "[00:14.00]plain line\n[00:16.00]v2: <00:16.00>Yeah <00:16.40>yeah")
    assert [l.text for l in lines] == ["Hello world", "plain line", "Yeah yeah"]
    assert [(w.text, w.start, w.end) for w in lines[0].words] == [("Hello", 12.0, 12.6), ("world", 12.6, 13.0)]
    assert lines[1].words == [] and lines[2].agent == "v2" and lines[1].end == 16.0


def test_lyricsfile_parses_flow_style_and_fills_missing_end():
    lines = parse_lyricsfile(LYRICSFILE)
    assert len(lines) == 2 and [w.text for w in lines[0].words] == ["Is", "this", "the", "real", "life"]
    assert lines[0].words[1].end == 2.0                       # end_ms missing -> next word's start
    assert lines[1].words[-1].end == 8.0
    assert parse_lyricsfile("::: not yaml :::\n\t-") == [] and parse_lyricsfile("lines: 3") == []


# ------------------------------------------------------------------ providers -----
def test_lrclib_uses_word_synced_lyricsfile_and_prefers_such_records():
    plain = {"id": 1, "trackName": "Bohemian Rhapsody", "artistName": "Queen", "duration": 355, "syncedLyrics": SYNCED}
    rich = {"id": 2, "trackName": "Bohemian Rhapsody", "artistName": "Queen", "duration": 355,
            "syncedLyrics": SYNCED, "lyricsfile": LYRICSFILE, "hasWordSync": True}

    def handler(url, params=None, timeout=0, headers=None):
        return Resp([plain, rich] if url.endswith("/search") else [])
    with patched_get(handler):
        out = LRCLibProvider().fetch(LyricsRequest("Queen", "Bohemian Rhapsody", 355.0))
    assert out.is_word_synced and out.lines[0].words[0].text == "Is"

    def line_only(url, params=None, timeout=0, headers=None):
        return Resp([plain] if url.endswith("/search") else [])
    with patched_get(line_only):
        out = LRCLibProvider().fetch(LyricsRequest("Queen", "Bohemian Rhapsody", 355.0))
    assert out.is_line_synced and not out.is_word_synced

    elrc = dict(plain, syncedLyrics=ELRC)                      # enhanced-LRC tags inside syncedLyrics
    with patched_get(lambda url, params=None, timeout=0, headers=None: Resp([elrc] if url.endswith("/search") else [])):
        out = LRCLibProvider().fetch(LyricsRequest("Queen", "Bohemian Rhapsody", 355.0))
    assert out.is_word_synced and len(out.lines[1].words) == 4


def test_unison_looks_up_video_id_first_and_parses_ttml_or_elrc():
    calls = []
    ttml = ('<tt xmlns="http://www.w3.org/ns/ttml"><body><div>'
            '<p begin="0:01.000" end="0:04.000"><span begin="0:01.000" end="0:02.000">Is </span>'
            '<span begin="0:02.000" end="0:04.000">this</span></p></div></body></tt>')

    def handler(url, params=None, timeout=0, headers=None):
        calls.append(dict(params))
        return Resp({"data": {"format": "ttml", "lyrics": ttml}}) if "videoId" in params else Resp({}, 404)
    with patched_get(handler):
        out = UnisonProvider().fetch(LyricsRequest("Queen", "Bohemian Rhapsody", 355.0, video_id="fJ9rUzIMcZQ"))
    assert calls[0] == {"videoId": "fJ9rUzIMcZQ"} and len(calls) == 1          # id hit is final
    assert out.is_word_synced and [w.text for w in out.lines[0].words] == ["Is", "this"]

    def only_metadata(url, params=None, timeout=0, headers=None):
        calls.append(dict(params))
        return Resp({"format": "elrc", "lyrics": ELRC}) if "song" in params else Resp({}, 404)
    calls.clear()
    with patched_get(only_metadata):
        out = UnisonProvider().fetch(LyricsRequest("Queen", "Bohemian Rhapsody", 355.0, video_id="x"))
    assert "videoId" in calls[0] and "song" in calls[1] and out.is_word_synced
    with patched_get(lambda *a, **k: Resp("", 404)):
        assert UnisonProvider().fetch(LyricsRequest("Queen", "Bohemian Rhapsody", 355.0)) is None


def test_lyricsplus_parses_syllables_backing_vocals_and_line_type():
    body = {"type": "Word", "lyrics": [
        {"time": 1000, "duration": 3000, "text": "Is this", "element": {"singer": "v1"}, "syllabus": [
            {"time": 1000, "duration": 400, "text": "Is "}, {"time": 1400, "duration": 300, "text": "th"},
            {"time": 1700, "duration": 300, "text": "is "}, {"time": 2500, "duration": 500, "text": "(ooh)", "isBackground": True}]},
        {"time": 5000, "duration": 3000, "text": "Is this just fantasy", "syllabus": []}]}
    with patched_get(lambda url, params=None, timeout=0, headers=None: Resp(body)):
        out = LyricsPlusProvider().fetch(LyricsRequest("Queen", "Bohemian Rhapsody", 355.0))
    l0, l1 = out.lines
    assert [w.text for w in l0.words] == ["Is", "this"] and l0.agent == "v1"
    assert [w.text for w in l0.bg_words] == ["ooh"] and l1.words == []
    assert not out.is_word_synced                              # only 1 of 2 lines is word-timed


# ------------------------------------------------------------------ pipeline ------
def mk(source, word):
    lines = [LyricsLine("Is this the real life", 1.0, 4.0), LyricsLine("Is this just fantasy", 5.0, 8.0),
             LyricsLine("Caught in a landslide", 9.0, 12.0), LyricsLine("No escape from reality", 13.0, 16.0)]
    if word:
        for l in lines:
            l.words = [LyricsWord(t, l.start + 0.4 * k, l.start + 0.4 * k + 0.35) for k, t in enumerate(l.text.split())]
    return LyricsResult(source, "Queen", "Bohemian Rhapsody", lines=lines, is_line_synced=True,
                        is_word_synced=word, duration_hint=355.0)


class Slow(LyricsProvider):
    def __init__(self, name, result, delay=0.0):
        self.name, self.result, self.delay = name, result, delay

    def fetch(self, request):
        time.sleep(self.delay)
        return self.result


def run(providers, tier=1, prefs=None):
    pl = LyricsPipeline(spotify_enabled=False)
    pl.providers = list(providers)
    t0 = time.monotonic()
    rep = pl.fetch_report("Queen", "Bohemian Rhapsody", 355.0, config=ProcessingConfig.from_value(tier), prefs=prefs)
    return rep, time.monotonic() - t0


def test_word_synced_hit_ends_the_query_when_nothing_pending_can_outrank_it():
    rep, took = run([Slow("betterlyric", mk("betterlyric", True)), Slow("lrclib", mk("lrclib", False), 2.0)],
                    prefs=LyricsPrefs(order=["betterlyric", "lrclib"]))
    assert rep.result.source == "betterlyric" and rep.word_synced and took < 1.0
    assert rep.attempts[0]["sync"] == "word"


def test_query_waits_for_a_higher_priority_provider_that_is_still_running():
    rep, took = run([Slow("lyricsplus", mk("lyricsplus", True), 0.4), Slow("kugou", mk("kugou", True))],
                    prefs=LyricsPrefs(order=["lyricsplus", "kugou"]))
    assert rep.result.source == "lyricsplus" and took >= 0.35               # kugou must not cut the line


def test_without_any_word_timing_the_best_line_synced_result_wins_for_local_alignment():
    rep, _ = run([Slow("lrclib", mk("lrclib", False)), Slow("netease", None)])
    assert rep.result.source == "lrclib" and not rep.word_synced


def test_fast_tier_gives_a_quick_line_hit_a_short_grace_window_for_word_sync():
    prefs = LyricsPrefs(order=["lrclib", "lyricsplus"], word_sync_grace=1.5)
    rep, _ = run([Slow("lrclib", mk("lrclib", False)), Slow("lyricsplus", mk("lyricsplus", True), 0.3)], tier=0, prefs=prefs)
    assert rep.result.source == "lyricsplus"                               # upgrade arrived inside the grace window
    prefs = LyricsPrefs(order=["lrclib", "lyricsplus"], word_sync_grace=0.2)
    rep, took = run([Slow("lrclib", mk("lrclib", False)), Slow("lyricsplus", mk("lyricsplus", True), 2.0)], tier=0, prefs=prefs)
    assert rep.result.source == "lrclib" and took < 1.2                    # too slow -> keep the line-synced hit


def test_preference_off_keeps_plain_order_semantics():
    rep, _ = run([Slow("lrclib", mk("lrclib", False)), Slow("kugou", mk("kugou", True))],
                 prefs=LyricsPrefs(order=["lrclib", "kugou"], prefer_word_synced=False))
    assert rep.result.source == "lrclib"


# ------------------------------------------------------------------ settings ------
def test_stored_order_gets_new_sources_after_betterlyric_once():
    with tempfile.TemporaryDirectory() as tmp:
        store.settings.path = Path(tmp) / "s.json"
        store.settings.set("lyrics_provider_order", ["spotify", "netease", "musixmatch", "betterlyric", "kugou", "lrclib",
                                                     "simpmusic", "youtube_subtitles"])
        order = user_settings.lyrics_prefs().order
        assert order[:6] == ["spotify", "netease", "musixmatch", "betterlyric", "unison", "lyricsplus"] or \
            order[3:6] == ["betterlyric", "lyricsplus", "unison"] or order[3:6] == ["betterlyric", "unison", "lyricsplus"]
        assert order.index("betterlyric") + 1 == min(order.index("lyricsplus"), order.index("unison"))
        assert store.settings.get("lyrics_order_version") == 2
        order[0], order[1] = order[1], order[0]                             # a later manual change must stick
        store.settings.set("lyrics_provider_order", order)
        assert user_settings.lyrics_prefs().order == order
        payload = user_settings.payload()
        assert payload["recommended_order"][0] == "betterlyric"
        flags = {p["id"]: p["word_sync"] for p in payload["lyrics_providers"]}
        assert flags["lyricsplus"] and flags["unison"] and not flags["simpmusic"] and not flags["youtube_subtitles"]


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
