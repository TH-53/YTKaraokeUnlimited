"""Offline tests for the accuracy-tier / validation / routing / sync upgrade.
No torch, no network, no models.

    python tests/test_upgrade.py          (or: pytest tests)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from backend.alignment.base import AlignerEngine, AlignmentContext                   # noqa: E402
from backend.alignment.engines.external_fa import parse_textgrid_words              # noqa: E402
from backend.alignment.router import AlignmentRouter                                 # noqa: E402
from backend.alignment.stretch import enforce_onset_support                          # noqa: E402
from backend.lyrics.models import LyricsLine, LyricsResult, LyricsWord              # noqa: E402
from backend.lyrics.pipeline import LyricsPipeline                                   # noqa: E402
from backend.lyrics.providers.base import LyricsProvider                             # noqa: E402
from backend.lyrics.providers.musixmatch import MusixmatchProvider, parse_richsync   # noqa: E402
from backend.lyrics.providers.base import LyricsRequest                              # noqa: E402
from backend.lyrics.validation import guess_language, score_candidate                # noqa: E402
from backend.pipeline_config import AccuracyTier, ProcessingConfig, parse_tier       # noqa: E402
from backend.search.canonical import (CanonicalMetadataResolver, CanonicalTrack,     # noqa: E402
                                      VocalStyle, classify_vocal_style)
from backend.sync import compare_durations, map_lines, match_timelines              # noqa: E402
from backend.vocal_activity import VocalEnvelope                                     # noqa: E402

SR = 16000
ENGLISH = [LyricsLine("Is this the real life, is this just fantasy", 1.0, 4.5),
           LyricsLine("Caught in a landslide, no escape from reality", 6.0, 9.5)]


def result(source="lrclib", lines=None, duration=355.0, artist="Queen", title="Bohemian Rhapsody"):
    return LyricsResult(source, artist, title, lines=lines or ENGLISH, is_line_synced=True,
                        duration_hint=duration)


# ----------------------------------------------------------------- config ----
def test_tier_parsing_and_behaviour():
    assert parse_tier("max") == AccuracyTier.MAXIMUM and parse_tier(0) == AccuracyTier.FAST
    assert parse_tier(None) == AccuracyTier.BALANCED and parse_tier(99) == AccuracyTier.MAXIMUM
    fast, bal, mx = (ProcessingConfig.from_value(i) for i in (0, 1, 2))
    assert fast.early_exit and not fast.verify_against_original and fast.alignment_passes == 1
    assert not bal.verify_against_original and bal.use_singing_engines
    assert mx.verify_against_original and mx.alignment_passes == 2 and mx.use_heavy_asr
    assert "musixmatch" not in fast.providers and mx.providers[:3] == ("spotify", "netease", "musixmatch")


# ------------------------------------------------------------- validation ----
def test_arabic_lyrics_for_english_track_rejected():
    arabic = result("netease", [LyricsLine("أهلا بك في هذا العالم الكبير جدا", 1.0)])
    card = score_candidate(arabic, "Queen", "Bohemian Rhapsody", 355.0)
    assert card.rejected and "arabic" in card.reject_reason


def test_wrong_duration_rejected_and_close_one_kept():
    far = score_candidate(result(duration=400.0), "Queen", "Bohemian Rhapsody", 355.0)
    near = score_candidate(result(duration=356.0), "Queen", "Bohemian Rhapsody", 355.0)
    assert far.rejected and not near.rejected and near.total > 0.9


def test_lyrics_running_past_track_end_is_rejected():
    lines = [LyricsLine("la la la la la la la", 1.0), LyricsLine("na na na na na na na", 400.0)]
    r = LyricsResult("x", "Queen", "Bohemian Rhapsody", lines=lines, is_line_synced=True)
    assert score_candidate(r, "Queen", "Bohemian Rhapsody", 355.0).rejected


def test_audio_language_can_vouch_for_foreign_lyrics():
    ko = result("netease", [LyricsLine("오빤 강남스타일 강남스타일 낮에는 따사로운", 1.0)], duration=219.0,
                artist="PSY", title="Gangnam Style")
    assert score_candidate(ko, "PSY", "Gangnam Style", 219.0).rejected
    assert not score_candidate(ko, "PSY", "Gangnam Style", 219.0, audio_language="ko").rejected


def test_stopword_language_guess():
    en = "the night is dark and i am all alone with you in my heart that is for me and all of the world"
    assert guess_language(en) == "en" and guess_language("too short") is None


class _Fake(LyricsProvider):
    def __init__(self, name, res):
        self.name, self.res = name, res

    def fetch(self, request):
        return self.res


def test_pipeline_prefers_valid_over_wrong_language():
    pl = LyricsPipeline(spotify_enabled=False)
    pl.providers = [_Fake("netease", result("netease", [LyricsLine("أهلا بك في هذا العالم الكبير جدا", 1.0)])),
                    _Fake("lrclib", result())]
    best = pl.fetch("Queen", "Bohemian Rhapsody", 355.0, config=ProcessingConfig.from_value(1),
                    canonical=CanonicalTrack("Queen", "Bohemian Rhapsody", duration=355.0))
    assert best is not None and best.source == "lrclib"


def test_pipeline_uses_canonical_duration_over_requested():
    pl = LyricsPipeline(spotify_enabled=False)
    pl.providers = [_Fake("lrclib", result(duration=355.0))]
    # the request says 420 s (a karaoke upload) but the studio track is 355 s
    best = pl.fetch("Queen", "Bohemian Rhapsody", 420.0, config=ProcessingConfig.from_value(1),
                    canonical=CanonicalTrack("Queen", "Bohemian Rhapsody", duration=355.0))
    assert best is not None


def test_fast_tier_skips_heavy_providers():
    called = []

    class Rec(_Fake):
        def fetch(self, request):
            called.append(self.name)
            return self.res

    pl = LyricsPipeline(spotify_enabled=False)
    pl.providers = [Rec("lrclib", result()), Rec("musixmatch", result("musixmatch")), Rec("kugou", result("kugou"))]
    pl.fetch("Queen", "Bohemian Rhapsody", 355.0, config=ProcessingConfig.from_value(0))
    assert called == ["lrclib"]


# ---------------------------------------------------------------- canonical ----
def test_canonical_scoring_and_style():
    good = {"title": "Bohemian Rhapsody", "artists": [{"name": "Queen"}], "duration_seconds": 355, "videoId": "x"}
    karaoke = {"title": "Bohemian Rhapsody (Karaoke Version)", "artists": [{"name": "Queen"}], "duration_seconds": 355}
    assert CanonicalMetadataResolver.score_item(good, "Queen", "Bohemian Rhapsody", 354) > 0.9
    assert CanonicalMetadataResolver.score_item(karaoke, "Queen", "Bohemian Rhapsody", 354) == 0.0
    assert classify_vocal_style(["death metal"]) == VocalStyle.EXTREME
    assert classify_vocal_style(["heavy metal"]) == VocalStyle.SINGING
    assert classify_vocal_style(["hip hop"]) == VocalStyle.RAP
    assert classify_vocal_style(["grunge", "rock"]) == VocalStyle.SINGING


def test_duration_gate():
    assert compare_durations(355, 358, 6).ok and not compare_durations(355, 400, 6).ok
    assert compare_durations(None, 400, 6).ok


# ---------------------------------------------------------------- providers ----
def test_musixmatch_richsync_and_response():
    body = json.dumps([{"ts": 10.0, "te": 13.0, "x": "She eyes me",
                        "l": [{"c": "She", "o": 0}, {"c": " ", "o": 0.5}, {"c": "eyes", "o": 0.6},
                              {"c": " ", "o": 1.4}, {"c": "me", "o": 1.5}]}])
    line = parse_richsync(body)[0]
    assert [w.text for w in line.words] == ["She", "eyes", "me"] and line.words[2].end == 13.0
    payload = {"message": {"body": {"macro_calls": {
        "matcher.track.get": {"message": {"body": {"track": {"track_name": "X", "artist_name": "Y", "track_length": 200}}}},
        "track.richsync.get": {"message": {"body": {"richsync": {"richsync_body": body}}}}}}}}
    res = MusixmatchProvider().parse_response(payload, LyricsRequest("Y", "X"))
    assert res.is_word_synced and res.duration_hint == 200.0


def test_textgrid_parser():
    tg = '''item [1]:
        class = "IntervalTier"
        name = "words"
        intervals [1]:
            xmin = 0
            xmax = 0.5
            text = "SP"
        intervals [2]:
            xmin = 0.5
            xmax = 1.25
            text = "she"
    item [2]:
        name = "phones"
        intervals [1]:
            xmin = 0
            xmax = 1
            text = "sh"
    '''
    assert parse_textgrid_words(tg) == [(0.5, 1.25, "she")]


# ------------------------------------------------------------------- router ----
class _Engine(AlignerEngine):
    def __init__(self, name, fn=None, available=True, styles=None, languages=None):
        self.name, self._fn, self._av = name, fn, available
        self.styles, self.languages = styles, languages
        self.calls = 0

    def is_available(self):
        return self._av

    def align(self, lines, ctx):
        self.calls += 1
        if self._fn is None:
            raise RuntimeError("boom")
        return self._fn(lines)


def _wordify(offset=0.0):
    def fn(lines):
        out = []
        for l in lines:
            ws = [LyricsWord(t, l.start + offset + 0.3 * k, l.start + offset + 0.3 * k + 0.25)
                  for k, t in enumerate(l.text.split())]
            out.append(LyricsLine(l.text, l.start, l.start + 3, words=ws))
        return out
    return fn


def _ctx(tier, style=VocalStyle.SINGING, language="en"):
    return AlignmentContext(vocal_path="x.wav", config=ProcessingConfig.from_value(tier), style=style,
                            language=language, env=None)


def test_router_plans_by_tier_style_and_language():
    mms, sofa, fire = _Engine("mms_ctc", _wordify()), _Engine("sofa", _wordify(), languages={"en"}), \
        _Engine("firered", _wordify(), styles={VocalStyle.EXTREME})
    r = AlignmentRouter([sofa, fire, mms], fallback=mms)
    names = lambda ctx: [e.name for e in r.plan(ctx)]
    assert names(_ctx(0)) == ["mms_ctc"]
    assert names(_ctx(1)) == ["mms_ctc", "sofa"]                     # MMS first, SOFA fills gaps
    assert names(_ctx(2, VocalStyle.EXTREME)) == ["firered", "mms_ctc", "sofa"]
    assert names(_ctx(1, language="de")) == ["mms_ctc"]            # SOFA model is English-only here
    assert names(_ctx(1, VocalStyle.RAP)) == ["mms_ctc"]
    preferred = _ctx(1)
    preferred.preferred_engine = "sofa"                              # Settings -> Word alignment: SOFA
    assert names(preferred) == ["sofa", "mms_ctc"]


def test_router_falls_back_when_engine_crashes_or_missing():
    mms = _Engine("mms_ctc", _wordify())
    broken, absent = _Engine("sofa", None), _Engine("hubertfa", _wordify(), available=False)
    r = AlignmentRouter([broken, absent, mms], fallback=mms)
    ctx = _ctx(1)
    ctx.preferred_engine = "sofa"                  # make the crashing engine the primary one
    out = r.align(list(ENGLISH), ctx)
    assert out.engines_used == ["mms_ctc"] and any("sofa failed" in n for n in out.notes)
    assert out.lines[0].words


def test_router_fills_lines_the_primary_engine_could_not_place():
    # MMS leaves line 2 without words (degenerate); SOFA is asked for exactly that line
    def mms_fn(lines):
        out = _wordify()(lines)
        out[1] = lines[1]
        return out
    seen = {}

    class _Sofa(_Engine):
        def align(self, lines, ctx):
            seen["focus"] = ctx.focus_lines
            return super().align(lines, ctx)

    mms, sofa = _Engine("mms_ctc", mms_fn), _Sofa("sofa", _wordify(offset=0.05), languages={"en"})
    out = AlignmentRouter([sofa, mms], fallback=mms).align(list(ENGLISH), _ctx(1))
    assert out.engines_used == ["mms_ctc", "sofa(filled 1)"]
    assert seen["focus"] == frozenset({1})
    assert out.lines[0].words[0].start == ENGLISH[0].start              # primary kept where it worked
    assert abs(out.lines[1].words[0].start - (ENGLISH[1].start + 0.05)) < 1e-6


def test_router_does_not_call_gap_fillers_when_nothing_is_missing():
    mms, sofa = _Engine("mms_ctc", _wordify()), _Engine("sofa", _wordify(), languages={"en"})
    out = AlignmentRouter([sofa, mms], fallback=mms).align(list(ENGLISH), _ctx(2))
    assert out.engines_used == ["mms_ctc"] and sofa.calls == 0


def test_router_skips_alignment_for_word_synced_lines():
    mms = _Engine("mms_ctc", lambda lines: lines)
    sofa = _Engine("sofa", _wordify(), languages={"en"})
    lines = [LyricsLine("a b", 1.0, 2.0, words=[LyricsWord("a", 1, 1.4), LyricsWord("b", 1.5, 2)])]
    out = AlignmentRouter([sofa, mms], fallback=mms).align(lines, _ctx(1))
    assert sofa.calls == 0 and mms.calls == 1


# ------------------------------------------------------------- stretch fix ----
def _env_with_voice(segments, dur=40.0, attacks=()):
    """Sine 'singing' in the given segments; each attack is a short amplitude dip
    (a consonant) followed by a loud restart -- what a new syllable inside a
    held vowel looks like to the energy-rise onset detector."""
    t = np.arange(int(dur * SR)) / SR
    amp = np.zeros_like(t)
    for a, b in segments:
        amp[(t >= a) & (t < b)] = 0.3
    for at in attacks:
        amp[(t >= at - 0.10) & (t < at)] = np.minimum(amp[(t >= at - 0.10) & (t < at)], 0.02)
        amp[(t >= at) & (t < at + 0.30)] = np.where(amp[(t >= at) & (t < at + 0.30)] > 0, 0.45, 0.0)
    x = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    x += np.random.default_rng(0).normal(0, 0.002, t.size).astype(np.float32)
    return VocalEnvelope.from_samples(x)


def test_stretch_fix_moves_start_that_is_inside_a_held_note():
    # one held note 2.0-5.0 s; the next syllable really starts at 4.2 s (attack), aligner said 2.6
    env = _env_with_voice([(2.0, 5.0), (5.8, 7.0)], attacks=(2.0, 4.2, 5.8))
    words = [LyricsWord("eyes", 2.0, 2.3), LyricsWord("me", 2.6, 2.9), LyricsWord("like", 5.8, 6.2)]
    lines = [LyricsLine("eyes me like", 2.0, 6.2, words=words)]
    out, rep = enforce_onset_support(lines, env)
    w = out[0].words
    assert rep.shifted_starts == 1 and 4.0 <= w[1].start <= 4.4, (rep, w[1].start)
    assert w[0].end >= w[1].start - 1e-6                 # the held note rings until the next one starts
    assert abs(w[2].start - 5.8) < 1e-6


def test_stretch_fix_leaves_supported_starts_alone():
    env = _env_with_voice([(2.0, 3.0), (3.4, 4.4)], attacks=(2.0, 3.4))
    words = [LyricsWord("a", 2.0, 2.6), LyricsWord("b", 3.4, 4.0)]
    out, rep = enforce_onset_support([LyricsLine("a b", 2.0, 4.0, words=words)], env)
    assert rep.shifted_starts == 0 and out[0].words[1].start == 3.4


def test_sofa_clips_end_at_a_quiet_point_instead_of_inside_the_next_line():
    # line 1 sung 1.0-3.4, line 2 from 4.0; the provider says line 2 starts at 4.2 (late)
    from backend.alignment.engines.external_fa import SOFAEngine
    env = _env_with_voice([(1.0, 3.4), (4.0, 6.5)], dur=10.0)
    lines = [LyricsLine("one two three", 1.0, None), LyricsLine("four five six", 4.2, None)]
    jobs = [(0, "one two three", ["one", "two", "three"]), (1, "four five six", ["four", "five", "six"])]
    b = SOFAEngine()._clip_bounds(lines, jobs, env, 10.0)
    assert b[0][1] <= 4.0 + SOFAEngine.PAD + 0.05, b       # never runs into line 2's singing
    assert b[1][0] <= 4.0, b                                # line 2's clip catches its early start
    assert b[0][0] <= 1.0 and b[1][1] >= 6.5


def test_held_note_end_ignores_quiet_reverb_tail():
    from backend.lyrics.timing import sustain_end
    t = np.arange(int(6.0 * SR)) / SR
    amp = np.where((t >= 1.0) & (t < 2.5), 0.3, 0.0)
    amp = np.where((t >= 2.5) & (t < 4.0), 0.012, amp)       # -28 dB tail: reverb / bleed, still "voiced"
    x = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    x += np.random.default_rng(1).normal(0, 0.0005, t.size).astype(np.float32)
    env = VocalEnvelope.from_samples(x)
    assert env.voiced_run_end(2.0, 6.0) > 3.5                 # the plain mask follows the tail ...
    end = sustain_end(env, LyricsWord("hold", 1.0, 2.0), 6.0)
    assert 2.4 <= end <= 2.7, end                             # ... the held note stops with the singer


# --------------------------------------------------------------------- sync ----
def _song(dur, seed):
    r = np.random.default_rng(seed)
    parts = []
    for _ in range(int(dur / 0.5)):
        f = 220 * 2 ** (r.integers(0, 24) / 12)
        t = np.arange(int(0.5 * SR)) / SR
        parts.append(0.3 * np.sin(2 * np.pi * f * t) + 0.15 * np.sin(4 * np.pi * f * t))
    return np.concatenate(parts).astype(np.float32)


def test_sync_maps_extended_intro_and_outro():
    orig = _song(100, 5)
    kar = np.concatenate([np.zeros(8 * SR, dtype=np.float32), orig, _song(12, 9)])
    res = match_timelines(orig, kar)
    assert res.ok, res.notes
    for t in (10, 40, 75, 95):
        assert abs(res.tmap(t) - (t + 8)) < 0.45, (t, res.tmap(t))
    lines = [LyricsLine("x y", 20.0, 22.0, words=[LyricsWord("x", 20.0, 21.0), LyricsWord("y", 21.0, 22.0)])]
    assert res.line_reliability(lines) == 1.0
    mapped = map_lines(lines, res.tmap)
    assert abs(mapped[0].words[1].start - 29.0) < 0.5


def test_sync_rejects_different_music():
    res = match_timelines(_song(80, 1), _song(80, 2))
    assert not res.ok


def test_sync_flags_changed_arrangement():
    orig = _song(100, 5)
    kar = np.concatenate([orig[:40 * SR], _song(25, 7), orig[40 * SR:]])      # extra 25 s section in the middle
    res = match_timelines(orig, kar)
    # still mappable, but lines sitting around the inserted part are not at normal speed
    around = [LyricsLine("a", 38.0, 44.0)]
    assert res.line_reliability(around) < 1.0 or not res.ok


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
