"""Offline tests for the lyric-timing code. No torch, no network, no models:
audio is synthesised and the CTC network is replaced by a fake that emits
spikes at known times.

    python tests/test_timing.py          (or: pytest tests)
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from backend.aligner import ForcedAligner, ctc_forced_align          # noqa: E402
from backend.lyrics.alignment_check import check_and_repair          # noqa: E402
from backend.lyrics.models import LyricsLine, LyricsWord             # noqa: E402
from backend.lyrics.postprocess import finalize_lines                # noqa: E402
from backend.lyrics.timing import (estimate_global_offset, estimate_words_envelope,   # noqa: E402
                                   extend_word_ends, line_activity_spans,
                                   refine_line_shifts, resegment_lines)
from backend.lyrics.wordsync import (decode_krc, encode_krc, merge_syllables,        # noqa: E402
                                     parse_krc, parse_yrc, timing_sanity)
from backend.vocal_activity import VocalEnvelope                      # noqa: E402

SR = 16000


def synth(segments, dur, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    x = rng.normal(0, 0.002, t.size)
    for s, e in segments:
        m = (t >= s) & (t < e)
        ramp = np.minimum(1.0, (t[m] - s) / 0.02) * np.minimum(1.0, (e - t[m]) / 0.03)
        x[m] += 0.25 * ramp * np.sin(2 * np.pi * 220 * t[m])
    return x.astype(np.float32)


# --------------------------------------------------------------------------- envelope

def test_envelope_finds_singing():
    segs = [(1.0, 2.5), (3.0, 4.0), (6.0, 8.0)]
    env = VocalEnvelope.from_samples(synth(segs, 10.0))
    for s, e in segs:
        assert env.voiced_fraction(s + 0.05, e - 0.05) > 0.97
    assert env.voiced_fraction(4.3, 5.8) < 0.03
    found = env.segments(0.25)
    assert len(found) == 3
    for (s, e), (fs, fe) in zip(segs, found):
        assert abs(fs - s) < 0.06 and abs(fe - e) < 0.08, (s, e, fs, fe)


def test_envelope_silent_stem_has_no_vocals():
    env = VocalEnvelope.from_samples(np.zeros(SR * 5, dtype=np.float32))
    assert not env.has_vocals


# --------------------------------------------------------------------------- word-level formats

def test_krc_roundtrip_and_parse():
    krc = ("[ti:Song]\n[language:e30=]\n"
           "[1000,2400]<0,300,0>Hel<300,200,0>lo <500,400,0>won<900,300,0>der<1200,500,0>ful \n"
           "[5000,1500]<0,500,0>World<500,600,0> (ooh)\n")
    lines = parse_krc(decode_krc(encode_krc(krc)))
    assert [l.text for l in lines] == ["Hello wonderful", "World (ooh)"]
    w = lines[0].words
    assert (w[0].text, w[0].start, w[0].end) == ("Hello", 1.0, 1.5)
    assert (w[1].text, w[1].start, w[1].end) == ("wonderful", 1.5, 2.7)
    assert lines[1].words[0].start == 5.0


def test_yrc_parse_with_parentheses_and_json_header():
    yrc = ('{"t":0,"c":[{"tx":"credit"}]}\n'
           '[16210,3460](16210,670,0)Hello (16880,500,0)there (17380,900,0)(ooh)\n')
    lines = parse_yrc(yrc)
    assert len(lines) == 1
    assert [w.text for w in lines[0].words] == ["Hello", "there", "(ooh)"]
    assert abs(lines[0].words[2].start - 17.38) < 1e-6


def test_cjk_units_stay_separate():
    ws = merge_syllables([("你", 0.0, 0.2), ("好", 0.2, 0.4), ("hel", 0.5, 0.6), ("lo ", 0.6, 0.8)])
    assert [w.text for w in ws] == ["你", "好", "hello"]


def test_timing_sanity_flags_garbage():
    good = [LyricsLine("a b c d", 0, 4, words=[LyricsWord(c, i, i + 0.9) for i, c in enumerate("abcd")])]
    assert timing_sanity(good) > 0.95
    bad = [LyricsLine("a b c d e f", 0, 1, words=[LyricsWord(c, i * 0.05, i * 0.05 + 0.04) for i, c in enumerate("abcdef")])]
    assert timing_sanity(bad) < 0.5


# --------------------------------------------------------------------------- offset correction

def _lines_for(segments, shift, words_per=4):
    return [LyricsLine(" ".join(["word"] * words_per), s + shift, e + shift) for s, e in segments]


def test_global_offset_recovered():
    segs = [(2.0, 5.0), (6.5, 9.0), (12.0, 15.5), (17.0, 20.0), (23.0, 26.0), (28.0, 31.5)]
    env = VocalEnvelope.from_samples(synth(segs, 35.0))
    lines = _lines_for(segs, shift=-1.3)             # provider is 1.3 s early
    est = estimate_global_offset(line_activity_spans(lines), env)
    assert est.confident and abs(est.offset - 1.3) < 0.08, est
    ok = estimate_global_offset(line_activity_spans(_lines_for(segs, 0.0)), env)
    assert not ok.confident or abs(ok.offset) < 0.1


def test_local_drift_is_followed():
    segs = [(2.0 + 5.0 * i, 5.0 + 5.0 * i) for i in range(8)]
    env = VocalEnvelope.from_samples(synth(segs, 45.0))
    drift = [0.1 * i for i in range(8)]               # provider gets progressively earlier
    lines = [LyricsLine("word word word word", s - d, e - d) for (s, e), d in zip(segs, drift)]
    spans = line_activity_spans(lines)
    shifts = refine_line_shifts(spans, env, 0.0)
    for sh, d in zip(shifts, drift):
        assert abs(sh - d) < 0.12, (shifts, drift)


# --------------------------------------------------------------------------- envelope-guided estimate

def test_estimate_follows_pause_not_fixed_speed():
    segs = [(1.0, 2.0), (3.2, 4.6)]                   # one line, breath/pause in the middle
    env = VocalEnvelope.from_samples(synth(segs, 8.0))
    words = estimate_words_envelope("hello again my friend", 1.0, 6.0, 6.0, env)
    assert words is not None
    starts = [w.start for w in words]
    assert abs(words[0].start - 1.0) < 0.08
    assert abs(words[-1].end - 4.6) < 0.1
    pause_words = [w for w in words if 2.05 < (w.start + w.end) / 2 < 3.15]
    assert not pause_words, f"a word was placed inside the pause: {words}"
    assert any(w.start >= 3.15 for w in words) and any(w.end <= 2.05 for w in words)
    assert all(b >= a for a, b in zip(starts, starts[1:]))


def test_estimate_none_without_singing():
    env = VocalEnvelope.from_samples(synth([(10.0, 12.0)], 14.0))
    assert estimate_words_envelope("some words here", 1.0, 3.0, 4.0, env) is None


# --------------------------------------------------------------------------- word ends / lines

def test_held_note_extends_but_pause_does_not():
    segs = [(1.0, 1.4), (1.4, 3.4), (4.6, 5.0)]
    env = VocalEnvelope.from_samples(synth(segs, 7.0))
    words = [LyricsWord("long", 1.0, 1.4), LyricsWord("held", 1.4, 1.6),
             LyricsWord("after", 4.6, 5.0)]
    extend_word_ends(words, env)
    assert abs(words[1].end - 3.4) < 0.12              # held through the sustained note
    assert words[1].end < 3.6                          # ... but not across the pause to 4.6


def test_resegment_splits_at_pause_and_merges_fragments():
    ws = [LyricsWord(t, s, s + 0.4) for t, s in
          [("one", 1.0), ("two", 1.5), ("three", 2.0), ("four", 4.0), ("five", 4.5), ("six", 5.0)]]
    out = resegment_lines([LyricsLine(" ".join(w.text for w in ws), 1.0, 5.4, words=ws)])
    assert [l.text for l in out] == ["one two three", "four five six"]

    frag = [LyricsLine("Oh", 1.0, 1.3, words=[LyricsWord("Oh", 1.0, 1.3)]),
            LyricsLine("baby I love you", 1.5, 3.5,
                       words=[LyricsWord(t, 1.5 + 0.4 * i, 1.8 + 0.4 * i) for i, t in enumerate("baby I love you".split())])]
    assert [l.text for l in resegment_lines(frag)] == ["Oh baby I love you"]


def test_finalize_end_to_end_with_env():
    segs = [(1.0, 2.2), (4.0, 6.0), (9.0, 11.0)]
    env = VocalEnvelope.from_samples(synth(segs, 13.0))
    lines = [LyricsLine("first line here", 1.0, 4.0), LyricsLine("second line is longer", 4.0, 9.0),
             LyricsLine("third", 9.0, None)]
    out = finalize_lines(lines, env=env)
    flat = [w for l in out for w in l.words]
    assert all(b.start >= a.start for a, b in zip(flat, flat[1:]))
    assert abs(flat[0].start - 1.0) < 0.1
    assert flat[-1].end <= 11.3
    # pause between 2.2 and 4.0 stays empty
    assert not [w for w in flat if 2.4 < w.start < 3.8]


# --------------------------------------------------------------------------- CTC

def _spike_emissions(T, C, spikes, p=0.92):
    lp = np.full((T, C), np.log((1 - p) / (C - 1)))
    lp[:, 0] = np.log(p)
    for frame, token in spikes:
        lp[frame, :] = np.log((1 - p) / (C - 1))
        lp[frame, token] = np.log(p)
    return lp


def test_ctc_forced_align_recovers_positions():
    targets = [3, 5, 5, 7]                            # note the repeat
    spikes = [(10, 3), (25, 5), (40, 5), (60, 7)]
    lp = _spike_emissions(80, 10, spikes)
    spans = ctc_forced_align(lp, targets, blank=0)
    assert [s[0] for s in spans] == [10, 25, 40, 60]
    assert all(s[2] > 0.8 for s in spans)


def test_ctc_too_short_raises():
    try:
        ctc_forced_align(np.zeros((3, 5)), [1, 2, 3, 4, 1], 0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


class FakeCTCAligner(ForcedAligner):
    """ForcedAligner whose network is replaced by spikes at known global times."""
    def __init__(self, truth_chars):
        self.sample_rate = 16000
        self.dictionary = {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz'")}
        self.dictionary["-"] = 0
        self.blank = 0
        self.truth = truth_chars                       # [(char, global_time)]

    def _emissions_long(self, samples):
        T = int(len(samples) / 320)
        spikes = [(int(round(t / 0.02)), self.dictionary[ch]) for ch, t in self.truth
                  if 0 <= int(round(t / 0.02)) < T]
        return _spike_emissions(T, 28, spikes)


def test_forced_aligner_end_to_end_with_wrong_provider_times():
    segs = [(2.0, 4.0), (5.0, 7.5), (10.0, 12.0), (13.0, 15.5), (18.0, 20.0), (21.0, 23.5)]
    texts = ["hello there", "my dear friend", "über niño señor", "take me home", "oh la la", "so long goodbye"]
    truth_words, truth_chars = [], []
    for (s, e), text in zip(segs, texts):
        words = text.split()
        step = (e - s) / len(words)
        for i, w in enumerate(words):
            ws, we = s + i * step, s + (i + 1) * step - 0.1
            truth_words.append((w, ws, we))
            norm = ForcedAligner._normalize_word(w)
            times = [ws + (we - ws) * (k + 0.5) / len(norm) for k in range(len(norm))]
            truth_chars.extend(zip(norm, times))
            truth_words[-1] = (w, times[0], times[-1])          # what a CTC aligner can observe

    wav = synth(segs, 26.0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "vocal.wav")
        from scipy.io import wavfile
        wavfile.write(path, SR, (wav * 32767).astype(np.int16))
        provider = [LyricsLine(t, s - 1.1, e - 1.1) for (s, e), t in zip(segs, texts)]   # 1.1 s early
        al = FakeCTCAligner(truth_chars)
        env = VocalEnvelope.from_file(path)
        out = al.align(path, provider, env=env)

    got = [w for l in out for w in l.words]
    assert len(got) == len(truth_words), (len(got), len(truth_words))
    for g, (txt, ws, we) in zip(got, truth_words):
        assert g.text == txt
        assert abs(g.start - ws) < 0.05, (txt, g.start, ws)


def test_normalize_handles_accents_and_specials():
    n = ForcedAligner._normalize_word
    assert n("Señor,") == "senor"
    assert n("Straße") == "strasse"
    assert n("Über!") == "uber"
    assert n("don't") == "don't"
    assert n("2024") == ""
    # Han is romanised for the CTC model when pykakasi/uroman is installed, otherwise unalignable
    assert n("你好") in ("", "nihao") or n("你好").isascii()


def test_degenerate_alignments_are_dropped():
    crushed = [LyricsWord(f"word{i}", 1.0 + 0.02 * i, 1.02 + 0.02 * i, 0.9) for i in range(8)]
    assert ForcedAligner._is_degenerate(crushed)
    healthy = [LyricsWord(f"word{i}", 1.0 + 0.7 * i, 1.6 + 0.7 * i, 0.8) for i in range(6)]
    assert not ForcedAligner._is_degenerate(healthy)
    low = [LyricsWord("a", 1.0, 1.5, 0.05), LyricsWord("b", 1.6, 2.0, 0.04)]
    assert ForcedAligner._is_degenerate(low)


def _sung_env(segments, dur):
    return VocalEnvelope.from_samples(synth(segments, dur))


def test_checker_repairs_crushed_pile_up():
    env = _sung_env([(1.0, 4.6)], 7.0)
    toks = "one two three four five six".split()
    starts = [1.0, 1.6, 2.2, 2.22, 2.24, 4.0]            # three/four/five piled up
    words = [LyricsWord(w, s, s + 0.3, 0.6) for w, s in zip(toks, starts)]
    line = LyricsLine(" ".join(toks), 1.0, 4.6, words=words)
    out, rep = check_and_repair([line], env, [(1.0, 4.6)])
    st = [w.start for w in out[0].words]
    assert rep.repaired == 1 and rep.flagged_words >= 2, rep
    assert all(b - a >= 0.29 for a, b in zip(st[1:], st[2:])), st      # pile-up spread out
    assert st[0] == 1.0 and st[1] == 1.6 and st[-1] == 4.0           # anchors untouched


def test_checker_moves_words_out_of_silence():
    env = _sung_env([(7.0, 10.0)], 12.0)
    toks = "a b c d".split()
    words = [LyricsWord("a", 7.0, 7.3, 0.7), LyricsWord("b", 7.7, 8.0, 0.7),
             LyricsWord("c", 5.5, 5.8, 0.6), LyricsWord("d", 5.8, 6.1, 0.6)]
    line = LyricsLine("a b c d", 7.0, 10.0, words=words)
    out, _ = check_and_repair([line], env, [(7.0, 10.0)])
    st = [w.start for w in out[0].words]
    assert all(7.0 <= x <= 10.0 for x in st), st
    assert all(b >= a for a, b in zip(st, st[1:])), st


def test_checker_leaves_good_alignment_alone():
    env = _sung_env([(1.0, 3.0), (3.4, 5.0)], 7.0)
    toks = "hello there my friend".split()
    words = [LyricsWord("hello", 1.0, 1.5, 0.8), LyricsWord("there", 1.6, 2.2, 0.8),
             LyricsWord("my", 3.4, 3.7, 0.8), LyricsWord("friend", 3.9, 4.6, 0.8)]
    line = LyricsLine(" ".join(toks), 1.0, 4.6, words=words)
    out, rep = check_and_repair([line], env, [(1.0, 4.6)])
    assert rep.clean == 1 and out[0] is line


def test_prior_keeps_repeated_chorus_in_place():
    """Same chorus twice, but the first one is silent in the audio: the second
    occurrence's words must not be dragged forward onto the first line's slot."""
    text = "take me home tonight"
    seg = (25.0, 27.5)
    words = text.split()
    step = (seg[1] - seg[0]) / len(words)
    truth = []
    for i, w in enumerate(words):
        ws, we = seg[0] + i * step, seg[0] + (i + 1) * step - 0.1
        norm = ForcedAligner._normalize_word(w)
        truth.extend(zip(norm, [ws + (we - ws) * (k + 0.5) / len(norm) for k in range(len(norm))]))
    wav = synth([seg], 32.0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "vocal.wav")
        from scipy.io import wavfile
        wavfile.write(path, SR, (wav * 32767).astype(np.int16))
        provider = [LyricsLine(text, 5.0, 8.0), LyricsLine(text, 25.0, 28.0)]
        out = FakeCTCAligner(truth).align(path, provider, env=VocalEnvelope.from_file(path))
    second = out[1].words
    assert second and abs(second[0].start - truth[0][1]) < 0.1, second
    assert not out[0].words or out[0].words[0].start < 12.0, out[0].words


def test_global_ctc_speed_for_a_full_song():
    import time
    T, L = 12000, 900
    rng = np.random.default_rng(0)
    targets = [int(x) for x in rng.integers(1, 28, L)]
    lp = np.full((T, 28), np.log(0.02))
    lp[:, 0] = np.log(0.9)
    frames = np.linspace(100, 11800, L).astype(int)
    for f, tok in zip(frames, targets):
        lp[f, :] = np.log(0.02)
        lp[f, tok] = np.log(0.9)
    lo = frames * 0.02 - 2.0
    hi = frames * 0.02 + 2.0
    t0 = time.time()
    spans = ctc_forced_align(lp, targets, 0, windows=(lo, hi))
    took = time.time() - t0
    assert took < 30, took
    err = np.abs(np.array([s[0] for s in spans]) - frames)
    assert np.percentile(err, 95) <= 1, err.max()
    print(f"      (full-song CTC: {T} frames x {L} tokens in {took:.1f}s)")


def test_guide_vocals_are_retimed_onto_the_karaoke_timeline():
    from backend.sync.audio_sync import TimeMap, warp_to_target
    sr = 8000
    ref = np.zeros((sr * 20, 2), dtype=np.float32)
    ref[int(5.0 * sr):int(5.1 * sr)] = 1.0                       # a click at 5 s in the studio vocals
    # the karaoke has a 3 s count-in: studio time t is karaoke time t + 3
    t = np.arange(0, 20.01, 0.2)
    out = warp_to_target(ref, sr, TimeMap(t, t + 3.0), target_seconds=26.0)
    assert out.shape == (26 * sr, 2)
    hit = np.flatnonzero(out[:, 0] > 0.5)
    assert abs(hit[0] / sr - 8.0) < 0.01 and abs((hit[-1] + 1) / sr - 8.1) < 0.01
    assert np.abs(out[:int(2.9 * sr)]).max() == 0.0               # count-in stays silent
    assert np.abs(out[int(23.2 * sr):]).max() == 0.0              # nothing after the studio vocals ended


def test_guide_vocals_fall_back_to_silence_without_a_trusted_map():
    sys.path.insert(0, os.path.dirname(__file__))
    from _stubs import install_stubs
    install_stubs()
    from backend.sync.audio_sync import SyncResult
    import importlib
    main = importlib.import_module("main")
    write = main.GlobalPipeline._write_guide_vocals
    assert write(None, None, "k.wav", "o.wav") is False
    assert write("v.wav", SyncResult(False), "k.wav", "o.wav") is False


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:                       # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if failed else 0)
