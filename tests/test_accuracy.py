"""Maximum-accuracy word sync: audio verification of provider timing, consensus with an
independent alignment, audio-based candidate choice, CJK/Korean spacing, script handling.

Uses a synthetic "vocal stem" (tone bursts with sharp attacks at known times), so every
expectation is checkable without any model.

    python tests/test_accuracy.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from _stubs import install_stubs                                           # noqa: E402

install_stubs()

from backend.alignment.base import AlignerEngine, AlignmentContext        # noqa: E402
from backend.alignment.router import AlignmentRouter                      # noqa: E402
from backend.lyrics.alignment_check import syllables                      # noqa: E402
from backend.lyrics.models import LyricsLine, LyricsResult, LyricsWord, join_words  # noqa: E402
from backend.lyrics.postprocess import finalize_lines, lines_to_payload   # noqa: E402
from backend.lyrics.scripts import needs_romanization, romanize, split_words  # noqa: E402
from backend.lyrics.word_verify import (audio_timing_score, choose_candidate, consensus_merge,  # noqa: E402
                                        verify_provider_words)
from backend.lyrics.wordsync import merge_syllables                       # noqa: E402
from backend.pipeline_config import ProcessingConfig                      # noqa: E402
from backend.vocal_activity import VocalEnvelope                          # noqa: E402

SR = 16000
# one syllable burst every 0.5 s inside two phrases: 2.0-5.0 s and 8.0-11.0 s
TRUE_STARTS = [2.0 + 0.5 * k for k in range(6)] + [8.0 + 0.5 * k for k in range(6)]


def make_env() -> VocalEnvelope:
    x = np.random.RandomState(0).randn(SR * 14) * 1e-4
    t = np.arange(SR * 14) / SR
    for s in TRUE_STARTS:
        a, b = int(s * SR), int((s + 0.4) * SR)
        env_amp = np.minimum(1.0, (t[a:b] - s) / 0.01) * 0.4
        x[a:b] += env_amp * np.sin(2 * np.pi * 220 * t[a:b])
    return VocalEnvelope.from_samples(x.astype(np.float64), SR)


def line_from(starts, texts, shift=0.0, source_conf=1.0) -> LyricsLine:
    words = [LyricsWord(tx, round(s + shift, 3), round(s + shift + 0.4, 3), source_conf) for s, tx in zip(starts, texts)]
    return LyricsLine(" ".join(texts), words[0].start, words[-1].end, words=words)


def song(shift=0.0):
    return [line_from(TRUE_STARTS[:6], ["one", "two", "three", "four", "five", "six"], shift),
            line_from(TRUE_STARTS[6:], ["alpha", "beta", "gamma", "delta", "omega", "sigma"], shift)]


ENV = make_env()


def test_audio_score_separates_aligned_from_misplaced_timing():
    good, bad = audio_timing_score(song(), ENV), audio_timing_score(song(shift=0.25 + 0.5), ENV)
    assert good > 0.8 and bad < good - 0.2, (good, bad)
    assert audio_timing_score(song(), None) == 0.0


def test_verify_corrects_a_drifting_line_and_leaves_good_lines_alone():
    lines = song()
    lines[1] = line_from(TRUE_STARTS[6:], ["alpha", "beta", "gamma", "delta", "omega", "sigma"], shift=0.9)
    fixed, rep = verify_provider_words(lines, ENV)
    assert rep.after > rep.before + 0.05, rep.summary()
    assert abs(fixed[1].words[0].start - 8.0) < 0.6, fixed[1].words[0].start      # was 0.9 off
    assert fixed[0].words[0].start == lines[0].words[0].start and rep.kept >= 1


def test_consensus_takes_the_aligner_only_where_the_audio_agrees_with_it():
    provider = song()
    provider[0].words[3] = LyricsWord("four", 6.6, 7.0)                    # starts in silence
    aligned = [line_from(TRUE_STARTS[:6], [w.text for w in provider[0].words], source_conf=0.9),
               line_from(TRUE_STARTS[6:], [w.text for w in provider[1].words], source_conf=0.9)]
    merged, rep = consensus_merge(provider, aligned, ENV)
    assert abs(merged[0].words[3].start - TRUE_STARTS[3]) < 0.01 and rep.took_aligner == 1
    assert merged[1].words[0] is provider[1].words[0] and rep.agreement >= 10 / 12 - 1e-9
    # a bad aligner word never overrides a good provider word
    bad_aligned = [line_from(TRUE_STARTS[:6], [w.text for w in song()[0].words], shift=0.2, source_conf=0.9), aligned[1]]
    bad_aligned[0].words[2] = LyricsWord("three", 5.4, 5.8, 0.9)           # silence
    merged, _ = consensus_merge(song(), bad_aligned, ENV)
    assert abs(merged[0].words[2].start - TRUE_STARTS[2]) < 0.01


def mk(source, lines, word):
    return LyricsResult(source, "a", "b", lines=lines, is_word_synced=word, is_line_synced=True)


def test_candidate_choice_prefers_the_source_the_audio_supports():
    bad = mk("kugou", song(shift=2.6), True)                               # an entirely different edit
    good = mk("lyricsplus", song(), True)
    chosen, notes = choose_candidate([bad, good], ENV)
    assert chosen.source == "lyricsplus" and any("preferred" in n for n in notes)
    chosen, _ = choose_candidate([good, bad], ENV)
    assert chosen.source == "lyricsplus"                                   # top-ranked stays when it is fine
    plain = mk("lrclib", [LyricsLine(l.text, l.start, l.end) for l in song()], False)
    chosen, notes = choose_candidate([bad, plain], ENV)
    assert chosen.source in ("lrclib", "kugou")
    terrible = mk("kugou", song(shift=2.6), True)
    terrible2 = mk("kugou", [line_from([x + 1.3 for x in TRUE_STARTS[:6]], ["a", "b", "c", "d", "e", "f"]),
                             line_from([x + 1.3 for x in TRUE_STARTS[6:]], ["a", "b", "c", "d", "e", "f"])], True)
    chosen, _ = choose_candidate([terrible2, plain], ENV)
    assert chosen.source in ("lrclib", "kugou")


class FakeEngine(AlignerEngine):
    name = "mms_ctc"

    def __init__(self, truth):
        self.truth, self.calls = truth, []

    def align(self, lines, ctx):
        self.calls.append(any(l.words for l in lines))
        if any(l.words for l in lines):
            return lines                                                   # offset-check path: untouched
        return [LyricsLine(l.text, t.words[0].start, t.words[-1].end, words=list(t.words)) for l, t in zip(lines, self.truth)]


def test_router_cross_checks_provider_words_in_maximum_accuracy_only():
    provider = song()
    provider[1].words[2] = LyricsWord("gamma", 9.38, 9.7)                  # sung at 9.0: 0.38 s late, between two attacks
    for tier, expect_calls in ((2, [True, False]), (1, [True])):
        eng = FakeEngine(song())
        ctx = AlignmentContext(vocal_path="x", config=ProcessingConfig.from_value(tier), env=ENV)
        out = AlignmentRouter([], eng).align([LyricsLine(l.text, l.start, l.end, words=list(l.words)) for l in provider], ctx)
        assert eng.calls == expect_calls, (tier, eng.calls)
        assert out.quality is not None and out.quality > 0.7
        if tier == 2:
            assert abs(out.lines[1].words[2].start - TRUE_STARTS[8]) < 0.15     # pulled back to the sung position
            assert out.agreement is not None and "cross-check" in " ".join(out.engines_used)
        else:
            assert out.agreement is None


def test_tier_flags():
    fast, bal, mx = (ProcessingConfig.from_value(i) for i in (0, 1, 2))
    assert (fast.verify_provider_words, fast.cross_check_words, fast.compare_candidates) == (False, False, 1)
    assert (bal.verify_provider_words, bal.cross_check_words) == (True, False)
    assert (mx.verify_provider_words, mx.cross_check_words, mx.compare_candidates) == (True, True, 4)


# --------------------------------------------------------------- scripts & spacing ---
def test_cjk_and_korean_words_are_displayed_without_spurious_spaces():
    ko = merge_syllables([("사", 0.0, 0.2), ("랑", 0.2, 0.4), ("해 ", 0.4, 0.6), ("너", 0.8, 1.0), ("를", 1.0, 1.2)])
    assert [w.text for w in ko] == ["사", "랑", "해", "너", "를"]
    assert join_words(ko) == "사랑해 너를"
    zh = LyricsLine("我 爱 你", 0.0, 1.5, words=[LyricsWord("我", 0, .5), LyricsWord("爱", .5, 1), LyricsWord("你", 1, 1.5)])
    out = finalize_lines([zh], env=None, resegment=False)[0]
    assert out.text == "我爱你"
    payload = lines_to_payload([out])[0]["words"]
    assert payload[0].get("sp") is False and "sp" not in payload[2]
    lat = LyricsLine("hello world", 0.0, 1.0, words=[LyricsWord("hello", 0, .5), LyricsWord("world", .5, 1)])
    assert finalize_lines([lat], env=None, resegment=False)[0].text == "hello world"


def test_unspaced_scripts_are_split_per_character_and_non_latin_is_flagged():
    assert split_words("我爱你, hello 世界!") == ["我", "爱", "你,", "hello", "世", "界!"]
    assert split_words("さくら、咲いた") == ["さ", "く", "ら、", "咲", "い", "た"]
    assert split_words("привет мир") == ["привет", "мир"]
    assert needs_romanization("привет") and needs_romanization("사랑") and not needs_romanization("café")
    assert romanize("привет") in (None, "privet", "privyet")               # backend optional: never raises


def test_syllable_counts_for_non_latin_words():
    assert syllables("さくら") == 3 and syllables("사랑해") == 3 and syllables("привет") >= 2 and syllables("hello") == 2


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
