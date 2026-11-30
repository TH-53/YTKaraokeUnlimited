# src/backend/aligner.py
"""
Word-level alignment, in three tiers of decreasing reliability:

  1. Already word-synced (BetterLyric TTML / Musixmatch rich-sync): nothing to
     align, the providers already gave us per-word timestamps. Handled in
     GlobalPipeline before this module is even touched.

  2. ForcedAligner: we KNOW the correct lyrics text (from LRCLIB/SimpMusic/
     KuGou/Spotify line-sync or a YT transcript), we just don't know exactly
     when each word is sung. This is a forced-alignment problem, not a
     speech-recognition problem -- we align known text to audio via CTC
     (torchaudio's MMS forced-aligner), which is far more reliable than
     transcribing freely, since a free transcription can mishear/hallucinate
     words entirely. This replaces the old approach of just trusting raw
     Whisper output as if it were the lyrics.

  3. WhisperAligner: no lyrics text exists anywhere (every providers in the
     fallback chain missed). Only now do we fall back to genuinely free
     transcription of the isolated vocal stem.

WhisperTextAligner sits between 2 and 3: if the CTC forced aligner fails for
some reason (language not covered by the MMS model, corrupted audio, etc.)
but we still have real lyrics text AND a Whisper word-timestamp transcription,
we align the two word sequences with a text diff instead of trusting either
one alone -- known lyric words borrow timestamps from whichever Whisper word
they best match, and the (hopefully few) unmatched stretches get their
timestamps interpolated from their neighbors rather than dropped.

--- Windowing (this file's main fix) ---------------------------------------

`ForcedAligner` used to run torchaudio's MMS_FA (a wav2vec2-CTC model) over
an ENTIRE song in a single forward pass -- a 3-5 minute waveform. That model
family is built and (per its own maintainers' guidance/ports) evaluated on
short clips -- tens of seconds, not minutes -- and both alignment quality and
GPU memory blow up once you go far past that. That mismatch is almost
certainly why word sync got dramatically worse than the old program's simple
"transcribe the whole vocal stem with Whisper" approach: Whisper is a
seq2seq model that already chunks long-form audio internally, so it never
hit this problem, while a raw single-shot CTC forced-align over a whole song
does.

The fix: never hand the model more than ~20 seconds of audio at once.
`_line_anchors` estimates when each lyric line is actually sung (using the
providers' own line timestamps when they look sane, otherwise an even spread
across the track), `_build_windows` groups consecutive lines into windows
capped at MAX_WINDOW_SECONDS, and `_align_window` runs one short CTC forward
pass per window instead of one giant pass for the whole song. This is also
simply faster: total compute is roughly linear in song length instead of
paying the quadratic self-attention cost of one huge sequence, and peak GPU
memory is bounded by one window's audio instead of the whole track.
"""
import logging
import re
import unicodedata
from typing import List, Optional, Tuple

import numpy as np

from .lyrics.models import LyricsLine, LyricsWord
from .lyrics.alignment_check import check_and_repair
from .lyrics.scripts import needs_romanization, romanize, split_words
from .lyrics.timing import (SECONDS_PER_WEIGHT, estimate_global_offset, line_activity_spans,
                            shift_line, word_weight)
from .vocal_activity import ENV_SR, VocalEnvelope, load_mono_16k, resample_mono

logger = logging.getLogger(__name__)

# Keep each CTC forward pass well inside the model's reliable range. Ports of
# this model family document evaluating/operating on fixed ~60s windows; we
# stay well under that both for alignment quality and for speed (smaller
# quadratic-attention cost per call, smaller peak VRAM per call).
MAX_WINDOW_SECONDS = 22.0
MIN_WINDOW_SECONDS = 4.0
WINDOW_PAD_SECONDS = 2.0
# Generous per-word budget used to cap a single line's estimated singing
# span, so a long instrumental break before the NEXT line can't balloon the
# window that contains THIS line (see _line_anchors).
SECONDS_PER_WORD_ESTIMATE = 0.9
LINE_SPAN_CEILING_SECONDS = 12.0


class WhisperAligner:
    """Free transcription of an audio file with word-level timestamps.
    Used both as tier 3 (last-resort full generation, no lyrics text exists)
    and internally by WhisperTextAligner (tier 2 fallback) to get a raw word
    stream to align known lyrics against.

    Unlike ForcedAligner this does NOT need windowing: faster-whisper already
    chunks long-form audio internally (that's what made the old program's
    word sync reliable), so it's safe to hand it the whole vocal stem.
    """

    def __init__(self, model_size: str = "medium", device: str = "cuda"):
        from faster_whisper import WhisperModel
        compute_type = "float16" if device == "cuda" else "int8"
        try:
            self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except Exception as e:
            # e.g. "large-v3-turbo" on an older faster-whisper, or no download access
            logger.warning(f"Whisper model '{model_size}' unavailable ({e}); using 'medium'.")
            self.model = WhisperModel("medium", device=device, compute_type=compute_type)

    def transcribe_with_timestamps(self, audio_path: str, prompt: str = None,
                                   language: str = None, beam_size: int = None) -> List[dict]:
        """`language` (ISO code of the sung language) is worth passing whenever known:
        lyrics-transcription research finds that telling Whisper the language beats
        its auto-detection on singing. The multilingual bias prompt is only used when
        the language is unknown."""
        multilingual_prompt = prompt or (
            None if language else "Multilingual lyrics switching between Spanish, English, Deutsch, and Spanglish."
        )
        extra = {"language": language} if language else {}
        if beam_size:
            extra["beam_size"] = beam_size
        segments, _ = self.model.transcribe(
            audio_path,
            word_timestamps=True,
            task="transcribe",
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            initial_prompt=multilingual_prompt,
            condition_on_previous_text=False,   # repeated choruses otherwise snowball into loops
            **extra,
        )
        word_timestamps = []
        for segment in segments:
            for word in segment.words:
                word_timestamps.append({
                    "word": word.word.strip(),
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                    "confidence": round(word.probability, 2),
                })
        return word_timestamps

    def transcribe_as_lines(self, audio_path: str, prompt: str = None) -> List[LyricsLine]:
        """Last-resort tier-3 path: no ground-truth lyrics exist anywhere, so
        Whisper's own sentence/segment boundaries become the "lines"."""
        from faster_whisper import WhisperModel  # noqa: F401 (already loaded, just documenting dependency)
        multilingual_prompt = (
            prompt or "Multilingual lyrics switching between Spanish, English, Deutsch, and Spanglish."
        )
        segments, _ = self.model.transcribe(
            audio_path, word_timestamps=True, task="transcribe",
            vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500),
            initial_prompt=multilingual_prompt,
            condition_on_previous_text=False,
        )
        lines = []
        for segment in segments:
            words = [LyricsWord(text=w.word.strip(), start=round(w.start, 3),
                                 end=round(w.end, 3), confidence=round(w.probability, 2))
                     for w in segment.words]
            if not words:
                continue
            lines.append(LyricsLine(text=segment.text.strip(), start=words[0].start,
                                     end=words[-1].end, words=words))
        return lines


FRAME_SECONDS = 320 / 16000          # wav2vec2 stride: 20 ms per emission frame
PRIOR_ALPHA = 2.5                    # nats of penalty per second a token sits outside its window
PRIOR_SLACK_SECONDS = 2.0
MAX_GLOBAL_CELLS = 140_000_000       # frames x states; beyond this fall back to windows


def ctc_forced_align(log_probs: np.ndarray, targets: List[int], blank: int = 0,
                     windows: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                     frame_seconds: float = FRAME_SECONDS,
                     alpha: float = PRIOR_ALPHA) -> List[Tuple[int, int, float]]:
    """Viterbi CTC forced alignment of `targets` (token ids) to `log_probs`
    (frames x classes, log-softmaxed). Returns, per target token,
    (first_frame, last_frame_exclusive, mean_probability).

    `windows=(lo, hi)` gives, per target token, the time range (seconds) where
    it is expected. It is a SOFT prior: a token outside its range pays `alpha`
    nats per second of distance, so strong acoustic evidence can still win but
    a repeated chorus or a stray similar syllable cannot drag a word to the
    wrong place.

    Implemented here instead of calling torchaudio.functional.forced_align /
    merge_tokens / the bundle's Aligner: torchaudio has been deprecating and
    removing exactly those pieces (and its audio I/O) in recent releases.
    """
    T = log_probs.shape[0]
    L = len(targets)
    if L == 0:
        return []
    repeats = sum(1 for a, b in zip(targets, targets[1:]) if a == b)
    if T < L + repeats:
        raise ValueError(f"audio too short for the text ({T} frames for {L} tokens)")

    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = targets
    NEG = -1e30
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    idx = np.arange(S)

    if windows is not None:
        lo_s = np.full(S, -1e9)
        hi_s = np.full(S, 1e9)
        lo_s[1::2] = np.asarray(windows[0], dtype=np.float64)
        hi_s[1::2] = np.asarray(windows[1], dtype=np.float64)

    def emit(t: int) -> np.ndarray:
        e = log_probs[t][ext].astype(np.float64)
        if windows is not None:
            tt = t * frame_seconds
            e = e - alpha * np.maximum(np.maximum(lo_s - tt, tt - hi_s), 0.0)
        return e

    dp = np.full(S, NEG)
    e0 = emit(0)
    dp[0], dp[1] = e0[0], e0[1]
    back = np.zeros((T, S), dtype=np.int8)
    prev1 = np.empty(S)
    for t in range(1, T):
        prev1[0] = NEG
        prev1[1:] = dp[:-1]
        prev2 = np.full(S, NEG)
        prev2[2:] = np.where(can_skip[2:], dp[:-2], NEG)
        cand = np.stack((dp, prev1, prev2))
        arg = cand.argmax(axis=0)
        back[t] = arg
        dp = cand[arg, idx] + emit(t)

    end_state = S - 1
    if dp[S - 2] > dp[S - 1]:
        end_state = S - 2
    if dp[end_state] <= NEG / 2:
        raise ValueError("no valid CTC alignment exists for this audio")

    path = np.empty(T, dtype=np.int64)
    state = end_state
    for t in range(T - 1, 0, -1):
        path[t] = state
        state -= int(back[t, state])
    path[0] = state

    spans: List[Tuple[int, int, float]] = []
    for k in range(L):
        frames = np.flatnonzero(path == 2 * k + 1)
        if frames.size == 0:
            spans.append((0, 0, 0.0))
            continue
        probs = np.exp(log_probs[frames, targets[k]])
        spans.append((int(frames[0]), int(frames[-1]) + 1, float(probs.mean())))
    return spans


_ASCII_SPECIAL = {"ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "đ": "d", "ł": "l", "ı": "i",
                  "þ": "th", "ð": "d"}

# A line whose alignment looks like this is thrown away (and re-timed from the
# vocal envelope) instead of being shown with confident-looking nonsense.
MIN_LINE_CONFIDENCE = 0.12
CRUSHED_SPAN_RATIO = 0.20          # aligned span < 20 % of the line's natural length
MAX_INTERPOLATED_FRACTION = 0.5


class _TooBig(Exception):
    pass


def _fill_missing(aligned: List[Optional[LyricsWord]], flat_words: List[str],
                  lo: float, hi: float) -> None:
    """Words the model could not take (digits, non-Latin script, ...) get their
    time by spreading them between the nearest aligned neighbours."""
    n = len(aligned)
    i = 0
    while i < n:
        if aligned[i] is not None:
            i += 1
            continue
        j = i
        while j < n and aligned[j] is None:
            j += 1
        left = aligned[i - 1].end if i > 0 else lo
        right = aligned[j].start if j < n else hi
        if right <= left:
            right = left + 0.25 * (j - i)
        step = (right - left) / (j - i)
        for k in range(i, j):
            aligned[k] = LyricsWord(flat_words[k], round(left + step * (k - i), 3),
                                    round(left + step * (k - i + 1), 3), confidence=0.0)
        i = j


class ForcedAligner:
    """CTC forced alignment of KNOWN lyrics text against the vocal stem, with
    the MMS forced-alignment wav2vec2 model (1000+ languages, runs locally,
    free). We tell the model the words and ask only "when is each one sung" --
    a far better-posed question than "what was sung" for music.

    What differs from the previous version (and why word sync was poor):

      * The old code unpacked `torchaudio`'s bundle `Aligner` as
        `(tokens, scores)`, but that object returns a list of per-word spans,
        so every window raised and silently fell back to unaligned timing.
        Alignment now runs through `ctc_forced_align` above, which has no such
        dependency. Only the neural net itself still comes from torchaudio.
      * Accented letters (é, ñ, ü, ß ...) are transliterated instead of
        raising inside the tokenizer, and words the model has no characters
        for (digits, non-Latin script) are interpolated instead of dropped.
      * Provider timestamps are corrected against the vocal stem before the
        windows are cut (`estimate_global_offset` / `refine_line_shifts`).
      * Lines with a degenerate result are discarded and handed on for
        envelope-guided timing instead of being displayed.
    """

    def __init__(self, device: Optional[str] = None):
        import torch
        from torchaudio.pipelines import MMS_FA

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MMS_FA.get_model(with_star=False).to(self.device).eval()
        try:
            dictionary = MMS_FA.get_dict(star=None)
        except TypeError:
            dictionary = MMS_FA.get_dict()
        self.dictionary = dict(dictionary)
        self.blank = int(self.dictionary.get("-", 0))
        self.sample_rate = int(MMS_FA.sample_rate)

    # ---- neural part (the only thing that needs torch) --------------------

    def _emissions(self, samples: np.ndarray) -> np.ndarray:
        """Log-probabilities, frames x classes, for a mono clip at self.sample_rate."""
        torch = self.torch
        samples = np.asarray(samples, dtype=np.float32)
        std = float(samples.std())
        if std > 1e-6:                                   # stems are often very quiet
            samples = (samples - samples.mean()) / std
        x = torch.from_numpy(np.ascontiguousarray(samples))[None].to(self.device)
        with torch.inference_mode():
            emission, _ = self.model(x)
            log_probs = torch.log_softmax(emission[0].float(), dim=-1)
        return log_probs.cpu().numpy()

    def _emissions_long(self, samples: np.ndarray) -> np.ndarray:
        """Emissions for the WHOLE song as one continuous frame sequence.

        The audio is run through the network in ~30 s chunks with 2 s of
        context on each side; only each chunk's central part is kept, so the
        frames line up seamlessly at 20 ms and a single alignment can span the
        song instead of many independent windows."""
        sr = self.sample_rate
        stride = 320
        step = (26 * sr // stride) * stride
        ctx = (2 * sr // stride) * stride
        pieces = []
        pos = 0
        while pos < samples.size:
            a = max(0, pos - ctx)
            b = min(samples.size, pos + step + ctx)
            lp = self._emissions(samples[a:b])
            skip = (pos - a) // stride
            keep = min(step // stride, lp.shape[0] - skip)
            pieces.append(lp[skip:skip + keep])
            pos += step
        return np.concatenate(pieces, axis=0)

    # ---- text -> tokens --------------------------------------------------------

    @staticmethod
    def _normalize_word(word: str) -> str:
        """MMS_FA's vocabulary is bare a-z plus apostrophe. Transliterate
        accents/ligatures instead of dropping the letter."""
        if needs_romanization(word):                 # kana / kanji / Cyrillic / Arabic ... -> Latin letters
            word = romanize(word) or word
        w = word.lower()
        for src, dst in _ASCII_SPECIAL.items():
            w = w.replace(src, dst)
        w = unicodedata.normalize("NFKD", w)
        w = "".join(c for c in w if not unicodedata.combining(c))
        return re.sub(r"[^a-z']+", "", w)

    def _token_ids(self, word: str) -> Optional[List[int]]:
        norm = self._normalize_word(word)
        ids = [self.dictionary[c] for c in norm if c in self.dictionary]
        return ids or None

    # ---- windowing -------------------------------------------------------

    @staticmethod
    def _line_anchors(lines: List[LyricsLine], total_duration: float) -> List[Tuple[float, float]]:
        """Best-effort (start, end) singing span per line, in seconds (see
        module docstring). Falls back to an even spread when the providers gave
        nothing usable."""
        starts = [ln.start or 0.0 for ln in lines]
        sane = (
            total_duration > 0
            and any(s > 0 for s in starts)
            and all(b >= a - 0.01 for a, b in zip(starts, starts[1:]))
        )
        if not sane:
            n = max(len(lines), 1)
            step = total_duration / n
            return [(i * step, (i + 1) * step) for i in range(len(lines))]

        anchors: List[Tuple[float, float]] = []
        for i, line in enumerate(lines):
            words_in_line = max(1, len(split_words(line.text)))
            estimated_span = min(
                words_in_line * SECONDS_PER_WORD_ESTIMATE + 1.5,
                LINE_SPAN_CEILING_SECONDS,
            )
            next_start = starts[i + 1] if i + 1 < len(starts) else total_duration
            provider_end = line.end if line.end is not None else next_start
            start = max(0.0, line.start or 0.0)
            end = min(provider_end, start + estimated_span, total_duration)
            end = max(end, start)
            anchors.append((start, end))
        return anchors

    @staticmethod
    def _build_windows(
        anchors: List[Tuple[float, float]], total_duration: float
    ) -> List[Tuple[List[int], float, float]]:
        """Group consecutive lines into windows capped at MAX_WINDOW_SECONDS of
        estimated singing span, then pad each window's audio slice on both
        sides (clamped to the file) to absorb timing slack."""
        if not anchors:
            return []

        windows: List[Tuple[List[int], float, float]] = []
        current_idx: List[int] = []
        window_start = window_end = 0.0

        for i, (start, end) in enumerate(anchors):
            if not current_idx:
                current_idx, window_start, window_end = [i], start, end
                continue
            span = end - window_start
            if span <= MAX_WINDOW_SECONDS:
                current_idx.append(i)
                window_end = end
            else:
                windows.append((current_idx, window_start, window_end))
                current_idx, window_start, window_end = [i], start, end
        if current_idx:
            windows.append((current_idx, window_start, window_end))

        padded = []
        for idxs, s, e in windows:
            s2 = max(0.0, s - WINDOW_PAD_SECONDS)
            e2 = min(total_duration, max(e, s) + WINDOW_PAD_SECONDS)
            if e2 - s2 < MIN_WINDOW_SECONDS:
                e2 = min(total_duration, s2 + MIN_WINDOW_SECONDS)
            padded.append((idxs, s2, e2))
        return padded

    # ---- one window -----------------------------------------------------------

    def _align_window(self, samples: np.ndarray, w_start: float, w_end: float,
                      window_lines: List[LyricsLine]) -> List[LyricsLine]:
        sr = self.sample_rate
        a, b = int(w_start * sr), min(samples.size, int(w_end * sr))
        if b - a < int(0.2 * sr):
            return window_lines
        chunk = samples[a:b]

        flat_words: List[str] = []
        token_ids: List[Optional[List[int]]] = []
        line_word_ranges = []
        for line in window_lines:
            first = len(flat_words)
            for w in split_words(line.text):
                flat_words.append(w)
                token_ids.append(self._token_ids(w))
            line_word_ranges.append((first, len(flat_words)))

        alignable = [k for k, ids in enumerate(token_ids) if ids]
        if not alignable:
            return window_lines

        log_probs = self._emissions(chunk)
        targets: List[int] = []
        owner: List[int] = []                       # token -> word index
        for k in alignable:
            for tid in token_ids[k]:
                targets.append(tid)
                owner.append(k)
        spans = ctc_forced_align(log_probs, targets, blank=self.blank)

        ratio = (chunk.size / sr) / log_probs.shape[0]
        per_word: dict = {}
        for (f0, f1, prob), k in zip(spans, owner):
            per_word.setdefault(k, []).append((f0, f1, prob))

        aligned: List[Optional[LyricsWord]] = [None] * len(flat_words)
        for k, toks in per_word.items():
            f0 = min(t[0] for t in toks)
            f1 = max(t[1] for t in toks)
            conf = sum(t[2] for t in toks) / len(toks)
            aligned[k] = LyricsWord(flat_words[k], round(w_start + f0 * ratio, 3),
                                    round(w_start + f1 * ratio, 3), round(float(conf), 2))
        _fill_missing(aligned, flat_words, w_start, w_end)
        return self._regroup_into_lines(window_lines, aligned, line_word_ranges)

    # ---- whole song -----------------------------------------------------------

    def align(self, vocal_path: str, lyrics_lines: List[LyricsLine], env=None,
              correct_times: bool = True) -> List[LyricsLine]:
        samples16 = load_mono_16k(vocal_path)
        samples = samples16 if self.sample_rate == ENV_SR else resample_mono(samples16, ENV_SR, self.sample_rate)
        total_duration = samples.size / self.sample_rate
        if env is None:
            env = VocalEnvelope.from_samples(samples16)

        lines = list(lyrics_lines)
        if correct_times and env is not None and env.has_vocals:
            est = estimate_global_offset(line_activity_spans(lines), env)
            if est.confident:
                logger.info(f"[align] provider timing is {est.offset:+.2f}s off the vocal stem "
                            f"(corr {est.zero_score:.2f} -> {est.score:.2f}); correcting")
                lines = [shift_line(l, est.offset) for l in lines]
        spans = line_activity_spans(lines)

        try:
            result = self._align_global(samples, lines, spans, total_duration)
        except _TooBig:
            logger.info("[align] song too long for one global alignment; using windows")
            result = self._align_windowed(samples, lines, total_duration)

        if env is not None:
            result, report = check_and_repair(result, env, spans)
            logger.info(f"[align] check: {report.summary()}")
            for note in report.notes[:5]:
                logger.info(f"[align]   {note}")
        return result

    # ---- global alignment (default) ----------------------------------------------

    def _align_global(self, samples: np.ndarray, lines: List[LyricsLine],
                      spans: List[Tuple[float, float]], total_duration: float) -> List[LyricsLine]:
        flat: List[List[str]] = []
        ids: List[List[Optional[List[int]]]] = []
        for line in lines:
            words = split_words(line.text)
            flat.append(words)
            ids.append([self._token_ids(w) for w in words])

        targets: List[int] = []
        lo: List[float] = []
        hi: List[float] = []
        owner: List[Tuple[int, int]] = []                       # token -> (line, word)
        for li, line_ids in enumerate(ids):
            s0, s1 = spans[li]
            for wi, tids in enumerate(line_ids):
                for tid in tids or []:
                    targets.append(tid)
                    lo.append(s0 - PRIOR_SLACK_SECONDS)
                    hi.append(s1 + PRIOR_SLACK_SECONDS)
                    owner.append((li, wi))
        if not targets:
            return lines

        n_frames = int(total_duration / FRAME_SECONDS)
        if n_frames * (2 * len(targets) + 1) > MAX_GLOBAL_CELLS:
            raise _TooBig()

        log_probs = self._emissions_long(samples)
        tok_spans = ctc_forced_align(log_probs, targets, blank=self.blank,
                                     windows=(np.array(lo), np.array(hi)))

        per_word: dict = {}
        for (f0, f1, prob), key in zip(tok_spans, owner):
            per_word.setdefault(key, []).append((f0, f1, prob))

        result: List[LyricsLine] = []
        for li, line in enumerate(lines):
            words_text = flat[li]
            if not words_text:
                result.append(line)
                continue
            aligned: List[Optional[LyricsWord]] = [None] * len(words_text)
            for wi in range(len(words_text)):
                toks = per_word.get((li, wi))
                if not toks:
                    continue
                f0 = min(t[0] for t in toks)
                f1 = max(t[1] for t in toks)
                conf = sum(t[2] for t in toks) / len(toks)
                aligned[wi] = LyricsWord(words_text[wi], round(f0 * FRAME_SECONDS, 3),
                                         round(f1 * FRAME_SECONDS, 3), round(float(conf), 2))
            if all(w is None for w in aligned):
                result.append(line)
                continue
            s0, s1 = spans[li]
            _fill_missing(aligned, words_text, s0, s1)
            result.extend(self._regroup_into_lines([line], aligned, [(0, len(words_text))]))
        return result

    # ---- legacy windowed alignment (only for very long songs) ------------------------

    def _align_windowed(self, samples: np.ndarray, lines: List[LyricsLine],
                        total_duration: float) -> List[LyricsLine]:
        anchors = self._line_anchors(lines, total_duration)
        windows = self._build_windows(anchors, total_duration)
        result_lines: List[LyricsLine] = list(lines)
        for line_idxs, w_start, w_end in windows:
            window_lines = [lines[i] for i in line_idxs]
            try:
                aligned = self._align_window(samples, w_start, w_end, window_lines)
            except Exception as e:
                logger.warning(
                    f"Forced alignment failed for lines {line_idxs[0]}-{line_idxs[-1]} "
                    f"({w_start:.1f}s-{w_end:.1f}s): {e}; keeping provider line timing there.")
                continue
            for offset, i in enumerate(line_idxs):
                result_lines[i] = aligned[offset]
        return result_lines

    # ---- quality gate ---------------------------------------------------------

    @staticmethod
    def _is_degenerate(words: List[LyricsWord]) -> bool:
        if not words:
            return True
        real = [w for w in words if w.confidence > 0.0]
        if len(real) < (1.0 - MAX_INTERPOLATED_FRACTION) * len(words):
            return True
        if sum(w.confidence for w in real) / max(len(real), 1) < MIN_LINE_CONFIDENCE:
            return True
        if len(words) >= 3:
            span = words[-1].end - words[0].start
            natural = sum(word_weight(w.text) for w in words) * SECONDS_PER_WEIGHT
            if span < CRUSHED_SPAN_RATIO * natural:
                return True
        return False

    @staticmethod
    def _regroup_into_lines(original_lines, aligned_words, line_word_ranges) -> List[LyricsLine]:
        result = []
        for line, (start_idx, end_idx) in zip(original_lines, line_word_ranges):
            words = [w for w in aligned_words[start_idx:end_idx] if w is not None]
            if words and not ForcedAligner._is_degenerate(words):
                result.append(LyricsLine(text=line.text, start=words[0].start,
                                          end=words[-1].end, words=words, agent=line.agent))
            else:
                # Keep the (corrected) provider line; finalize_lines will lay
                # its words over the voiced audio instead.
                result.append(line)
        return result


class WhisperTextAligner:
    """Tier-2 fallback for when ForcedAligner isn't usable (import error,
    unsupported language, or it raised on this specific file). We still have
    real lyrics text; we just borrow Whisper's timestamps for it instead of
    Whisper's own (unreliable) transcription of what was sung.

    Aligns the known lyric words against Whisper's freely-transcribed word
    stream using a sequence matcher, so a run of correctly-heard words
    inherits real timestamps and a run Whisper mangled gets timestamps
    interpolated from its matched neighbors rather than silently dropped.

    No windowing needed here: WhisperAligner already handled the long-audio
    problem internally, and a difflib sequence match over a whole song's
    word list (typically a few hundred words) is cheap.
    """

    def __init__(self, whisper_aligner: WhisperAligner):
        self.whisper = whisper_aligner

    def align(self, vocal_path: str, lyrics_lines: List[LyricsLine]) -> List[LyricsLine]:
        import difflib

        whisper_words = self.whisper.transcribe_with_timestamps(vocal_path)
        if not whisper_words:
            return lyrics_lines

        flat_words, line_word_ranges = [], []
        for line in lyrics_lines:
            start_idx = len(flat_words)
            flat_words.extend(split_words(line.text))
            line_word_ranges.append((start_idx, len(flat_words)))

        norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
        lyric_norm = [norm(w) for w in flat_words]
        whisper_norm = [norm(w["word"]) for w in whisper_words]

        matcher = difflib.SequenceMatcher(a=lyric_norm, b=whisper_norm, autojunk=False)
        aligned: List[Optional[LyricsWord]] = [None] * len(flat_words)

        for tag, a0, a1, b0, b1 in matcher.get_opcodes():
            if tag != "equal":
                continue
            for offset in range(a1 - a0):
                w = whisper_words[b0 + offset]
                aligned[a0 + offset] = LyricsWord(
                    text=flat_words[a0 + offset], start=w["start"], end=w["end"],
                    confidence=w["confidence"],
                )

        self._interpolate_gaps(aligned, flat_words)

        return ForcedAligner._regroup_into_lines(lyrics_lines, aligned, line_word_ranges)

    @staticmethod
    def _interpolate_gaps(aligned: List[Optional[LyricsWord]], flat_words: List[str]) -> None:
        """Fill unmatched stretches by spreading them evenly between the
        nearest matched words on either side, so a few Whisper misses in the
        middle of a line don't leave a hole in an otherwise-good alignment."""
        n = len(aligned)
        i = 0
        while i < n:
            if aligned[i] is not None:
                i += 1
                continue
            j = i
            while j < n and aligned[j] is None:
                j += 1
            prev_end = aligned[i - 1].end if i > 0 else 0.0
            next_start = aligned[j].start if j < n else prev_end + 0.3 * (j - i)
            span = max(next_start - prev_end, 0.05 * (j - i))
            step = span / (j - i)
            for k in range(i, j):
                start = prev_end + step * (k - i)
                end = prev_end + step * (k - i + 1)
                aligned[k] = LyricsWord(text=flat_words[k], start=round(start, 3),
                                         end=round(end, 3), confidence=0.0)
            i = j


class LyricsAligner:
    """Top-level facade GlobalPipeline calls. Picks the cheapest reliable
    tier available given what the lyrics pipeline returned.

    The ForcedAligner (MMS model, GPU/CPU resident once built) is held as a
    LazyResource and registered with the shared idle-unload sweeper -- same
    pattern separator.py uses for its local stem-separation models -- so a
    long play/search session after generating a song doesn't keep pinning
    that model's memory forever.
    """

    def __init__(self, device: Optional[str] = None):
        from .resource_manager import LazyResource, sweeper

        self.device = device
        self._forced_resource: LazyResource[ForcedAligner] = LazyResource(
            "forced-aligner-mms-fa", lambda: ForcedAligner(device=self.device)
        )
        sweeper.register(self._forced_resource, idle_timeout=900)  # 15 min idle -> free VRAM
        self._forced_aligner_failed = False

    def _get_forced_aligner(self) -> Optional[ForcedAligner]:
        if self._forced_aligner_failed:
            return None
        try:
            return self._forced_resource.get()
        except Exception as e:
            logger.warning(f"ForcedAligner unavailable ({e}); will use Whisper-text alignment instead.")
            self._forced_aligner_failed = True
            return None

    def align(self, vocal_path: str, lines: List[LyricsLine],
              whisper_aligner_factory=None, env=None) -> List[LyricsLine]:
        """`whisper_aligner_factory` is a zero-arg callable returning a
        WhisperAligner, e.g. `lambda: global_pipeline.aligner`. It's only
        invoked (which loads the model) if forced alignment actually fails --
        the common case never pays for loading Whisper at all.

        `env` is the vocal-activity envelope of `vocal_path` (computed here if
        the caller did not pass one)."""
        if not lines:
            return lines
        if env is None:
            env = VocalEnvelope.try_from_file(vocal_path)

        # Already word-synced by the provider itself (BetterLyric TTML,
        # Musixmatch rich-sync, KRC, YRC) -- nothing to align. The one thing
        # still worth checking is a whole-song offset (a different edit of the
        # song), which is only corrected when the evidence is strong.
        timed_lines = [l for l in lines if l.text.strip() or l.bg_words]
        if timed_lines and sum(1 for l in timed_lines if l.words or l.bg_words) >= 0.8 * len(timed_lines):
            if env is not None:
                est = estimate_global_offset(line_activity_spans(lines), env,
                                             min_offset=0.5, min_gain=0.10)
                if est.confident:
                    logger.info(f"[align] word-synced source is {est.offset:+.2f}s off the vocal stem "
                                f"(corr {est.zero_score:.2f} -> {est.score:.2f}); shifting it")
                    return [shift_line(l, est.offset) for l in lines]
            return lines

        forced = self._get_forced_aligner()
        if forced is not None:
            try:
                return forced.align(vocal_path, lines, env=env)
            except Exception as e:
                logger.warning(f"Forced alignment failed on this file ({e}); "
                               f"falling back to Whisper-text alignment.")

        if whisper_aligner_factory is not None:
            try:
                return WhisperTextAligner(whisper_aligner_factory()).align(vocal_path, lines)
            except Exception as e:
                logger.warning(f"Whisper-text alignment failed too ({e}); "
                               f"returning line-level timing only.")

        return lines

    def refine_transcribed(self, vocal_path: str, lines: List[LyricsLine], env=None) -> List[LyricsLine]:
        """Tier 3 (no lyrics text anywhere): Whisper's own word timestamps come
        from cross-attention and are loose on singing. Take Whisper's TEXT,
        and re-time it with the CTC forced aligner, which is much tighter.
        Lines the aligner cannot improve keep Whisper's timing."""
        if not lines:
            return lines
        forced = self._get_forced_aligner()
        if forced is None:
            return lines
        try:
            refined = forced.align(vocal_path, lines, env=env, correct_times=False)
        except Exception as e:
            logger.warning(f"Re-aligning the Whisper transcript failed ({e}); keeping Whisper timing.")
            return lines
        return [new if new.words else old for old, new in zip(lines, refined)]
