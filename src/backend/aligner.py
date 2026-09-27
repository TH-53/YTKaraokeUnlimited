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
from typing import List, Optional, Tuple

from .lyrics.models import LyricsLine, LyricsWord

logger = logging.getLogger(__name__)

# Keep each CTC forward pass well inside the model's reliable range. Ports of
# this model family document evaluating/operating on fixed ~60s windows; we
# stay well under that both for alignment quality and for speed (smaller
# quadratic-attention cost per call, smaller peak VRAM per call).
MAX_WINDOW_SECONDS = 22.0
MIN_WINDOW_SECONDS = 4.0
WINDOW_PAD_SECONDS = 1.5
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
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe_with_timestamps(self, audio_path: str, prompt: str = None) -> List[dict]:
        multilingual_prompt = (
            prompt or "Multilingual lyrics switching between Spanish, English, Deutsch, and Spanglish."
        )
        segments, _ = self.model.transcribe(
            audio_path,
            word_timestamps=True,
            task="transcribe",
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            initial_prompt=multilingual_prompt,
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


class ForcedAligner:
    """CTC forced alignment of KNOWN lyrics text against audio, via
    torchaudio's MMS forced-aligner (torchaudio.pipelines.MMS_FA). This is
    what makes word-by-word timing actually robust: instead of asking a model
    "what words are being sung" (which fails constantly on singing, especially
    with reverb/harmonies/multiple languages), we tell it the words and ask
    only "when is each one sung" -- a much better-conditioned problem.

    MMS_FA supports 1000+ languages out of the box, which matches the
    multilingual (EN/ES/DE) use case already baked into WhisperAligner's
    prompt above.

    Runs one short CTC forward pass per lyric-line window instead of one pass
    for the whole song -- see the module docstring for why that matters.
    """

    def __init__(self, device: Optional[str] = None):
        import torch
        import torchaudio
        from torchaudio.pipelines import MMS_FA

        self.torch = torch
        self.torchaudio = torchaudio
        self.bundle = MMS_FA
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MMS_FA.get_model(with_star=False).to(self.device).eval()
        self.tokenizer = MMS_FA.get_tokenizer()
        self.aligner = MMS_FA.get_aligner()
        self.sample_rate = MMS_FA.sample_rate

    @staticmethod
    def _normalize_word(word: str) -> str:
        import re
        # MMS's vocabulary is bare lowercase letters (+ apostrophe for some
        # languages) -- strip punctuation but keep the visible word intact
        # for the LyricsWord we hand back.
        return re.sub(r"[^a-zA-Z'À-ÿ]+", "", word).lower()

    # ---- windowing -------------------------------------------------------

    @staticmethod
    def _line_anchors(lines: List[LyricsLine], total_duration: float) -> List[Tuple[float, float]]:
        """Best-effort (start, end) singing span per line, in seconds.

        Prefers the providers' own line timestamps (LRCLIB/SimpMusic/KuGou/
        Spotify all set `line.start`, usually with `line.end` derived from
        the next line's start). Each line's span is capped by a generous
        word-count estimate so a long instrumental break BEFORE the next
        line can't balloon the window that contains THIS line -- we only
        want to widen a window for genuinely tight, back-to-back lines.

        Falls back to an even spread across the track when the providers
        gave us nothing usable (no timestamps, or non-monotonic ones) --
        still far better than one pass over the whole file, just less
        precisely targeted.
        """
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
            words_in_line = max(1, len(line.text.split()))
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
        """Group consecutive lines into windows capped at MAX_WINDOW_SECONDS
        of estimated singing span, then pad each window's audio slice a bit
        on both sides (clamped to the file) to absorb timing slack."""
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

    def _align_window(self, waveform, w_start: float, w_end: float,
                       window_lines: List[LyricsLine]) -> List[LyricsLine]:
        torch, torchaudio = self.torch, self.torchaudio

        start_sample = int(w_start * self.sample_rate)
        end_sample = min(waveform.shape[1], int(w_end * self.sample_rate))
        if end_sample <= start_sample:
            return window_lines
        chunk = waveform[:, start_sample:end_sample].to(self.device)

        flat_words: List[str] = []
        norm_words: List[str] = []
        line_word_ranges = []
        for line in window_lines:
            start_idx = len(flat_words)
            for w in line.text.split():
                norm = self._normalize_word(w)
                if not norm:
                    continue
                flat_words.append(w)
                norm_words.append(norm)
            line_word_ranges.append((start_idx, len(flat_words)))

        if not norm_words:
            return window_lines

        with torch.inference_mode():
            emission, _ = self.model(chunk)

        tokenized = self.tokenizer(norm_words)
        aligned_tokens, scores = self.aligner(emission[0], tokenized)
        token_spans = torchaudio.functional.merge_tokens(aligned_tokens, scores)
        word_spans = self._unflatten(token_spans, [len(t) for t in tokenized])

        num_frames = emission.shape[1]
        ratio = chunk.shape[1] / num_frames / self.sample_rate

        aligned_words: List[Optional[LyricsWord]] = []
        for spans, original_word in zip(word_spans, flat_words):
            if not spans:
                aligned_words.append(None)
                continue
            start = w_start + spans[0].start * ratio
            end = w_start + spans[-1].end * ratio
            confidence = sum(s.score for s in spans) / len(spans)
            aligned_words.append(LyricsWord(text=original_word, start=round(start, 3),
                                             end=round(end, 3), confidence=round(float(confidence), 2)))

        return self._regroup_into_lines(window_lines, aligned_words, line_word_ranges)

    def align(self, vocal_path: str, lyrics_lines: List[LyricsLine]) -> List[LyricsLine]:
        torch, torchaudio = self.torch, self.torchaudio

        waveform, sr = torchaudio.load(vocal_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        total_duration = waveform.shape[1] / self.sample_rate

        anchors = self._line_anchors(lyrics_lines, total_duration)
        windows = self._build_windows(anchors, total_duration)

        # Default to the providers' own line-level timing; each window that
        # aligns successfully overwrites its lines with word-level timing.
        # A single bad window (e.g. a language edge case, corrupted audio in
        # that slice) degrades gracefully to line-level timing there instead
        # of sinking the whole song.
        result_lines: List[LyricsLine] = list(lyrics_lines)
        for line_idxs, w_start, w_end in windows:
            window_lines = [lyrics_lines[i] for i in line_idxs]
            try:
                aligned = self._align_window(waveform, w_start, w_end, window_lines)
            except Exception as e:
                logger.warning(
                    f"Forced alignment failed for lines {line_idxs[0]}-{line_idxs[-1]} "
                    f"({w_start:.1f}s-{w_end:.1f}s): {e}; keeping provider line timing there."
                )
                continue
            for offset, i in enumerate(line_idxs):
                result_lines[i] = aligned[offset]
        return result_lines

    @staticmethod
    def _unflatten(token_spans, lengths):
        it = iter(token_spans)
        return [[next(it) for _ in range(n)] for n in lengths]

    @staticmethod
    def _regroup_into_lines(original_lines, aligned_words, line_word_ranges) -> List[LyricsLine]:
        result = []
        for line, (start_idx, end_idx) in zip(original_lines, line_word_ranges):
            words = [w for w in aligned_words[start_idx:end_idx] if w is not None]
            if words:
                result.append(LyricsLine(text=line.text, start=words[0].start,
                                          end=words[-1].end, words=words))
            else:
                # A handful of unaligned words shouldn't drop the whole line --
                # keep its original (providers-given) line-level timing.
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
            flat_words.extend(line.text.split())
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
              whisper_aligner_factory=None) -> List[LyricsLine]:
        """`whisper_aligner_factory` is a zero-arg callable returning a
        WhisperAligner, e.g. `lambda: global_pipeline.aligner`. It's only
        invoked (which loads the model) if forced alignment actually fails --
        the common case, where BetterLyric/torchaudio handle it, never pays
        for loading Whisper at all."""
        if not lines:
            return lines

        # Already word-synced by the providers itself (BetterLyric TTML,
        # Musixmatch rich-sync) -- nothing to align.
        if all(line.words for line in lines if line.text.strip()):
            return lines

        forced = self._get_forced_aligner()
        if forced is not None:
            try:
                return forced.align(vocal_path, lines)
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
