# src/backend/setup/firered_worker.py
"""Transcribe one vocal stem with FireRedASR2-AED and write the words with their timestamps as JSON.

    python firered_worker.py --src <FireRedASR2S folder> --model <model folder> --wav <file> --out <json> [--cpu]

Runs in its own process (the add-on's dependencies must not leak into the app). The API used is the one
documented by FireRedASR2S:

    asr = FireRedAsr2.from_pretrained("aed", model_dir, FireRedAsr2Config(..., return_timestamp=True))
    asr.transcribe([uttid], [wav_path])  ->  [{"text", "confidence", "timestamp": [(word, start_s, end_s), ...]}]

Upstream limits AED input to 60 s (longer input hallucinates, > 200 s raises), so the stem is cut into
chunks of at most 30 s, at the quietest spot near each boundary, and the timestamps are shifted back onto
the song's timeline. Only numpy is imported at module level so the chunk planner can be tested without
any model stack.
"""
import argparse
import inspect
import json
import os
import sys
import tempfile
from math import gcd
from typing import List, Tuple

import numpy as np

SR = 16000
MAX_CHUNK_S = 30.0
MIN_CHUNK_S = 5.0
SEARCH_S = 4.0
SILENT_PEAK = 1e-3


def plan_chunks(samples: np.ndarray, sr: int = SR, max_s: float = MAX_CHUNK_S,
                search_s: float = SEARCH_S, min_s: float = MIN_CHUNK_S) -> List[Tuple[int, int]]:
    """Sample ranges (start, end) covering the whole signal, each at most `max_s` long. A cut is placed at
    the quietest 50 ms frame in the last `search_s` seconds before the boundary, so words are not split."""
    n = len(samples)
    max_n = int(max_s * sr)
    if n <= max_n:
        return [(0, n)]
    frame = int(0.05 * sr)
    chunks, cursor = [], 0
    while n - cursor > max_n:
        hi = cursor + max_n
        lo = max(cursor + int(min_s * sr), hi - int(search_s * sr))
        seg = np.abs(np.asarray(samples[lo:hi], dtype=np.float64))
        frames = max((hi - lo) // frame, 1)
        energy = seg[:frames * frame].reshape(frames, -1).mean(axis=1) if seg.size >= frame else np.array([0.0])
        cut = lo + int(np.argmin(energy)) * frame + frame // 2
        cut = min(max(cut, cursor + frame), hi)
        chunks.append((cursor, cut))
        cursor = cut
    chunks.append((cursor, n))
    return chunks


def load_mono_16k(path: str) -> np.ndarray:
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except ImportError:                                                 # plain PCM wav is enough without it
        from scipy.io import wavfile
        sr, raw = wavfile.read(path)
        data = raw.astype(np.float32) / (32768.0 if raw.dtype == np.int16 else 1.0)
        data = data[:, None] if data.ndim == 1 else data
    mono = data.mean(axis=1).astype(np.float32)
    if sr != SR:
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        mono = resample_poly(mono, SR // g, int(sr) // g).astype(np.float32)
    return mono


def collect_words(results: list, offsets: List[float]) -> List[dict]:
    """Flatten FireRedAsr2 results (one per chunk) onto the song timeline."""
    words: List[dict] = []
    for item, off in zip(results, offsets):
        conf = float(item.get("confidence", 0.5) or 0.5)
        for entry in item.get("timestamp") or []:
            text, start, end = entry[0], float(entry[1]), float(entry[2])
            text = str(text).strip()
            if text:
                words.append({"word": text, "start": round(off + start, 3), "end": round(off + end, 3),
                              "confidence": round(conf, 2)})
    words.sort(key=lambda w: (w["start"], w["end"]))
    return words


def _config(config_cls, use_gpu: bool):
    wanted = dict(use_gpu=use_gpu, use_half=False, beam_size=3, nbest=1, decode_max_len=0,
                  softmax_smoothing=1.25, aed_length_penalty=0.6, eos_penalty=1.0, return_timestamp=True)
    try:
        accepted = set(inspect.signature(config_cls).parameters)
    except (TypeError, ValueError):
        accepted = set(wanted)
    if "return_timestamp" not in accepted:
        raise RuntimeError("this FireRedASR2S version cannot return word timestamps (no 'return_timestamp')")
    return config_cls(**{k: v for k, v in wanted.items() if k in accepted})


def _transcribe(src: str, model_dir: str, wavs: List[str], use_gpu: bool) -> list:
    from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config
    model = FireRedAsr2.from_pretrained("aed", model_dir, _config(FireRedAsr2Config, use_gpu))
    results = []
    for i in range(0, len(wavs), 4):                                    # small batches: bounded memory
        batch = wavs[i:i + 4]
        results.extend(model.transcribe([f"c{i + k}" for k in range(len(batch))], batch))
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)

    sys.path.insert(0, a.src)                                           # upstream expects PYTHONPATH/PATH = repo root
    os.environ["PATH"] = os.path.join(a.src, "fireredasr2s") + os.pathsep + os.environ.get("PATH", "")
    os.environ["PYTHONPATH"] = a.src + os.pathsep + os.environ.get("PYTHONPATH", "")

    samples = load_mono_16k(a.wav)
    plan = plan_chunks(samples)
    live = [(s, e) for s, e in plan if e - s > int(0.3 * SR) and float(np.abs(samples[s:e]).max()) >= SILENT_PEAK]
    words: List[dict] = []
    device = "cpu"
    if live:
        from scipy.io import wavfile
        with tempfile.TemporaryDirectory(prefix="firered_") as tmp:
            paths, offsets = [], []
            for k, (s, e) in enumerate(live):
                path = os.path.join(tmp, f"c{k}.wav")
                wavfile.write(path, SR, (np.clip(samples[s:e], -1.0, 1.0) * 32767).astype(np.int16))
                paths.append(path)
                offsets.append(s / SR)
            want_gpu = False
            if not a.cpu:
                try:
                    import torch
                    want_gpu = bool(torch.cuda.is_available())
                except Exception:                                       # noqa: BLE001
                    want_gpu = False
            try:
                results = _transcribe(a.src, a.model, paths, want_gpu)
                device = "cuda" if want_gpu else "cpu"
            except Exception as exc:                                    # noqa: BLE001
                if not want_gpu:
                    raise
                print(f"GPU run failed ({exc!r}); retrying on the CPU", file=sys.stderr)
                results = _transcribe(a.src, a.model, paths, False)
            words = collect_words(results, offsets)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"words": words, "chunks": len(plan), "transcribed_chunks": len(live), "device": device}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
