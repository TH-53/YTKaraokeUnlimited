# src/backend/setup/audio_compat.py
"""torchaudio without torchcodec.

torchaudio >= 2.9 reads and writes audio through `torchcodec` (a separate package that needs
matching FFmpeg libraries). Third-party code we run -- SOFA, audio-separator, ... -- still calls
`torchaudio.load()` and then fails with "TorchCodec is required for load_with_torchcodec".
`install_torchaudio_fallback()` swaps torchaudio.load / .save for soundfile versions, but only
when torchcodec is really missing (an installed torchcodec is left alone). Safe to call twice;
returns True when the fallback is active. Imports torch/soundfile lazily and never raises.
"""
import importlib.util


def install_torchaudio_fallback() -> bool:
    try:
        if importlib.util.find_spec("torchcodec") is not None:
            return False
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
    except Exception:                                   # noqa: BLE001  (no torch / no torchaudio: nothing to patch)
        return False
    if getattr(torchaudio.load, "_ytk_fallback", False):
        return True

    def load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True,
             format=None, buffer_size=4096, backend=None):
        data, sr = sf.read(str(uri) if not hasattr(uri, "read") else uri, dtype="float32",
                           always_2d=True, start=int(frame_offset), frames=int(num_frames))
        data = data.T if channels_first else data
        return torch.from_numpy(np.ascontiguousarray(data)), int(sr)

    def save(uri, src, sample_rate, channels_first=True, **kwargs):
        arr = src.detach().cpu().numpy() if hasattr(src, "detach") else np.asarray(src)
        if arr.ndim == 1:
            arr = arr[None, :]
        sf.write(str(uri), arr.T if channels_first else arr, int(sample_rate))

    load._ytk_fallback = save._ytk_fallback = True
    torchaudio.load, torchaudio.save = load, save
    return True
