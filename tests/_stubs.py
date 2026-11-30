"""Stand-ins for packages that a bare test environment may lack (soundfile, torch's
separator module, webview, ...). Real packages are always preferred when installed."""
import sys
import types

import numpy as np


def install_stubs() -> None:
    from scipy.io import wavfile as wf

    try:
        import soundfile  # noqa: F401
    except ImportError:
        sf = types.ModuleType("soundfile")

        def read(path, dtype="float32", always_2d=False):
            sr, raw = wf.read(str(path))
            data = raw.astype(np.float32) / 32768.0 if raw.dtype == np.int16 else raw.astype(np.float32)
            if always_2d and data.ndim == 1:
                data = data[:, None]
            return data, sr

        def write(path, data, sr):
            d = np.asarray(data)
            wf.write(str(path), sr, (np.clip(d, -1, 1) * 32767).astype(np.int16) if d.dtype.kind == "f" else d)

        sf.read, sf.write = read, write
        sf.info = lambda p: types.SimpleNamespace(duration=(lambda r: r[1].shape[0] / r[0])(wf.read(str(p))))
        sys.modules["soundfile"] = sf

    for name in ("webview", "yt_dlp", "psutil"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)

    try:
        import torch  # noqa: F401
    except ImportError:
        sep = types.ModuleType("backend.separator")
        sep.LOCAL_PRIMARY_SELECTION = "local:primary"
        sep.normalize_selection = lambda s: s or "local:primary"
        sys.modules["backend.separator"] = sep
