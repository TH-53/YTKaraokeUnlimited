# src/backend/setup/sofa_runner.py
"""Run SOFA's infer.py with audio loading that does not need torchcodec.

    python sofa_runner.py <path/to/infer.py> <infer.py arguments...>

SOFA (upstream code, not ours) calls torchaudio.load(); with torchaudio >= 2.9 that needs
torchcodec. This wrapper installs the soundfile-based fallback first, then executes infer.py
exactly as if it had been started directly.
"""
import importlib.util
import os
import runpy
import sys


def _install_fallback() -> None:
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_compat.py")
        spec = importlib.util.spec_from_file_location("ytk_audio_compat", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.install_torchaudio_fallback()
    except Exception:                                   # noqa: BLE001  (SOFA may still work without it)
        pass


def main(argv) -> None:
    if len(argv) < 2:
        sys.exit("usage: sofa_runner.py <infer.py> [args...]")
    script = os.path.abspath(argv[1])
    _install_fallback()
    sys.argv = [script] + list(argv[2:])
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv)
