"""Run an upstream onnxruntime script with a restricted list of execution providers.

    python ort_runner.py <path/to/script.py> <script arguments...>

HubertFA (upstream code, not ours) always asks for CUDA first. With onnxruntime-gpu installed but
cuDNN missing, the session opens fine and then the first Conv fails at run time ("cuDNN is
unavailable ... cudnn64_9.dll") -- the whole alignment dies instead of using the CPU. When
YTK_ORT_PROVIDERS is set (comma-separated, e.g. "CPUExecutionProvider") every InferenceSession the
script creates is limited to those providers. Without it the script runs untouched.
"""
import os
import runpy
import sys


def _restrict_providers() -> None:
    wanted = [p.strip() for p in os.environ.get("YTK_ORT_PROVIDERS", "").split(",") if p.strip()]
    if not wanted:
        return
    try:
        import onnxruntime as ort
    except Exception:                                   # noqa: BLE001  (script will report it itself)
        return
    original = ort.InferenceSession

    class _Session(original):                           # type: ignore[misc, valid-type]
        def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
            super().__init__(path_or_bytes, sess_options, providers=wanted, **kw)

    ort.InferenceSession = _Session


def main(argv) -> None:
    if len(argv) < 2:
        sys.exit("usage: ort_runner.py <script.py> [args...]")
    script = os.path.abspath(argv[1])
    _restrict_providers()
    sys.argv = [script] + list(argv[2:])
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv)
