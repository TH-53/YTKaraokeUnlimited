"""Offline tests for the zero-prerequisite start: run.sh bootstrap flow (with a fake `uv`),
launcher helpers (crash diagnosis, setup lock, early-crash detection), GPU-aware package choice,
ffmpeg from pip, the optional add-on that replaced a core requirement, and the free-port server.

    python tests/test_bootstrap.py
"""
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from _stubs import install_stubs                                            # noqa: E402

install_stubs()

PROJECT = Path(__file__).resolve().parents[1]
os.environ["YTK_LANG"] = "en"

from backend.setup import components as C                                   # noqa: E402
from backend.setup import core, paths                                       # noqa: E402
from backend.setup.i18n import lang, tr                                     # noqa: E402


# ------------------------------------------------------------------ language & specs --
def test_language_override():
    assert lang() == "en" and tr("Hallo", "Hello") == "Hello"


def test_onnxruntime_variant_follows_gpu():
    spec = "onnxruntime-gpu>=1.17.0"
    assert core.resolve_spec("onnxruntime-gpu", spec, "nvidia", "win32") == spec
    assert core.resolve_spec("onnxruntime-gpu", spec, "nvidia", "linux") == spec
    assert core.resolve_spec("onnxruntime-gpu", spec, "amd", "win32") == "onnxruntime-directml>=1.17.0"
    assert core.resolve_spec("onnxruntime-gpu", spec, "intel", "win32") == "onnxruntime-directml>=1.17.0"
    assert core.resolve_spec("onnxruntime-gpu", spec, "amd", "linux") == "onnxruntime>=1.17.0"     # no pip ROCm build
    assert core.resolve_spec("onnxruntime-gpu", spec, "apple", "darwin") == "onnxruntime>=1.17.0"
    assert core.resolve_spec("onnxruntime-gpu", spec, "", "win32") == "onnxruntime>=1.17.0"
    assert core.resolve_spec("numpy", "numpy>=1.24.0", "amd", "win32") == "numpy>=1.24.0"


def test_gpu_build_must_really_be_installed_not_just_the_cpu_one():
    # faster-whisper installs plain onnxruntime; that must not hide a missing CUDA/DirectML build
    assert core.required_alternatives("nvidia", "win32") == {"onnxruntime-gpu": ("onnxruntime-gpu",)}
    assert core.required_alternatives("amd", "win32") == {"onnxruntime-gpu": ("onnxruntime-directml",)}
    assert "onnxruntime" in core.required_alternatives("", "win32")["onnxruntime-gpu"]


def test_gpu_detection_helpers():
    from backend.setup import gpu
    names = "Microsoft Basic Display Adapter\nAMD Radeon RX 7800 XT\nIntel(R) UHD Graphics 770\nParsec Virtual Display"
    found = gpu.parse_names(names)
    assert [g["vendor"] for g in found] == ["amd", "intel"]
    assert gpu.vendor_from_name("NVIDIA GeForce RTX 4070") == "nvidia" and gpu.vendor_from_name("VMware SVGA") == ""
    mixed = sorted([{"vendor": "intel"}, {"vendor": "nvidia"}, {"vendor": "amd"}], key=lambda g: gpu.PRIORITY[g["vendor"]])
    assert [g["vendor"] for g in mixed] == ["nvidia", "amd", "intel"]
    assert gpu.onnx_dist("amd", "win32") == "onnxruntime-directml"


def test_onnx_provider_choice():
    # the test environment stubs backend.separator (no torch), so load just the pure function from the source
    import ast
    src = (PROJECT / "src" / "backend" / "separator.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "choose_ort_providers")
    ns = {}
    exec(compile(ast.Module([node], []), "separator.py", "exec"), ns)

    class S:
        choose_ort_providers = staticmethod(ns["choose_ort_providers"])
    cuda = S.choose_ort_providers(["CUDAExecutionProvider", "CPUExecutionProvider"], True)
    assert cuda[0][0] == "CUDAExecutionProvider" and cuda[-1] == "CPUExecutionProvider"
    assert S.choose_ort_providers(["CUDAExecutionProvider", "CPUExecutionProvider"], False) == ["CPUExecutionProvider"]
    dml = S.choose_ort_providers(["DmlExecutionProvider", "CPUExecutionProvider"], False)
    assert dml[0][0] == "DmlExecutionProvider" and dml[-1] == "CPUExecutionProvider"
    assert S.choose_ort_providers(["CPUExecutionProvider"], False) == ["CPUExecutionProvider"]


def test_whisper_never_picks_cuda_just_because_torch_says_so():
    import main as M
    assert M._ctranslate2_cuda() in (True, False)          # must not raise when ctranslate2 is absent


def test_ensure_packages_installs_cpu_onnxruntime_without_nvidia():
    calls = []
    real = (core.missing_packages, core.has_nvidia_gpu, core.pip_install)
    core.missing_packages = lambda py, names=None, alternatives=None: ["onnxruntime-gpu", "numpy"]
    core.has_nvidia_gpu = lambda: False
    core.pip_install = lambda py, pkgs, log, index_url=None: calls.append(pkgs) or True
    from backend.setup import gpu as gpu_mod
    real_best = gpu_mod.best
    gpu_mod.best = lambda gpus=None: {"vendor": "", "name": ""}
    try:
        core.CoreSetup(python=sys.executable).ensure_packages()
    finally:
        core.missing_packages, core.has_nvidia_gpu, core.pip_install = real
        gpu_mod.best = real_best
    flat = [p for c in calls for p in c]
    assert any(p.startswith("onnxruntime>=") for p in flat) and not any("onnxruntime-gpu" in p for p in flat), flat


def test_audio_separator_is_no_longer_a_core_requirement():
    assert "audio-separator" not in core.parse_requirements()


# ------------------------------------------------------------------ optional pip add-on --
def test_pip_component_detects_existing_install_and_installs_with_pip():
    with tempfile.TemporaryDirectory() as tmp:
        comp = C.PipPackagesComponent("demo", "Demo", "d", ["pip>=1"])          # `pip` is always present
        mgr = C.ComponentManager([comp], manifest=Path(tmp, "components.json"))
        assert mgr.runtime("demo") is not None                                  # found without any manifest record
        assert mgr.status()[0]["state"] == "installed"

        missing = C.PipPackagesComponent("demo2", "Demo2", "d", ["definitely-not-installed-xyz>=1"])
        mgr2 = C.ComponentManager([missing], manifest=Path(tmp, "c2.json"))
        assert mgr2.status()[0]["state"] == "not_installed"
        real = core.pip_install
        core.pip_install = lambda py, pkgs, log, index_url=None: True           # pip "succeeds" but nothing appears
        try:
            assert mgr2.install("demo2", background=False)
        finally:
            core.pip_install = real
        st = mgr2.status()[0]
        assert st["state"] == "failed" and st["error"], st                      # must not claim success


def test_manager_registers_audio_separator_addon():
    ids = list(C.get_manager().components)
    assert "audio-separator" in ids and ids.index("audio-separator") == 0


# ------------------------------------------------------------------------ ffmpeg (Linux/macOS) --
def test_ffmpeg_is_taken_from_the_imageio_wheel():
    with tempfile.TemporaryDirectory() as tmp:
        fake_pkg = Path(tmp, "pkgs"); fake_pkg.mkdir()
        binary = Path(tmp, "ffmpeg-fake-binary"); binary.write_bytes(b"#!/bin/sh\necho fake\n")
        (fake_pkg / "imageio_ffmpeg.py").write_text(f"def get_ffmpeg_exe():\n    return r'{binary}'\n")
        old_tools, old_env, old_pip = paths.TOOLS_DIR, os.environ.get("PYTHONPATH"), core.pip_install
        paths.TOOLS_DIR = Path(tmp, "bin", "tools"); paths.TOOLS_DIR.mkdir(parents=True)
        os.environ["PYTHONPATH"] = str(fake_pkg)
        core.pip_install = lambda py, pkgs, log, index_url=None: True
        try:
            core.CoreSetup(python=sys.executable)._ffmpeg_from_pip()
            target = paths.TOOLS_DIR / "ffmpeg"
            assert target.exists() and os.access(target, os.X_OK) or os.name == "nt"
        finally:
            paths.TOOLS_DIR, core.pip_install = old_tools, old_pip
            os.environ.pop("PYTHONPATH") if old_env is None else os.environ.update(PYTHONPATH=old_env)


# ----------------------------------------------------------------------------- launcher --
def _launcher():
    import importlib
    sys.path.insert(0, str(PROJECT))
    return importlib.import_module("launcher")


def test_crash_diagnosis_knows_the_common_windows_failures():
    L = _launcher()
    assert "vc_redist" in L.diagnose("OSError: [WinError 126] Error loading fbgemm.dll")
    assert "WebView2" in L.diagnose("... Edge WebView2 runtime not found")
    assert "delete" in L.diagnose("ModuleNotFoundError: No module named 'webview'").lower()
    assert "disk" in L.diagnose("OSError: [Errno 28] No space left on device")
    assert L.diagnose("something completely unknown") == ""


def test_setup_lock_blocks_a_second_instance():
    L = _launcher()
    a, b = L.SetupLock(), L.SetupLock()
    assert a.acquire() and not b.acquire()
    a.release()
    assert b.acquire()
    b.release()


def test_launcher_reports_an_app_that_crashes_right_away():
    L = _launcher()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "src").mkdir()
        (root / "src" / "main.py").write_text("raise ImportError('DLL load failed while importing _C')\n")
        shown = []
        saved = (L.ROOT, L.APP_STDERR, L.APP_LOG, L.show_message, L.CRASH_WINDOW_S)
        L.ROOT, L.APP_STDERR, L.APP_LOG = root, root / "logs" / "app-stderr.log", root / "logs" / "app.log"
        L.show_message = lambda title, msg, retry=False: shown.append(msg) or False
        L.CRASH_WINDOW_S = 15
        try:
            assert L.start_app(Path(sys.executable)) == 1
        finally:
            L.ROOT, L.APP_STDERR, L.APP_LOG, L.show_message, L.CRASH_WINDOW_S = saved
        assert shown and "vc_redist" in shown[0], shown


def test_launcher_is_quiet_when_the_app_just_runs():
    L = _launcher()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:   # fake app still holds its log
        root = Path(tmp)
        (root / "src").mkdir()
        (root / "src" / "main.py").write_text("import time\ntime.sleep(3)\n")
        shown = []
        saved = (L.ROOT, L.APP_STDERR, L.APP_LOG, L.show_message, L.CRASH_WINDOW_S)
        L.ROOT, L.APP_STDERR, L.APP_LOG = root, root / "logs" / "app-stderr.log", root / "logs" / "app.log"
        L.show_message = lambda *a, **k: shown.append(a) or False
        L.CRASH_WINDOW_S = 1
        try:
            assert L.start_app(Path(sys.executable)) == 0
        finally:
            L.ROOT, L.APP_STDERR, L.APP_LOG, L.show_message, L.CRASH_WINDOW_S = saved
        assert not shown


# ------------------------------------------------------------------------- free port --
def test_server_falls_back_to_next_free_port():
    import main as M
    blocker = socket.socket(); blocker.bind(("127.0.0.1", 0)); blocker.listen(1)
    busy = blocker.getsockname()[1]
    try:
        httpd, port = M.bind_server(first_port=busy, tries=5)
        assert port != busy and busy < port < busy + 5
        httpd.server_close()
    finally:
        blocker.close()


def test_frontend_no_longer_hardcodes_the_port():
    js = (PROJECT / "src" / "web" / "script.js").read_text(encoding="utf-8")
    assert "location.origin" in js and "127.0.0.1:8000/api" not in js


# --------------------------------------------------------------- run.sh with a fake uv --
def test_run_sh_bootstraps_python_then_starts_the_launcher():
    if os.name == "nt" or not shutil.which("sh"):
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copy(PROJECT / "run.sh", root / "run.sh")
        (root / "src").mkdir(); (root / "src" / "main.py").write_text("")
        (root / "launcher.py").write_text("print('LAUNCHED')\n")
        uv = root / "runtime" / "uv" / "uv"
        uv.parent.mkdir(parents=True)
        uv.write_text(f"""#!/bin/sh
echo "uv $*" >> "{root}/uv-calls.txt"
if [ "$1" = "venv" ]; then
  mkdir -p "$2/bin" && ln -s "{sys.executable}" "$2/bin/python"
fi
exit 0
""")
        uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
        out = subprocess.run(["sh", str(root / "run.sh")], capture_output=True, text=True, timeout=60,
                             env={**os.environ, "LANG": "en_US.UTF-8"})
        assert "LAUNCHED" in out.stdout, (out.stdout, out.stderr)
        calls = (root / "uv-calls.txt").read_text()
        assert "python install 3.11" in calls and "venv" in calls and "--seed" in calls, calls
        # second start: environment exists, uv must not be called again
        (root / "uv-calls.txt").unlink()
        again = subprocess.run(["sh", str(root / "run.sh")], capture_output=True, text=True, timeout=60)
        assert "LAUNCHED" in again.stdout and not (root / "uv-calls.txt").exists()


def test_run_sh_refuses_an_incomplete_folder():
    if os.name == "nt" or not shutil.which("sh"):
        return
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(PROJECT / "run.sh", Path(tmp, "run.sh"))
        out = subprocess.run(["sh", str(Path(tmp, "run.sh"))], capture_output=True, text=True, timeout=30)
        assert out.returncode != 0 and "extract" in out.stdout.lower()


def test_windows_scripts_are_well_formed():
    bat = (PROJECT / "run.bat").read_bytes()
    assert b"\r\n" in bat and all(b < 128 for b in bat), "run.bat must be ASCII with CRLF"
    ps1 = (PROJECT / "scripts" / "bootstrap.ps1").read_bytes()
    assert ps1.startswith(b"\xef\xbb\xbf"), "bootstrap.ps1 needs a UTF-8 BOM for Windows PowerShell 5.1"
    text = ps1.decode("utf-8-sig")
    assert "uv-$arch-pc-windows-msvc.zip" in text and "--seed" in text and "UV_PYTHON_INSTALL_DIR" in text


# ------------------------------------------------------------------ GPU runtime --
def test_cuda_missing_libs_map_to_pip_packages():
    from backend.setup import accel
    miss = ["libcurand.so.10", "libcudnn.so.9", "libcublasLt.so.13", "libcublas.so.13", "libfoo.so.1"]
    assert accel.missing_cuda_packages(miss, "13") == ["nvidia-curand", "nvidia-cudnn-cu13", "nvidia-cublas"]
    assert accel.missing_cuda_packages(["libcurand.so.10"], "12") == ["nvidia-curand-cu12"]
    assert accel.missing_cuda_packages(["libcurand.so.10"], "") == []          # unknown CUDA build: install nothing
    assert accel.cuda_major("13.0") == "13" and accel.cuda_major("") == ""


def _fake_setup(vendor, platform, infos, tmp):
    """CoreSetup with GPU detection, ORT inspection and pip replaced by fakes."""
    from backend.setup import accel
    calls = {"pip": []}
    core.gpu_mod.best = lambda gpus=None: {"vendor": vendor, "name": f"{vendor} test gpu"}
    core.sys = type("S", (), {"platform": platform, "executable": sys.executable})   # noqa: E731
    seq = iter(infos)
    accel.inspect_ort = lambda python: next(seq)
    core.pip_install = lambda python, pkgs, log, index_url=None: calls["pip"].append(pkgs) or True
    core.GPU_MARKER = Path(tmp) / "gpu_runtime.json"
    return core.CoreSetup(python="py", log=lambda m: None), calls


def test_nvidia_linux_missing_curand_is_installed_once():
    import importlib
    saved = (core.sys, core.pip_install, core.GPU_MARKER, core.gpu_mod.best)
    from backend.setup import accel
    saved_inspect = accel.inspect_ort
    try:
        with tempfile.TemporaryDirectory() as tmp:
            bad = {"ok": True, "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda": "13.0",
                   "missing": ["libcurand.so.10"], "present": []}
            good = dict(bad, missing=[])
            setup, calls = _fake_setup("nvidia", "linux", [bad, good], tmp)
            assert setup.gpu_runtime_pending()                                  # never checked yet
            setup.ensure_gpu_runtime()
            assert calls["pip"] == [["nvidia-curand"]]
            assert not setup.gpu_runtime_pending()                              # remembered -> no setup window next start
    finally:
        core.sys, core.pip_install, core.GPU_MARKER, core.gpu_mod.best = saved
        accel.inspect_ort = saved_inspect


def test_failed_gpu_fix_is_remembered_and_not_retried_every_start():
    saved = (core.sys, core.pip_install, core.GPU_MARKER, core.gpu_mod.best)
    from backend.setup import accel
    saved_inspect = accel.inspect_ort
    try:
        with tempfile.TemporaryDirectory() as tmp:
            bad = {"ok": True, "providers": ["CUDAExecutionProvider"], "cuda": "13.0", "missing": ["libcurand.so.10"], "present": []}
            setup, calls = _fake_setup("nvidia", "linux", [bad, bad], tmp)
            core.pip_install = lambda *a, **k: False                              # offline / pip failure
            setup.ensure_gpu_runtime()
            assert not setup.gpu_runtime_pending()
            assert "cuda-libs-missing" in core.GPU_MARKER.read_text()
    finally:
        core.sys, core.pip_install, core.GPU_MARKER, core.gpu_mod.best = saved
        accel.inspect_ort = saved_inspect


def test_amd_windows_directml_overwritten_gets_reinstalled():
    saved = (core.sys, core.pip_install, core.GPU_MARKER, core.gpu_mod.best)
    from backend.setup import accel
    saved_inspect = accel.inspect_ort
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cpu_only = {"ok": True, "providers": ["CPUExecutionProvider"], "cuda": "", "missing": [], "present": []}
            dml = {"ok": True, "providers": ["DmlExecutionProvider", "CPUExecutionProvider"], "cuda": "", "missing": [], "present": []}
            setup, calls = _fake_setup("amd", "win32", [cpu_only, dml], tmp)
            setup.ensure_gpu_runtime()
            assert calls["pip"] and calls["pip"][0][:2] == ["--force-reinstall", "--no-deps"]
            assert calls["pip"][0][2].startswith("onnxruntime-directml")
            assert "ok" in core.GPU_MARKER.read_text()
    finally:
        core.sys, core.pip_install, core.GPU_MARKER, core.gpu_mod.best = saved
        accel.inspect_ort = saved_inspect


def test_amd_linux_needs_no_gpu_runtime_work():
    saved = (core.sys, core.pip_install, core.GPU_MARKER, core.gpu_mod.best)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            setup, calls = _fake_setup("amd", "linux", [], tmp)
            assert not setup.gpu_runtime_pending()                                # CPU build: nothing to check
            setup.ensure_gpu_runtime()
            assert calls["pip"] == []
    finally:
        core.sys, core.pip_install, core.GPU_MARKER, core.gpu_mod.best = saved


def test_separator_no_longer_depends_on_torchaudio_load():
    src = (PROJECT / "src" / "backend" / "separator.py").read_text(encoding="utf-8")
    assert "torchaudio.load(" not in src and "import torchaudio" not in src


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
