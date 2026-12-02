"""Offline tests for the auto-setup layer: downloads, requirement checks, the
component manager, the SOFA adapter contract (with a fake infer.py) and the
Setup API actions.

    python tests/test_setup.py
"""
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import time
import types
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from _stubs import install_stubs                                            # noqa: E402

install_stubs()

from backend.setup import components as C                                   # noqa: E402
from backend.setup import core, store                                       # noqa: E402
from backend.setup.download import download_file, extract_zip               # noqa: E402
from backend.setup.sofa import (build_english_dictionary, sofa_command,     # noqa: E402
                                strip_pins)


# ---------------------------------------------------------------- local server --
class _Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve(directory):
    handler = lambda *a, **k: _Handler(*a, directory=str(directory), **k)        # noqa: E731
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


# -------------------------------------------------------------------- downloads --
def test_download_progress_and_min_size():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "srv"); src.mkdir()
        (src / "f.bin").write_bytes(os.urandom(2_000_000))
        srv, base = serve(src)
        seen = []
        out = download_file(base + "f.bin", Path(tmp, "out", "f.bin"), lambda f, m: seen.append(f), "f")
        assert out.stat().st_size == 2_000_000 and seen and seen[-1] > 0.99
        assert not list(Path(tmp, "out").glob("*.part"))
        try:
            download_file(base + "f.bin", Path(tmp, "x.bin"), min_bytes=10_000_000, retries=1)
            raise AssertionError("expected failure")
        except RuntimeError:
            pass
        try:
            download_file(base + "missing.bin", Path(tmp, "y.bin"), retries=1)
            raise AssertionError("expected failure")
        except RuntimeError:
            pass
        srv.shutdown()


def test_extract_zip_strips_top_folder_and_blocks_zip_slip():
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp, "a.zip")
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("SOFA-main/infer.py", "print(1)")
            zf.writestr("SOFA-main/modules/x.py", "x=1")
        files = extract_zip(z, Path(tmp, "out"), strip_top_folder=True)
        assert Path(tmp, "out", "infer.py").exists() and Path(tmp, "out", "modules", "x.py").exists() and len(files) == 2
        evil = Path(tmp, "evil.zip")
        with zipfile.ZipFile(evil, "w") as zf:
            zf.writestr("../escape.txt", "no")
            zf.writestr("ok.txt", "yes")
        extract_zip(evil, Path(tmp, "safe"))
        assert not Path(tmp, "escape.txt").exists() and Path(tmp, "safe", "ok.txt").exists()


# ------------------------------------------------------------------ requirements --
def test_requirements_parsing_and_missing_detection():
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp, "r.txt")
        req.write_text("numpy>=1.0\n# comment\n\nthis-package-does-not-exist-xyz>=2\nonnxruntime-gpu>=1.17\n", encoding="utf-8")
        assert core.parse_requirements(req) == ["numpy", "this-package-does-not-exist-xyz", "onnxruntime-gpu"]
        missing = core.missing_packages(sys.executable, core.parse_requirements(req))
        assert "this-package-does-not-exist-xyz" in missing and "numpy" not in missing


def test_installs_keep_version_bounds():
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp, "r.txt")
        req.write_text("audio-separator>=0.47.0,<0.48.0\ntorch>=2.1.0\nyt-dlp >= 2026.8.19\n", encoding="utf-8")
        specs = core.requirement_specs(req)
        assert specs["audio-separator"] == "audio-separator>=0.47.0,<0.48.0" and specs["yt-dlp"] == "yt-dlp>=2026.8.19"
        installed = []
        orig = core.pip_install
        core.pip_install = lambda python, pkgs, log, index_url=None: installed.append(list(pkgs)) or True
        orig_missing = core.missing_packages
        core.missing_packages = lambda python, names=None, alternatives=None: ["audio-separator", "torch"]
        try:
            core.CoreSetup(python=sys.executable, requirements=req).ensure_packages()
        finally:
            core.pip_install, core.missing_packages = orig, orig_missing
        assert ["torch>=2.1.0"] in installed and ["audio-separator>=0.47.0,<0.48.0"] in installed


def test_core_status_shape_and_separator_model_check():
    s = core.CoreSetup(python=sys.executable).status()
    assert set(s) == {"packages", "ffmpeg", "separator_model"}
    assert isinstance(s["packages"]["missing"], list)


# -------------------------------------------------------------------- json store --
def test_json_store_roundtrip_and_delete():
    with tempfile.TemporaryDirectory() as tmp:
        s = store.JsonStore(Path(tmp, "c", "s.json"))
        s.set("a", 1); s.set("b", "x")
        assert s.get("a") == 1 and s.all() == {"a": 1, "b": "x"}
        s.set("a", None)
        assert s.get("a") is None and s.get("a", 5) == 5


# ---------------------------------------------------------------- component mgr --
class _Fake(C.Component):
    id, title, description = "fake", "Fake", "d"

    def __init__(self, tmp, fail=False, delay=0.0):
        self.tmp, self.fail, self.delay = Path(tmp), fail, delay

    @property
    def dir(self):
        return self.tmp / "comp"

    def install(self, ctx):
        self.dir.mkdir(parents=True, exist_ok=True)
        ctx.report(0.3, "working"); ctx.log("line1")
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        (self.dir / "f.txt").write_text("x")
        return {"file_path": str(self.dir / "f.txt")}


def test_component_install_success_failure_and_verify():
    with tempfile.TemporaryDirectory() as tmp:
        ok = C.ComponentManager([_Fake(tmp)], Path(tmp, "m.json"))
        assert ok.status()[0]["state"] == "not_installed"
        assert ok.install("fake", background=False)
        assert ok.status()[0]["state"] == "installed" and ok.runtime("fake")["file_path"].endswith("f.txt")
        (Path(tmp, "comp", "f.txt")).unlink()                   # damaged install is noticed
        assert ok.runtime("fake") is None and ok.status()[0]["state"] == "not_installed"

        bad = C.ComponentManager([_Fake(tmp, fail=True)], Path(tmp, "m2.json"))
        bad.install("fake", background=False)
        st = bad.status()[0]
        assert st["state"] == "failed" and "boom" in st["error"] and not Path(tmp, "comp").exists()


def test_component_single_job_unavailable_and_remove():
    with tempfile.TemporaryDirectory() as tmp:
        m = C.ComponentManager([_Fake(tmp, delay=0.6), C.UnavailableComponent("u", "U", "d", "why")], Path(tmp, "m.json"))
        assert m.install("fake") is True
        time.sleep(0.15)
        assert m.status()[0]["state"] == "installing" and m.install("fake") is False      # busy
        assert m.install("u") is False                                                     # unavailable
        assert [s["state"] for s in m.status()][1] == "unavailable"
        for _ in range(40):
            if m.status()[0]["state"] == "installed":
                break
            time.sleep(0.1)
        assert m.remove("fake") and m.status()[0]["state"] == "not_installed" and not Path(tmp, "comp").exists()


# ------------------------------------------------------------------------ SOFA --
def test_sofa_requirement_filter_and_command():
    txt = "torch==2.0\nlightning>=2.0\ntextgrid\nnumpy\n# c\nPyYAML==6.0\n"
    assert strip_pins(txt) == ["lightning", "textgrid", "PyYAML"]
    cmd = sofa_command("py", Path("/s"), Path("/m/c.ckpt"), Path("/d.txt"), Path("/w"))
    assert cmd[1].endswith("sofa_runner.py") and cmd[2].endswith("infer.py") and "--ckpt" in cmd and cmd[cmd.index("--out_formats") + 1] == "TextGrid"


def test_component_paths_follow_a_moved_project_folder():
    from backend.setup import paths
    from backend.setup.components import ComponentManager
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "components" / "sofa" / "src").mkdir(parents=True)
        saved = paths.ROOT
        paths.ROOT = root
        try:
            old = {"python": "Z:/gone/YTK/.venv/Scripts/python.exe", "src_path": "Z:/gone/YTK/components/sofa/src"}
            moved = ComponentManager._relocate(old)
            assert moved["src_path"] == str(root / "components" / "sofa" / "src")
            assert moved["python"] == sys.executable                 # no venv at the new place: the running one
            assert ComponentManager._relocate({"src_path": "Z:/gone/YTK/components/hubertfa/src"}) is None
        finally:
            paths.ROOT = saved


def test_sofa_runner_starts_infer_with_the_same_arguments():
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "infer.py").write_text("import sys; print('ARGS', *sys.argv[1:]); print('NAME', __name__)")
        out = subprocess.run(sofa_command(sys.executable, tmp, Path("/m/c.ckpt"), Path("/d.txt"), Path("/w")),
                             capture_output=True, text=True, cwd=str(tmp))
        assert out.returncode == 0, out.stderr
        expected = (f"ARGS --ckpt {Path('/m/c.ckpt')} --folder {Path('/w')} --dictionary {Path('/d.txt')} "
                    f"--out_formats TextGrid")                      # Windows prints back-slashes
        assert expected in out.stdout, out.stdout
        assert "NAME __main__" in out.stdout


def test_torchaudio_fallback_replaces_load_only_without_torchcodec():
    import types
    from backend.setup import audio_compat
    saved = {k: sys.modules.get(k) for k in ("torchaudio", "torch", "torchcodec")}
    try:
        fake = types.ModuleType("torchaudio")
        fake.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("TorchCodec is required"))
        fake.save = fake.load
        sys.modules["torchaudio"] = fake
        sys.modules.pop("torchcodec", None)
        import importlib.util as iu
        real_find = iu.find_spec
        iu.find_spec = lambda name, *a, **k: None if name == "torchcodec" else real_find(name, *a, **k)
        try:
            ok = audio_compat.install_torchaudio_fallback()
        finally:
            iu.find_spec = real_find
        if ok:                                           # needs torch + soundfile in this environment
            with tempfile.TemporaryDirectory() as tmp:
                from scipy.io import wavfile
                wavfile.write(str(Path(tmp, "a.wav")), 8000, (np.zeros(800)).astype(np.int16))
                wav, sr = fake.load(str(Path(tmp, "a.wav")))
                assert sr == 8000 and tuple(wav.shape) == (1, 800)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_dictionary_rejects_mismatching_vocab():
    with tempfile.TemporaryDirectory() as tmp:
        v = Path(tmp, "v.yaml"); v.write_text("vocab: {aa: 1}")
        try:
            build_english_dictionary(v, Path(tmp, "d.txt"), cmu={"hello": [["HH", "AH0", "L", "OW1"]]})
            raise AssertionError("expected mismatch error")
        except RuntimeError:
            pass


FAKE_INFER = '''
import argparse, pathlib, re
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt"); ap.add_argument("--folder"); ap.add_argument("--dictionary"); ap.add_argument("--out_formats")
a = ap.parse_args()
d = pathlib.Path(a.folder)
known = {l.split("\\t")[0] for l in pathlib.Path(a.dictionary).read_text().splitlines()}
for lab in d.glob("*.lab"):
    words = lab.read_text().split()
    assert all(w in known for w in words), words
    wav_len = 3.0
    step = wav_len / (len(words) + 1)
    out = ['File type = "ooTextFile"', 'item [1]:', '    class = "IntervalTier"', '    name = "words"']
    t = 0.0
    out += ["    intervals [1]:", "        xmin = 0", f"        xmax = {step}", '        text = "SP"']
    for i, w in enumerate(words):
        out += [f"    intervals [{i+2}]:", f"        xmin = {step*(i+1)}", f"        xmax = {step*(i+2)}", f'        text = "{w}"']
    (d / "TextGrid").mkdir(exist_ok=True)
    (d / "TextGrid" / (lab.stem + ".TextGrid")).write_text("\\n".join(out))
'''


def test_sofa_engine_contract_with_fake_tool():
    from backend.alignment.base import AlignmentContext
    from backend.alignment.engines import external_fa
    from backend.lyrics.models import LyricsLine
    from backend.pipeline_config import ProcessingConfig
    from scipy.io import wavfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src"; src.mkdir()
        (src / "infer.py").write_text(FAKE_INFER)
        dic = tmp / "dict.txt"
        dic.write_text("hello\thh ah l ow\nworld\tw er l d\nthe\tdh ah\nsun\ts ah n\n")
        wav = tmp / "vocal.wav"
        wavfile.write(str(wav), 16000, (0.1 * np.random.default_rng(0).standard_normal(16000 * 16) * 32767).astype(np.int16))
        runtime = {"python": sys.executable, "src_path": str(src), "ckpt_path": str(tmp / "c.ckpt"), "dictionary_path": str(dic)}
        engine = external_fa.SOFAEngine()
        engine._runtime = staticmethod(lambda: runtime)                                  # type: ignore[assignment]
        assert engine.is_available()
        lines = [LyricsLine("Hello, world!", 1.0, 3.0), LyricsLine("The sun", 5.0, 7.0), LyricsLine("Zzyzx unknownword", 9.0, 11.0),
                 LyricsLine("Hello sun", 11.0, 12.0), LyricsLine("The world", 12.5, 13.5)]
        ctx = AlignmentContext(vocal_path=str(wav), config=ProcessingConfig.from_value(1), language="en")
        out = engine.align(lines, ctx)
        w0 = out[0].words
        assert [w.text for w in w0] == ["Hello,", "world!"], w0                          # original tokens kept
        assert w0[0].start > 1.0 - 0.7 and w0[1].end <= 3.0 + 0.7 + 3.1                  # offset by the clip start
        assert out[1].words and not out[2].words                                         # OOV line left for other engines

        # too many unknown words -> engine refuses, router falls back
        unk = [LyricsLine("Zzyzx qqq", 1.0, 3.0), LyricsLine("Xxyx www", 5.0, 7.0)]
        try:
            engine.align(unk, ctx)
            raise AssertionError("expected refusal")
        except RuntimeError as exc:
            assert "unknown words" in str(exc)


# ------------------------------------------------------------------- API actions --
def test_setup_api_actions():
    from _stubs import install_stubs
    install_stubs()
    import main as M
    from backend import spotify_login

    with tempfile.TemporaryDirectory() as tmp:
        store.settings.path = Path(tmp, "settings.json")
        C._manager = C.ComponentManager([_Fake(tmp)], Path(tmp, "m.json"))
        st = M.setup_status()
        assert set(st) == {"core", "system", "repair", "components", "spotify"} and st["spotify"]["connected"] is False
        assert {"python", "gpu", "free_gb", "root", "log_dir"} <= set(st["system"])
        assert M.handle_setup_action("/api/spotify/manual", {"sp_dc": "AbC123"})["ok"]
        assert spotify_login.status()["connected"] and store.spotify_cookie() == "AbC123"
        assert M.handle_setup_action("/api/spotify/disconnect", {})["ok"] and store.spotify_cookie() is None
        assert M.handle_setup_action("/api/setup/install", {"id": "fake"})["ok"]
        for _ in range(40):
            if C._manager.status()[0]["state"] in ("installed", "failed"):
                break
            time.sleep(0.1)
        assert C._manager.status()[0]["state"] == "installed"
        assert M.handle_setup_action("/api/setup/remove", {"id": "fake"})["ok"]
        assert M.handle_setup_action("/api/setup/nope", {})["ok"] is False


def test_spotify_cookie_extraction():
    from http.cookies import SimpleCookie
    from backend import spotify_login
    jar = SimpleCookie(); jar["sp_dc"] = "VALUE"; jar["other"] = "x"
    assert spotify_login._extract([SimpleCookie(), jar]) == "VALUE"
    assert spotify_login._extract([]) is None and spotify_login._extract(None) is None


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
