"""Offline tests for the HubertFA and FireRedASR add-ons.

Upstream is replaced by small fake projects served from a local HTTP server (source zip, model files,
release asset list, Hugging Face file list). What is verified is OUR side of the contract: the layout
discovery, the argument-variant self-test, the chunking, the timestamp offsetting, the engines and the
clean failure paths -- not the upstream models themselves (that needs the real downloads).

    python tests/test_addons.py
"""
import os

os.environ.setdefault("YTK_LANG", "en")

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from _stubs import install_stubs                                            # noqa: E402

install_stubs()

from test_setup import serve                                                # noqa: E402

from backend.setup import components as C                                   # noqa: E402
from backend.setup import firered as F                                      # noqa: E402
from backend.setup import firered_worker as W                               # noqa: E402
from backend.setup import hubertfa as H                                     # noqa: E402
from backend.setup import paths, pyreq                                      # noqa: E402


# ------------------------------------------------------------------ requirements --
def test_requirement_filter_keeps_protected_and_heavy_packages_out():
    text = ("torch>=2.0\ntorchaudio\nnumpy<2\nonnxruntime-gpu\nvllm\ngradio==4\n# c\n-r other.txt\n"
            "git+https://x/y.git\nkaldi_native_fbank>=1.0\nsentencepiece\n"
            "pywin32; sys_platform == 'win32'\nuvloop; sys_platform != 'win32'\nPyYAML>=6  # trailing\n")
    got = pyreq.filter_requirements(text, extra=["cmudict"])
    assert "torch" not in got and "numpy" not in got and "onnxruntime-gpu" not in got and "vllm" not in got
    assert "gradio" not in got and "git+https://x/y.git" not in got
    assert {"kaldi_native_fbank", "sentencepiece", "PyYAML", "cmudict"} <= set(got)
    assert ("pywin32" in got) == (sys.platform == "win32") and ("uvloop" in got) == (sys.platform != "win32")


def test_missing_module_is_mapped_to_a_distribution():
    assert pyreq.missing_module(["x", "ModuleNotFoundError: No module named 'yaml'"]) == "PyYAML"
    assert pyreq.missing_module(["ModuleNotFoundError: No module named 'kaldi_native_fbank.sub'"]) == "kaldi-native-fbank"
    assert pyreq.missing_module(["all fine"]) is None


def test_run_with_repair_installs_each_missing_module_once():
    installed, state = [], {"calls": 0}
    orig = pyreq.pip_install
    pyreq.pip_install = lambda python, pkgs, log, index_url=None: installed.append(pkgs[0]) or True
    ctx = type("Ctx", (), {"python": sys.executable, "report": lambda *a: None, "log": lambda *a: None})()
    try:
        def run_once():
            state["calls"] += 1
            if state["calls"] == 1:
                return False, ["ModuleNotFoundError: No module named 'foo_bar'"]
            if state["calls"] == 2:
                return False, ["ModuleNotFoundError: No module named 'baz'"]
            return True, ["ok"]
        ok, _ = pyreq.run_with_repair(ctx, run_once)
        assert ok and installed == ["foo-bar", "baz"]

        installed.clear(); state["calls"] = 0
        ok, lines = pyreq.run_with_repair(ctx, lambda: (False, ["ModuleNotFoundError: No module named 'loop'"]))
        assert not ok and installed == ["loop"]                       # same module twice -> give up, no endless loop

        installed.clear()
        ok, _ = pyreq.run_with_repair(ctx, lambda: (False, ["ModuleNotFoundError: No module named 'torch'"]))
        assert not ok and installed == []                             # the app's own packages are never touched
    finally:
        pyreq.pip_install = orig


# --------------------------------------------------------------------- downloads --
def test_download_resumes_after_a_dropped_connection_and_survives_servers_without_range():
    import http.server
    import threading
    from backend.setup.download import download_file

    payload = os.urandom(3_000_000)
    state = {"requests": []}

    class Flaky(http.server.BaseHTTPRequestHandler):
        supports_range = True

        def log_message(self, *a):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            state["requests"].append(rng)
            start = int(rng.split("=")[1].split("-")[0]) if (rng and self.supports_range) else 0
            body = payload[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if len(state["requests"]) == 1:                           # only the first request dies
                self.wfile.write(body[:1_200_000])               # connection dies half way
                self.wfile.flush()
                self.connection.close()
                return
            self.wfile.write(body)

    for supports_range in (True, False):
        Flaky.supports_range = supports_range
        state["requests"] = []
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Flaky)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as tmp:
            out = download_file(f"http://127.0.0.1:{srv.server_address[1]}/big.bin", Path(tmp, "big.bin"), retries=3)
            assert out.read_bytes() == payload and not list(Path(tmp).glob("*.part"))
        assert len(state["requests"]) == 2
        assert state["requests"][0] is None and str(state["requests"][1]).startswith("bytes=")   # retry asks to resume;
        # a server that ignores Range answers 200 with the whole file and the client restarts cleanly (checked above)
        srv.shutdown()


# ----------------------------------------------------------------------- HubertFA --
def test_release_asset_parsing_and_choice():
    api = json.dumps({"assets": [{"name": "m_old_dict.zip", "browser_download_url": "https://x/a.zip", "size": 5},
                                 {"name": "1218_hfa_model_new_dict.zip", "browser_download_url": "https://x/b.zip", "size": 4}]})
    assets = H.parse_api_assets(api)
    assert [a[0] for a in H.pick_model_assets(assets)] == ["1218_hfa_model_new_dict.zip"]     # new dictionary wins
    page = ('<a href="/wolfgitpr/HubertFA/releases/download/v0.0.7/1218_hfa_model_new_dict.zip">x</a>'
            '<a href="/wolfgitpr/HubertFA/archive/refs/tags/v0.0.7.zip">Source code</a>')
    html_assets = H.parse_expanded_assets(page)
    assert html_assets == [("1218_hfa_model_new_dict.zip",
                            "https://github.com/wolfgitpr/HubertFA/releases/download/v0.0.7/1218_hfa_model_new_dict.zip", 0)]
    assert H.parse_api_assets("not json") == []
    # API fails (rate limit) -> the HTML listing is used
    calls = []

    def fetch(url):
        calls.append(url)
        if "api.github.com" in url:
            raise OSError("403")
        return page
    assert H.find_release_assets(fetch)[0][0].endswith(".zip") and len(calls) == 2
    try:
        H.find_release_assets(lambda url: "")
        raise AssertionError("expected failure")
    except RuntimeError:
        pass


def _fake_dictionary(n=1500):
    base = ["hello\thh ah l ow", "world\tw er l d", "the\tdh ah", "sun\ts ah n", "shine\tsh ay n"]
    return "\n".join(base + [f"w{i}x\tah" for i in range(n)]) + "\n"


FAKE_ONNX_INFER = r'''
import argparse, pathlib, sys
ap = argparse.ArgumentParser()
ap.add_argument("--onnx_path", "-m"); ap.add_argument("--wav_folder", "-wf"); ap.add_argument("--language", "-l")
ap.add_argument("--dictionary", "-d", default=None); ap.add_argument("--out_path", "-o", default=None)
a = ap.parse_args()
mode = "__MODE__"
if mode == "never":
    sys.exit("model not understood")
p = pathlib.Path(a.onnx_path)
if mode == "folder" and not p.is_dir():
    sys.exit("onnx_path must be a folder")
if mode == "file" and not p.is_file():
    sys.exit("onnx_path must be the .onnx file")
if mode == "nodict" and a.dictionary:
    sys.exit("unrecognized arguments: --dictionary")
assert a.language == "en"
known = None
if a.dictionary:
    known = {l.split("\t")[0] for l in pathlib.Path(a.dictionary).read_text().splitlines()}
d = pathlib.Path(a.wav_folder)
for lab in d.rglob("*.lab"):
    words = lab.read_text().split()
    if known is not None:
        assert all(w in known for w in words), words
    step = 3.0 / (len(words) + 1)
    out = ['File type = "ooTextFile"', 'item [1]:', '    class = "IntervalTier"', '    name = "words"',
           "    intervals [1]:", "        xmin = 0", f"        xmax = {step}", '        text = "AP"']
    for i, w in enumerate(words):
        out += [f"    intervals [{i+2}]:", f"        xmin = {step*(i+1)}", f"        xmax = {step*(i+2)}", f'        text = "{w}"']
    (lab.parent / "TextGrid").mkdir(exist_ok=True)
    (lab.parent / "TextGrid" / (lab.stem + ".TextGrid")).write_text("\n".join(out))
'''


def _build_hubertfa_upstream(root: Path, mode: str, with_dict=True) -> str:
    """Serve a fake HubertFA source tag zip + a fake model zip; returns the base url."""
    srv_dir = root / "srv"; srv_dir.mkdir()
    with zipfile.ZipFile(srv_dir / "src.zip", "w") as zf:
        zf.writestr("HubertFA-0.0.7/onnx_infer.py", FAKE_ONNX_INFER.replace("__MODE__", mode))
        zf.writestr("HubertFA-0.0.7/requirements_onnx.txt", "numpy\nonnxruntime\n")
        if with_dict:
            zf.writestr("HubertFA-0.0.7/dictionaries/ds_cmudict-07b.txt", _fake_dictionary())
    with zipfile.ZipFile(srv_dir / "model.zip", "w") as zf:
        zf.writestr("1218_hfa_model_new_dict/model.onnx", b"\0" * 2048)
        zf.writestr("1218_hfa_model_new_dict/config.json", "{}")
    srv, base = serve(srv_dir)
    return srv, base


def _component(base: str, root: Path, asset_name="1218_hfa_model_new_dict.zip") -> H.HubertFAComponent:
    paths.COMPONENTS_DIR = root / "components"                                      # keep installs inside the temp dir
    return H.HubertFAComponent(src_url=base + "src.zip", finder=lambda: [(asset_name, base + "model.zip", 2000)])


def _install(comp, tmp) -> dict:
    mgr = C.ComponentManager([comp], Path(tmp, "m.json"))
    assert mgr.install("hubertfa", background=False)
    return mgr, mgr.status()[0]


def test_hubertfa_install_discovers_layout_and_picks_working_variant():
    for mode, want_dict, want_file in (("folder", True, False), ("file", True, True), ("nodict", False, False)):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            srv, base = _build_hubertfa_upstream(tmp, mode)
            comp = _component(base, tmp)
            mgr, st = _install(comp, tmp)
            assert st["state"] == "installed", (mode, st)
            rt = mgr.runtime("hubertfa")
            assert rt["use_dictionary"] is want_dict, (mode, rt)
            assert Path(rt["onnx_path"]).name == ("model.onnx" if want_file else "1218_hfa_model_new_dict"), (mode, rt)
            assert Path(rt["dictionary_path"]).name == "ds_cmudict-07b.txt" and rt["language"] == "en"
            cmd = H.runtime_command(rt, Path("/w"))
            assert cmd[1:3] == ["-X", "utf8"] and ("--dictionary" in cmd) is want_dict
            srv.shutdown()


def test_hubertfa_install_fails_cleanly_without_dictionary_or_working_tool():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        srv, base = _build_hubertfa_upstream(tmp, "folder", with_dict=False)
        mgr, st = _install(_component(base, tmp), tmp)
        assert st["state"] == "failed" and "dictionary" in st["error"].lower() and not (tmp / "components" / "hubertfa").exists()
        srv.shutdown()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        srv, base = _build_hubertfa_upstream(tmp, "never")                  # tool rejects every onnx_path variant
        mgr, st = _install(_component(base, tmp), tmp)
        assert st["state"] == "failed" and "self-test" in st["error"].lower() and "model not understood" in st["error"]
        assert mgr.runtime("hubertfa") is None and not (tmp / "components" / "hubertfa").exists()
        srv.shutdown()


def test_hubertfa_engine_aligns_through_the_installed_component():
    from backend.alignment.base import AlignmentContext
    from backend.alignment.engines import external_fa
    from backend.lyrics.models import LyricsLine
    from backend.pipeline_config import ProcessingConfig
    from scipy.io import wavfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        srv, base = _build_hubertfa_upstream(tmp, "folder")
        mgr, st = _install(_component(base, tmp), tmp)
        assert st["state"] == "installed"
        rt = mgr.runtime("hubertfa")
        wav = tmp / "vocal.wav"
        wavfile.write(str(wav), 16000, (0.1 * np.random.default_rng(0).standard_normal(16000 * 16) * 32767).astype(np.int16))
        engine = external_fa.HubertFAEngine()
        engine._runtime = staticmethod(lambda: rt)                                           # type: ignore[assignment]
        assert engine.is_available() and engine.can_handle(AlignmentContext(str(wav), ProcessingConfig.from_value(1), language="en"))
        assert not engine.can_handle(AlignmentContext(str(wav), ProcessingConfig.from_value(1), language="de"))
        lines = [LyricsLine("Hello, world!", 1.0, 3.0), LyricsLine("The sun", 5.0, 7.0), LyricsLine("Zzyzx unknownword", 9.0, 11.0),
                 LyricsLine("Hello sun", 11.0, 12.0), LyricsLine("The world", 12.5, 13.5)]
        out = engine.align(lines, AlignmentContext(str(wav), ProcessingConfig.from_value(1), language="en"))
        assert [w.text for w in out[0].words] == ["Hello,", "world!"]                       # original tokens kept
        assert out[1].words and not out[2].words                                              # OOV line left to other engines
        srv.shutdown()


# ---------------------------------------------------------------------- FireRedASR --
def test_chunk_planner_covers_everything_and_cuts_in_quiet_spots():
    sr = W.SR
    rng = np.random.default_rng(1)
    sig = (0.3 * rng.standard_normal(sr * 100)).astype(np.float32)
    quiet = int(27.5 * sr)
    sig[quiet:quiet + int(0.4 * sr)] *= 0.01                       # a pause shortly before the first 30 s boundary
    plan = W.plan_chunks(sig, sr)
    assert plan[0][0] == 0 and plan[-1][1] == len(sig)
    assert all(a[1] == b[0] for a, b in zip(plan, plan[1:]))        # contiguous
    assert all((e - s) <= 30 * sr for s, e in plan) and len(plan) >= 4
    assert quiet <= plan[0][1] <= quiet + int(0.4 * sr), plan[0]   # first cut lands in the pause
    assert W.plan_chunks(sig[: 20 * sr], sr) == [(0, 20 * sr)]      # short input: one chunk


def test_collect_words_shifts_chunks_onto_the_song_timeline():
    res = [{"confidence": 0.9, "timestamp": [("hello", 0.5, 1.0), (" ", 1.0, 1.1)]},
           {"confidence": 0.8, "timestamp": [("world", 0.2, 0.9)]}, {"timestamp": None}]
    words = W.collect_words(res, [10.0, 40.0, 70.0])
    assert [(w["word"], w["start"], w["end"]) for w in words] == [("hello", 10.5, 11.0), ("world", 40.2, 40.9)]


FAKE_FIRERED_PKG = {
    "fireredasr2s/__init__.py": "",
    "fireredasr2s/fireredasr2/__init__.py": '''
import wave
from dataclasses import dataclass


@dataclass
class FireRedAsr2Config:
    use_gpu: bool = True
    use_half: bool = False
    beam_size: int = 3
    nbest: int = 1
    decode_max_len: int = 0
    softmax_smoothing: float = 1.25
    aed_length_penalty: float = 0.6
    eos_penalty: float = 1.0
    return_timestamp: bool = False


class FireRedAsr2:
    @classmethod
    def from_pretrained(cls, kind, model_dir, config):
        assert kind == "aed" and config.return_timestamp and not config.use_half
        import os
        assert any(f.endswith(".pth.tar") for f in os.listdir(model_dir))
        return cls()

    def transcribe(self, uttids, wav_paths):
        out = []
        for u, p in zip(uttids, wav_paths):
            with wave.open(p) as w:
                dur = w.getnframes() / w.getframerate()
                assert w.getframerate() == 16000 and w.getnchannels() == 1 and dur <= 60
            out.append({"uttid": u, "text": "one two", "confidence": 0.9,
                        "timestamp": [("one", 0.1, 0.5), ("two", dur - 0.6, dur - 0.1)]})
        return out
''',
}


def _write_fake_firered(src: Path) -> None:
    for rel, body in FAKE_FIRERED_PKG.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(body, encoding="utf-8")


def _tone_wav(path: Path, seconds: float, sr: int = 16000) -> None:
    from scipy.io import wavfile
    t = np.arange(int(seconds * sr)) / sr
    wavfile.write(str(path), sr, (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16))


def test_firered_worker_chunks_long_audio_and_offsets_words():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, model = tmp / "src", tmp / "model"
        _write_fake_firered(src)
        model.mkdir(); (model / "model.pth.tar").write_bytes(b"x")
        wav = tmp / "long.wav"
        _tone_wav(wav, 75.0)
        res = F.transcribe(str(wav), {"python": sys.executable, "src_path": str(src), "model_path": str(model)}, timeout=120)
        starts = [w["start"] for w in res]
        assert len(res) >= 6 and starts == sorted(starts)                       # >= 3 chunks x 2 words, in order
        assert max(w["end"] for w in res) <= 75.0 + 0.01 and min(starts) < 1.0
        assert all(set(w) == {"word", "start", "end", "confidence"} for w in res)
        silent = tmp / "silent.wav"
        from scipy.io import wavfile
        wavfile.write(str(silent), 16000, np.zeros(16000 * 5, dtype=np.int16))
        assert F.transcribe(str(silent), {"python": sys.executable, "src_path": str(src), "model_path": str(model)}) == []


def test_firered_worker_reports_failures():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, model = tmp / "src", tmp / "model"
        model.mkdir(); (model / "model.pth.tar").write_bytes(b"x")
        (src / "fireredasr2s" / "fireredasr2").mkdir(parents=True)
        (src / "fireredasr2s" / "__init__.py").write_text("")
        (src / "fireredasr2s" / "fireredasr2" / "__init__.py").write_text(
            "from dataclasses import dataclass\n@dataclass\nclass FireRedAsr2Config:\n    use_gpu: bool = False\n"
            "class FireRedAsr2:\n    @classmethod\n    def from_pretrained(cls, *a):\n        return cls()\n")   # no return_timestamp: old upstream
        wav = tmp / "a.wav"; _tone_wav(wav, 3.0)
        try:
            F.transcribe(str(wav), {"python": sys.executable, "src_path": str(src), "model_path": str(model)})
            raise AssertionError("expected failure")
        except RuntimeError as exc:
            assert "return_timestamp" in str(exc)


def test_firered_install_end_to_end_with_fake_upstream():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        srv_dir = tmp / "srv"; srv_dir.mkdir()
        with zipfile.ZipFile(srv_dir / "src.zip", "w") as zf:
            for rel, body in FAKE_FIRERED_PKG.items():
                zf.writestr("FireRedASR2S-main/" + rel, body)
            zf.writestr("FireRedASR2S-main/requirements.txt", "torch>=2\ngradio\nvllm\nnumpy\n")
        api = srv_dir / "api" / "models" / "Fake" / "FireRedASR2-AED" / "tree"; api.mkdir(parents=True)
        files = {"model.pth.tar": b"w" * 4096, "cmvn.ark": b"c" * 10, "dict.txt": b"d" * 10, "sub/tokenizer.model": b"t" * 20}
        (api / "main").write_text(json.dumps([{"type": "file", "path": k, "size": len(v)} for k, v in files.items()]
                                             + [{"type": "directory", "path": "sub"}]))
        res = srv_dir / "Fake" / "FireRedASR2-AED" / "resolve" / "main"
        for k, v in files.items():
            (res / k).parent.mkdir(parents=True, exist_ok=True)
            (res / k).write_bytes(v)
        srv, base = serve(srv_dir)
        F.MIN_WEIGHTS_BYTES = 1000
        paths.COMPONENTS_DIR = tmp / "components"
        comp = F.FireRedComponent(src_url=base + "src.zip", repo="Fake/FireRedASR2-AED", hf_base=base)
        mgr = C.ComponentManager([comp], Path(tmp, "m.json"))
        assert mgr.install("firered", background=False)
        st = mgr.status()[0]
        assert st["state"] == "installed", st
        rt = mgr.runtime("firered")
        assert (Path(rt["model_path"]) / "sub" / "tokenizer.model").exists()           # sub-folders are downloaded too
        wav = tmp / "t.wav"; _tone_wav(wav, 4.0)
        assert [w["word"] for w in F.transcribe(str(wav), rt)] == ["one", "two"]

        # the engine goes through the installed component and the shared text-diff aligner
        from backend.alignment.engines import FireRedEngine
        eng = FireRedEngine()
        eng._runtime = staticmethod(lambda: rt)                                          # type: ignore[assignment]
        assert eng.is_available()
        os.environ.pop("FIRERED_TRANSCRIBER", None)
        words = eng._load()(str(wav))
        assert len(words) == 2

        (Path(rt["model_path"]) / "model.pth.tar").unlink()                              # damaged install is noticed
        assert mgr.runtime("firered") is None
        srv.shutdown()
        F.MIN_WEIGHTS_BYTES = 50_000_000


def test_firered_engine_is_unavailable_without_addon_or_override():
    from backend.alignment.engines import FireRedEngine
    os.environ.pop("FIRERED_TRANSCRIBER", None)
    eng = FireRedEngine()
    eng._runtime = staticmethod(lambda: None)                                            # type: ignore[assignment]
    assert not eng.is_available()


def test_manager_lists_both_addons_as_installable():
    C._manager = None
    ids = {s["id"]: s for s in C.get_manager().status()}
    assert ids["hubertfa"]["state"] != "unavailable" and ids["firered"]["state"] != "unavailable"
    C._manager = None


if __name__ == "__main__":
    failed = 0
    _components_dir = paths.COMPONENTS_DIR
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                paths.COMPONENTS_DIR = _components_dir
                print("PASS", name)
            except Exception as exc:                                                     # noqa: BLE001
                failed += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, exc)
    sys.exit(1 if failed else 0)
