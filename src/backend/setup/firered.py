# src/backend/setup/firered.py
"""FireRedASR2-AED (https://github.com/FireRedTeam/FireRedASR2S) for metal screams / growls and other
vocals where Whisper and wav2vec2 lose the thread. English and Mandarin.

Install = source from GitHub + model repo FireRedTeam/FireRedASR2-AED from Hugging Face + the packages the
source asks for (except those the app owns), then a smoke test that really loads the model and runs it
on a test tone. Use = `transcribe()` starts `firered_worker.py` in the add-on's Python and reads back the
word timestamps (see that file for the chunking: upstream accepts at most 60 s per input).

Licence: Apache-2.0 (code and weights). Upstream has only tested Linux; on Windows the self-test decides.
"""
import json
import math
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List, Optional, Tuple

from . import pyreq
from .components import Component, InstallContext
from .core import NO_WINDOW, run_logged
from .download import download_file, extract_zip
from .hf_models import HF_BASE, download_repo_snapshot
from .i18n import tr

SRC_URL = "https://github.com/FireRedTeam/FireRedASR2S/archive/refs/heads/main.zip"
MODEL_REPO = "FireRedTeam/FireRedASR2-AED"
WORKER = Path(__file__).with_name("firered_worker.py")
MIN_WEIGHTS_BYTES = 50_000_000
WEIGHT_SUFFIXES = (".tar", ".pt", ".pth", ".bin", ".safetensors", ".ckpt")


def has_weights(model_dir: Path) -> bool:
    d = Path(model_dir)
    return d.is_dir() and any(p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES and p.stat().st_size >= MIN_WEIGHTS_BYTES
                              for p in d.rglob("*"))


def worker_command(python: str, src: Path, model: Path, wav: str, out: Path, cpu: bool = False) -> List[str]:
    cmd = [python, "-X", "utf8", str(WORKER), "--src", str(src), "--model", str(model), "--wav", str(wav), "--out", str(out)]
    if cpu:
        cmd.append("--cpu")
    return cmd


def transcribe(wav_path: str, runtime: dict, timeout: int = 3600) -> List[dict]:
    """[{'word', 'start', 'end', 'confidence'}] for the whole file. Raises RuntimeError on any failure."""
    with tempfile.TemporaryDirectory(prefix="firered_run_") as tmp:
        out = Path(tmp, "result.json")
        proc = subprocess.run(worker_command(runtime["python"], Path(runtime["src_path"]), Path(runtime["model_path"]),
                                             wav_path, out),
                              capture_output=True, text=True, errors="replace", timeout=timeout, creationflags=NO_WINDOW)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"FireRedASR worker exited {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
        return json.loads(out.read_text(encoding="utf-8")).get("words", [])


class FireRedComponent(Component):
    id = "firered"
    title = tr("FireRedASR (Screams / Growls)", "FireRedASR (screams / growls)")
    description = tr("Spracherkennung mit Wortzeiten für extreme Gesangsstile wie Metal (Englisch, Mandarin). "
                     "Wird in der Stufe „Maximum Accuracy“ bei solchen Liedern automatisch genutzt.",
                     "Speech recognition with word timing for extreme vocal styles such as metal (English, Mandarin). "
                     "Used automatically for such songs in the Maximum Accuracy tier.")
    size_label = tr("ca. 4,7 GB", "approx. 4.7 GB")
    license_note = "Apache-2.0"

    def __init__(self, src_url: str = SRC_URL, repo: str = MODEL_REPO, hf_base: str = HF_BASE):
        self.src_url, self.repo, self.hf_base = src_url, repo, hf_base

    def verify(self, runtime: dict) -> bool:
        return super().verify(runtime) and has_weights(Path(runtime["model_path"]))

    def install(self, ctx: InstallContext) -> dict:
        d = self.dir
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        src, model = d / "src", d / "model"

        ctx.report(0.01, tr("Lade FireRedASR-Programm ...", "Downloading FireRedASR ..."))
        zip_path = d / "firered_src.zip"
        download_file(self.src_url, zip_path, lambda f, m: ctx.report(0.01 + 0.03 * f, m), "FireRedASR2S", min_bytes=1000)
        extract_zip(zip_path, src, strip_top_folder=True)
        zip_path.unlink(missing_ok=True)
        if not (src / "fireredasr2s" / "fireredasr2").exists():
            raise RuntimeError(tr("Das FireRedASR2S-Paket hat nicht die erwartete Struktur (fireredasr2s/fireredasr2 fehlt).",
                                  "The FireRedASR2S download does not have the expected layout (fireredasr2s/fireredasr2 missing)."))

        ctx.report(0.05, tr("Installiere benötigte Python-Pakete ...", "Installing required Python packages ..."))
        req = src / "requirements.txt"
        wanted = pyreq.filter_requirements(req.read_text(encoding="utf-8", errors="ignore")) if req.exists() else []
        installed = pyreq.install_missing(ctx, wanted, span=(0.05, 0.12))
        ctx.log(f"packages installed: {installed or 'none needed'}")

        ctx.report(0.13, tr("Lade das Modell (groß) ...", "Downloading the model (large) ..."))
        files = download_repo_snapshot(ctx, self.repo, model, 0.13, 0.9, self.hf_base)
        if not has_weights(model):
            raise RuntimeError(tr("Im Modell-Download fehlen die Gewichte.", "The model download contains no weights file.")
                               + f" ({', '.join(files[:8])})")

        ctx.report(0.92, tr("Teste FireRedASR (lädt das Modell) ...", "Testing FireRedASR (loads the model) ..."))
        self.self_test(ctx, src, model)
        ctx.report(1.0, tr("Fertig", "Done"))
        return {"python": ctx.python, "src_path": str(src), "model_path": str(model)}

    @staticmethod
    def self_test(ctx: InstallContext, src: Path, model: Path) -> None:
        """Run the worker on a 3 s test tone: the model must load and transcribe without error and the worker
        must write its JSON. (What a tone transcribes to is irrelevant.)"""
        with tempfile.TemporaryDirectory(prefix="firered_test_") as tmp:
            wav, out = Path(tmp, "t.wav"), Path(tmp, "t.json")
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 16000)))
                                       for i in range(16000 * 3)))

            def run_once() -> Tuple[bool, List[str]]:
                out.unlink(missing_ok=True)
                lines: List[str] = []

                def keep(line: str) -> None:
                    lines.append(line)
                    ctx.log(line)

                code = run_logged(worker_command(ctx.python, src, model, str(wav), out), keep, cwd=src, timeout=1800)
                ok = code == 0 and out.exists()
                if ok:
                    try:
                        ok = isinstance(json.loads(out.read_text(encoding="utf-8")).get("words"), list)
                    except ValueError:
                        ok = False
                if not ok:
                    lines.append(f"exit {code}, result {'written' if out.exists() else 'missing'}")
                return ok, lines

            ok, lines = pyreq.run_with_repair(ctx, run_once, span=(0.92, 0.99))
            if not ok:
                raise RuntimeError(tr("FireRedASR-Selbsttest fehlgeschlagen: ", "FireRedASR self-test failed: ")
                                   + " | ".join(lines[-4:])[-700:])
