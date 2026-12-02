# src/backend/setup/sofa.py
"""SOFA (Singing-Oriented Forced Aligner) with the English singing checkpoint.

Install = source from GitHub + checkpoint from Hugging Face + an English
pronunciation dictionary built from CMUdict, then a smoke test. Invocation is
the documented one:

    python infer.py --ckpt <ckpt> --folder <wav+lab folder> --dictionary <dict> --out_formats TextGrid

Licenses: SOFA code is open source; the checkpoint (Silasimo/SOFA-combined)
is CC BY-NC-SA 4.0 -- fine for private use, not for commercial use.
"""
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Optional, Set

from .components import Component, InstallContext
from .core import NO_WINDOW, missing_packages, pip_install, run_logged
from .download import download_file, extract_zip
from .i18n import tr

SOFA_SRC_URL = "https://github.com/qiuqiao/SOFA/archive/refs/heads/main.zip"
HF_BASE = "https://huggingface.co/Silasimo/SOFA-combined/resolve/main/"
CKPT_FILES = ("combined.ckpt", "global_config.yaml", "vocab.yaml")
ALREADY_PROVIDED = {"torch", "torchaudio", "numpy", "scipy", "librosa", "soundfile"}


def strip_pins(requirements_text: str) -> list:
    names = []
    for raw in requirements_text.splitlines():
        line = raw.split("#", 1)[0].strip()
        m = re.match(r"[A-Za-z0-9_.\-]+", line) if line and not line.startswith("-") else None
        if m and m.group(0).lower() not in ALREADY_PROVIDED:
            names.append(m.group(0))
    return names


def phoneme_set_from_vocab(vocab_text: str) -> Set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z]+", vocab_text)}


def build_english_dictionary(vocab_yaml: Path, out_path: Path, cmu: Optional[dict] = None) -> int:
    """word<TAB>phonemes from CMUdict: lower-case, stress digits removed (the
    form the English checkpoint was trained on). Words with phonemes outside the
    checkpoint's vocabulary are dropped. Returns the number of entries."""
    if cmu is None:
        import cmudict
        cmu = cmudict.dict()
    vocab = phoneme_set_from_vocab(Path(vocab_yaml).read_text(encoding="utf-8", errors="ignore"))
    lines, total = [], 0
    for word, prons in sorted(cmu.items()):
        total += 1
        phones = [re.sub(r"\d", "", p).lower() for p in prons[0]]
        if vocab and any(p not in vocab for p in phones):
            continue
        lines.append(f"{word}\t{' '.join(phones)}")
    if total == 0 or len(lines) < 0.5 * total:
        raise RuntimeError(f"Wörterbuch passt nicht zum Modell ({len(lines)} von {total} Wörtern übernommen).")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


RUNNER = Path(__file__).with_name("sofa_runner.py")     # makes torchaudio.load work without torchcodec


def sofa_command(python: str, src: Path, ckpt: Path, dictionary: Path, folder: Path) -> list:
    return [python, str(RUNNER), str(Path(src) / "infer.py"), "--ckpt", str(ckpt), "--folder", str(folder),
            "--dictionary", str(dictionary), "--out_formats", "TextGrid"]


class SofaComponent(Component):
    id = "sofa"
    title = tr("SOFA (Singstimmen-Alignment, Englisch)", "SOFA (singing alignment, English)")
    description = tr("Singstimmen-Aligner für gesungene Texte und gedehnte Vokale. Übernimmt automatisch Zeilen, "
                     "die die Standard-Ausrichtung nicht schafft (ab Stufe „Balanced“); unter "
                     "Einstellungen → Wort-Ausrichtung auch als erste Engine wählbar.",
                     "Singing aligner for sung lyrics and held vowels. Automatically takes over lines the default "
                     "aligner cannot place (from the Balanced tier up); can be made the first engine under "
                     "Settings → Word alignment.")
    size_label = tr("ca. 1,3 GB", "approx. 1.3 GB")
    license_note = tr("Modell: CC BY-NC-SA 4.0 (nur nicht-kommerzielle Nutzung)",
                      "Model: CC BY-NC-SA 4.0 (non-commercial use only)")

    def __init__(self, src_url: str = SOFA_SRC_URL, hf_base: str = HF_BASE):
        self.src_url, self.hf_base = src_url, hf_base

    def install(self, ctx: InstallContext) -> dict:
        d = self.dir
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        src, model = d / "src", d / "model"

        ctx.report(0.02, tr("Lade SOFA-Programm ...", "Downloading SOFA ..."))
        zip_path = d / "sofa_src.zip"
        download_file(self.src_url, zip_path, lambda f, m: ctx.report(0.02 + 0.06 * f, m), "SOFA", min_bytes=1000)
        extract_zip(zip_path, src, strip_top_folder=True)
        zip_path.unlink(missing_ok=True)
        if not (src / "infer.py").exists():
            raise RuntimeError("infer.py fehlt im SOFA-Download.")

        ctx.report(0.10, tr("Installiere benötigte Python-Pakete ...", "Installing required Python packages ..."))
        req = src / "requirements.txt"
        wanted = (strip_pins(req.read_text(encoding="utf-8", errors="ignore")) if req.exists() else []) + ["cmudict"]
        missing = missing_packages(ctx.python, wanted)
        for i, pkg in enumerate(missing):
            ctx.report(0.10 + 0.15 * (i / max(len(missing), 1)), tr(f"Installiere {pkg} ...", f"Installing {pkg} ..."))
            if not pip_install(ctx.python, [pkg], ctx.log):
                raise RuntimeError(f"Paket '{pkg}' konnte nicht installiert werden.")

        for k, name in enumerate(CKPT_FILES):
            base = 0.25 + 0.60 * (k / len(CKPT_FILES))
            span = 0.60 * ((0.9 if name.endswith(".ckpt") else 0.05) / 1.0)
            download_file(self.hf_base + name, model / name,
                          lambda f, m, b=base, s=span: ctx.report(b + s * f, m), name,
                          min_bytes=100)

        ctx.report(0.88, tr("Erzeuge englisches Wörterbuch ...", "Building English dictionary ..."))
        dictionary = d / "dictionary" / "english-cmu.txt"
        count = self._build_dictionary(ctx, model / "vocab.yaml", dictionary)
        ctx.log(f"Wörterbuch: {count} Wörter")

        ctx.report(0.93, tr("Teste SOFA ...", "Testing SOFA ..."))
        self.self_test(ctx, src, model / "combined.ckpt", dictionary)
        ctx.report(1.0, tr("Fertig", "Done"))
        return {"python": ctx.python, "src_path": str(src), "ckpt_path": str(model / "combined.ckpt"),
                "dictionary_path": str(dictionary)}

    @staticmethod
    def _build_dictionary(ctx: InstallContext, vocab: Path, out: Path) -> int:
        # cmudict was just installed into the interpreter that runs SOFA; import it here
        # if this process can see it, otherwise ask that interpreter to build the file.
        try:
            return build_english_dictionary(vocab, out)
        except ImportError:
            code = ("import sys;sys.path.insert(0,sys.argv[1]);"
                    "from backend.setup.sofa import build_english_dictionary as b;"
                    "from pathlib import Path;print(b(Path(sys.argv[2]),Path(sys.argv[3])))")
            res = subprocess.run([ctx.python, "-c", code, str(Path(__file__).resolve().parents[2]),
                                  str(vocab), str(out)], capture_output=True, text=True, creationflags=NO_WINDOW)
            if res.returncode != 0:
                raise RuntimeError(f"Wörterbuch konnte nicht erzeugt werden: {res.stderr[-300:]}")
            return int(res.stdout.strip().splitlines()[-1])

    @staticmethod
    def self_test(ctx: InstallContext, src: Path, ckpt: Path, dictionary: Path) -> None:
        """Align a 2 s test tone against 'hello world'. Only checks that the whole
        toolchain runs and writes a TextGrid -- not that the result is meaningful."""
        import math
        import struct
        with tempfile.TemporaryDirectory(prefix="sofa_test_") as tmp:
            folder = Path(tmp)
            with wave.open(str(folder / "t.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100)
                w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 44100)))
                                       for i in range(44100 * 2)))
            (folder / "t.lab").write_text("hello world", encoding="utf-8")
            lines = []

            def keep(line: str) -> None:
                lines.append(line)
                ctx.log(line)

            code = run_logged(sofa_command(ctx.python, src, ckpt, dictionary, folder), keep, cwd=src, timeout=600)
            if code != 0 or not list(folder.rglob("t.TextGrid")):
                raise RuntimeError(f"SOFA-Selbsttest fehlgeschlagen (Exit {code}): {' | '.join(lines[-4:])}")
