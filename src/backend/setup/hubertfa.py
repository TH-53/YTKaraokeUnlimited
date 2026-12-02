# src/backend/setup/hubertfa.py
"""HubertFA (Hubert-based forced aligner for singing, https://github.com/wolfgitpr/HubertFA).

Install = source of the release tag + the ONNX model from that release + the English (CMUdict based)
pronunciation dictionary, then a smoke test. The ONNX route is used on purpose: it needs only
onnxruntime (already part of the app) and no particular torch version.

Upstream documents the invocation as

    python onnx_infer.py --onnx_path <model> --wav_folder <wav+lab folder> --language en [--dictionary <file>]

but not whether `--onnx_path` wants the model folder or the .onnx file, nor where the dictionary of a
release lives. Instead of guessing, the installer looks at what it downloaded and the self-test tries the
argument variants in order; the one that produces a TextGrid is recorded and used from then on. If none
works, the install fails with the tool's own output and leaves nothing behind.

Only English is enabled: the app's lyrics are text, HubertFA's Chinese/Japanese models expect pinyin or
romaji, which we cannot produce reliably.
"""
import html
import json
import math
import re
import shutil
import struct
import tempfile
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import pyreq
from .components import Component, InstallContext
from .core import run_logged
from .download import UA, download_file, extract_zip
from .i18n import tr

GH_REPO = "wolfgitpr/HubertFA"
RELEASE_TAG = "v0.0.7"          # code and ONNX model of one release belong together
SRC_URL = f"https://github.com/{GH_REPO}/archive/refs/tags/{RELEASE_TAG}.zip"
API_RELEASE = f"https://api.github.com/repos/{GH_REPO}/releases/tags/{RELEASE_TAG}"
EXPANDED_ASSETS = f"https://github.com/{GH_REPO}/releases/expanded_assets/{RELEASE_TAG}"
LANGUAGE = "en"
MIN_DICT_ENTRIES = 1000
ASSET_EXTS = (".zip", ".onnx", ".json", ".txt", ".yaml", ".yml")


# ------------------------------------------------------------------ release discovery --
def _get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/vnd.github+json, text/html"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_api_assets(text: str) -> List[Tuple[str, str, int]]:
    """(name, download url, size) from the GitHub 'release by tag' API answer."""
    try:
        data = json.loads(text)
    except ValueError:
        return []
    return [(a["name"], a["browser_download_url"], int(a.get("size") or 0))
            for a in (data.get("assets") or []) if a.get("name") and a.get("browser_download_url")]


def parse_expanded_assets(page: str) -> List[Tuple[str, str, int]]:
    """Same, from the HTML fragment GitHub serves for a release's asset list (no API quota needed)."""
    out, seen = [], set()
    for href in re.findall(r'href="(/[^"]+/releases/download/[^"]+)"', page):
        url = "https://github.com" + html.unescape(href)
        if url not in seen:
            seen.add(url)
            out.append((urllib.parse.unquote(url.rsplit("/", 1)[-1]), url, 0))
    return out


def find_release_assets(fetch: Callable[[str], str] = _get_text) -> List[Tuple[str, str, int]]:
    last: Optional[Exception] = None
    for url, parse in ((API_RELEASE, parse_api_assets), (EXPANDED_ASSETS, parse_expanded_assets)):
        try:
            assets = parse(fetch(url))
            if assets:
                return assets
        except Exception as exc:                                   # noqa: BLE001  (rate limit, offline ...)
            last = exc
    raise RuntimeError(tr("Die HubertFA-Modelldatei wurde auf GitHub nicht gefunden.",
                          "The HubertFA model file was not found on GitHub.") + (f" ({last})" if last else ""))


def pick_model_assets(assets: List[Tuple[str, str, int]]) -> List[Tuple[str, str, int]]:
    """What to download. One model archive when there is one (preferring the new dictionary build,
    then the biggest); otherwise the loose model files."""
    usable = [a for a in assets if a[0].lower().endswith(ASSET_EXTS) and "source" not in a[0].lower()]
    zips = [a for a in usable if a[0].lower().endswith(".zip")]
    if zips:
        zips.sort(key=lambda a: (("new_dict" in a[0].lower()) + ("hfa" in a[0].lower()), a[2]), reverse=True)
        return zips[:1]
    return [a for a in usable if not a[0].lower().endswith(".zip")]


# --------------------------------------------------------------------- local layout --
def find_onnx(model_dir: Path) -> Optional[Path]:
    exact = sorted(Path(model_dir).rglob("model.onnx"))
    if exact:
        return exact[0]
    onnx = sorted(Path(model_dir).rglob("*.onnx"), key=lambda p: p.stat().st_size, reverse=True)
    return onnx[0] if onnx else None


def read_dictionary(path: Path) -> Dict[str, str]:
    """lower-case word -> word as spelled in the file (the .lab must use the file's spelling)."""
    words: Dict[str, str] = {}
    for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if "\t" in ln:
            w = ln.split("\t", 1)[0].strip()
            if w:
                words.setdefault(w.lower(), w)
    return words


def find_dictionary(model_dir: Path, src: Path) -> Optional[Path]:
    """The English dictionary: a CMUdict-based file shipped with the model, else with the source."""
    pools = [sorted(Path(model_dir).rglob("*.txt")), sorted((Path(src) / "dictionaries").rglob("*.txt"))]
    for pool in pools:
        cands = [p for p in pool if "cmudict" in p.name.lower()]
        cands += [p for p in pool if "cmudict" not in p.name.lower() and "dict" in p.name.lower()]
        for p in sorted(cands, key=lambda p: ("cmudict" not in p.name.lower(), p.name)):
            if len(read_dictionary(p)) >= MIN_DICT_ENTRIES:
                return p
    return None


def hubertfa_command(python: str, src: Path, onnx_arg: Path, dictionary: Optional[Path], folder: Path,
                     language: str = LANGUAGE, use_dictionary: bool = True) -> List[str]:
    runner = Path(__file__).with_name("ort_runner.py")      # lets a retry force the CPU provider
    cmd = [python, "-X", "utf8", str(runner), str(Path(src) / "onnx_infer.py"), "--onnx_path", str(onnx_arg),
           "--wav_folder", str(folder), "--language", language]
    if use_dictionary and dictionary:
        cmd += ["--dictionary", str(dictionary)]
    return cmd


def runtime_command(rt: dict, folder: Path) -> List[str]:
    return hubertfa_command(rt["python"], Path(rt["src_path"]), Path(rt["onnx_path"]), Path(rt["dictionary_path"]),
                            folder, rt.get("language", LANGUAGE), bool(rt.get("use_dictionary", True)))


# ------------------------------------------------------------------------ component --
class HubertFAComponent(Component):
    id = "hubertfa"
    title = tr("HubertFA (Singstimmen-Alignment, Englisch)", "HubertFA (singing alignment, English)")
    description = tr("Zweiter Singstimmen-Aligner (neben SOFA). Übernimmt Zeilen, die weder die Standard-Ausrichtung "
                     "noch SOFA schaffen (ab Stufe „Balanced“); unter Einstellungen → Wort-Ausrichtung auch als erste Engine wählbar.",
                     "Second singing aligner (next to SOFA). Takes over lines neither the default aligner nor SOFA "
                     "can place (from the Balanced tier up); can be made the first engine under Settings → Word alignment.")
    size_label = tr("ca. 0,5 GB", "approx. 0.5 GB")
    license_note = tr("Code: Apache-2.0. Modell: Lizenz laut GitHub-Release prüfen.",
                      "Code: Apache-2.0. Model: check the licence on the GitHub release.")

    def __init__(self, src_url: str = SRC_URL, finder: Callable[[], List[Tuple[str, str, int]]] = find_release_assets):
        self.src_url, self.finder = src_url, finder

    def install(self, ctx: InstallContext) -> dict:
        d = self.dir
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        src, model = d / "src", d / "model"

        ctx.report(0.02, tr("Lade HubertFA-Programm ...", "Downloading HubertFA ..."))
        zip_path = d / "hubertfa_src.zip"
        download_file(self.src_url, zip_path, lambda f, m: ctx.report(0.02 + 0.05 * f, m), "HubertFA", min_bytes=1000)
        extract_zip(zip_path, src, strip_top_folder=True)
        zip_path.unlink(missing_ok=True)
        if not (src / "onnx_infer.py").exists():
            raise RuntimeError(tr("onnx_infer.py fehlt im HubertFA-Download.", "onnx_infer.py is missing in the HubertFA download."))

        ctx.report(0.08, tr("Installiere benötigte Python-Pakete ...", "Installing required Python packages ..."))
        req = src / "requirements_onnx.txt"
        wanted = pyreq.filter_requirements(req.read_text(encoding="utf-8", errors="ignore")) if req.exists() else []
        installed = pyreq.install_missing(ctx, wanted, span=(0.08, 0.2))
        ctx.log(f"packages installed: {installed or 'none needed'}")

        ctx.report(0.2, tr("Suche das HubertFA-Modell ...", "Looking for the HubertFA model ..."))
        self._fetch_model(ctx, self.finder(), model, 0.2, 0.8)
        onnx = find_onnx(model)
        if onnx is None:
            raise RuntimeError(tr("Im Modell-Download fehlt eine .onnx-Datei.", "The model download contains no .onnx file."))
        dictionary = find_dictionary(model, src)
        if dictionary is None:
            raise RuntimeError(tr("Kein englisches Wörterbuch (CMUdict) in HubertFA gefunden.",
                                  "No English (CMUdict) dictionary found in HubertFA."))
        ctx.log(f"model: {onnx.relative_to(d)}; dictionary: {dictionary.relative_to(d)} "
                f"({len(read_dictionary(dictionary))} words)")

        ctx.report(0.85, tr("Teste HubertFA ...", "Testing HubertFA ..."))
        working = self.self_test(ctx, src, [onnx.parent, onnx], dictionary)
        ctx.report(1.0, tr("Fertig", "Done"))
        return {"python": ctx.python, "src_path": str(src), "onnx_path": str(working["onnx_arg"]),
                "dictionary_path": str(dictionary), "use_dictionary": working["use_dictionary"],
                "language": LANGUAGE, "release": RELEASE_TAG}

    @staticmethod
    def _fetch_model(ctx: InstallContext, assets, model: Path, lo: float, hi: float) -> None:
        chosen = pick_model_assets(assets)
        if not chosen:
            raise RuntimeError(tr("Im GitHub-Release liegt keine Modelldatei.", "The GitHub release has no model file."))
        model.mkdir(parents=True, exist_ok=True)
        for k, (name, url, _size) in enumerate(chosen):
            a, b = lo + (hi - lo) * k / len(chosen), lo + (hi - lo) * (k + 1) / len(chosen)
            target = model / name
            download_file(url, target, lambda f, m, a=a, b=b: ctx.report(a + (b - a) * f, m), name, min_bytes=100)
            if name.lower().endswith(".zip"):
                extract_zip(target, model, strip_top_folder=False)
                target.unlink(missing_ok=True)

    @staticmethod
    def self_test(ctx: InstallContext, src: Path, onnx_args: List[Path], dictionary: Path) -> dict:
        """Align a 2 s test tone against 'hello world', trying the argument variants in order. Checks that the
        whole toolchain runs and writes a TextGrid with the 'words' tier the engine reads -- not that the
        result is meaningful. Returns {'onnx_arg': ..., 'use_dictionary': ...} of the first variant that works."""
        variants = [(p, use) for p in onnx_args for use in (True, False)]
        failures: List[str] = []
        for onnx_arg, use_dict in variants:
            def run_once(onnx_arg=onnx_arg, use_dict=use_dict) -> Tuple[bool, List[str]]:
                return HubertFAComponent._run_probe(ctx, src, onnx_arg, dictionary, use_dict)

            ok, lines = pyreq.run_with_repair(ctx, run_once)
            if ok:
                ctx.log(f"self-test ok with --onnx_path {onnx_arg.name} dictionary={use_dict}")
                return {"onnx_arg": onnx_arg, "use_dictionary": use_dict}
            failures.append(f"[{onnx_arg.name}, dictionary={use_dict}] " + " | ".join(lines[-3:]))
        raise RuntimeError(tr("HubertFA-Selbsttest fehlgeschlagen: ", "HubertFA self-test failed: ") + " || ".join(failures)[-900:])

    @staticmethod
    def _run_probe(ctx: InstallContext, src: Path, onnx_arg: Path, dictionary: Path, use_dict: bool) -> Tuple[bool, List[str]]:
        with tempfile.TemporaryDirectory(prefix="hubertfa_test_") as tmp:
            folder = Path(tmp)
            with wave.open(str(folder / "t.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 16000)))
                                       for i in range(16000 * 2)))
            words = read_dictionary(dictionary)
            lab = " ".join(words.get(w, w) for w in ("hello", "world"))
            (folder / "t.lab").write_text(lab, encoding="utf-8")
            lines: List[str] = []

            def keep(line: str) -> None:
                lines.append(line)
                ctx.log(line)

            code = run_logged(hubertfa_command(ctx.python, src, onnx_arg, dictionary, folder, LANGUAGE, use_dict),
                              keep, cwd=src, timeout=900)
            grids = list(folder.rglob("t.TextGrid"))
            if code != 0 or not grids:
                lines.append(f"exit {code}, TextGrid {'found' if grids else 'missing'}")
                return False, lines
            text = grids[0].read_text(encoding="utf-8", errors="ignore")
            if not re.search(r'name\s*=\s*"words"', text, re.I):
                tiers = re.findall(r'name\s*=\s*"(.*?)"', text)
                lines.append(f"TextGrid has no 'words' tier (found: {tiers})")
                return False, lines
            return True, lines
