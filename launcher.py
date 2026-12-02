#!/usr/bin/env python3
"""Start the app. Double-click run.bat (Windows) or run `bash run.sh` (Linux/macOS).

run.bat / run.sh first make sure a private Python exists (downloaded automatically, nothing
has to be installed by hand). This launcher then

  * checks disk space and the internet connection,
  * installs every missing package, ffmpeg and the default separation model
    (progress window, "Retry" button on failure),
  * starts the app and tells you what went wrong if it crashes right away.

Later starts skip all of that and open the app in about a second. Optional extras
(more Whisper models, SOFA, extra separators, ...) are installed from inside the app:
Settings -> Add-ons.
"""
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_FILE = ROOT / "logs" / "setup.log"
APP_STDERR = ROOT / "logs" / "app-stderr.log"
APP_LOG = ROOT / "logs" / "app.log"
MIN_PYTHON = (3, 10)
MIN_FREE_GB = 8.0                  # PyTorch (CUDA) + models + working space
LOCK_PORT = 47831                  # held while setup runs: a second double-click must not run it twice
CRASH_WINDOW_S = 20                # an app that dies within this time counts as "failed to start"


def _load_setup():
    """Import backend.setup without touching backend/__init__ side effects or third-party packages."""
    sys.path.insert(0, str(ROOT / "src"))
    from backend.setup import core, paths          # stdlib-only modules
    from backend.setup.i18n import tr
    return core, paths, tr


core, _paths, tr = _load_setup()


# ------------------------------------------------------------------------- helpers
def log(message: str) -> None:
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} {message}\n")
    except OSError:
        pass
    try:
        print(message, flush=True)
    except Exception:                                  # pythonw has no console
        pass


def venv_python(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def python_works(python: Path) -> bool:
    try:
        return python.exists() and subprocess.run([str(python), "-c", "import sys"], capture_output=True,
                                                  timeout=30, creationflags=core.NO_WINDOW).returncode == 0
    except Exception:
        return False


def find_or_create_env() -> Path:
    """An existing venv/ or .venv/ is reused. Without one (e.g. `python launcher.py` run by hand)
    a fresh .venv is created with the Python that runs this file."""
    for name in ("venv", ".venv"):
        candidate = venv_python(ROOT / name)
        if python_works(candidate):
            return candidate
    import venv
    log(tr("Erstelle private Python-Umgebung (.venv) ...", "Creating private Python environment (.venv) ..."))
    venv.EnvBuilder(with_pip=True, clear=(ROOT / ".venv").exists()).create(ROOT / ".venv")
    return venv_python(ROOT / ".venv")


def internet_ok() -> bool:
    for url in ("https://pypi.org/simple/pip/", "https://huggingface.co/"):
        try:
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ytk-setup"}),
                                   timeout=10).close()
            return True
        except Exception:
            continue
    return False


class SetupLock:
    """Bind a local port for as long as setup runs. A second launcher finds it taken and exits."""

    def __init__(self):
        self.sock = None

    def acquire(self) -> bool:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", LOCK_PORT))
        except OSError:
            s.close()
            return False
        self.sock = s
        return True

    def release(self) -> None:
        if self.sock:
            self.sock.close()
            self.sock = None


# Known crash causes -> what to do about them. Matched against the end of the log files.
HINTS = (
    (("DLL load failed", "WinError 126", "vcruntime140", "msvcp140"),
     ("Windows fehlt eine Systemkomponente (Microsoft Visual C++ Runtime). Bitte einmalig installieren: "
      "https://aka.ms/vs/17/release/vc_redist.x64.exe  – danach das Programm erneut starten.",
      "Windows is missing a system component (Microsoft Visual C++ Runtime). Please install it once: "
      "https://aka.ms/vs/17/release/vc_redist.x64.exe  – then start the program again.")),
    (("WebView2", "Edge WebView", "EdgeChromium"),
     ("Das Fenster-Modul von Windows (Microsoft Edge WebView2) fehlt. Installation: "
      "https://go.microsoft.com/fwlink/p/?LinkId=2124703",
      "The Windows window component (Microsoft Edge WebView2) is missing. Install it from: "
      "https://go.microsoft.com/fwlink/p/?LinkId=2124703")),
    (("ModuleNotFoundError", "ImportError: No module named"),
     ("Ein Python-Paket fehlt. Starte das Programm erneut; die Einrichtung holt es nach. "
      "Hilft das nicht: Ordner „.venv“ löschen und neu starten.",
      "A Python package is missing. Start the program again and setup will fetch it. "
      "If that does not help, delete the “.venv” folder and start again.")),
    (("No space left", "Errno 28"),
     ("Der Speicherplatz ist voll. Bitte Platz schaffen und erneut starten.",
      "The disk is full. Please free some space and start again.")),
    (("CERTIFICATE_VERIFY_FAILED", "SSLError", "ProxyError", "Max retries exceeded"),
     ("Die Verbindung zum Download-Server schlug fehl (Internet, Firewall, VPN oder Proxy prüfen).",
      "The connection to the download server failed (check internet, firewall, VPN or proxy).")),
)


def diagnose(text: str) -> str:
    for needles, (de, en) in HINTS:
        if any(n.lower() in text.lower() for n in needles):
            return tr(de, en)
    return ""


def tail(path: Path, lines: int = 14) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def show_message(title: str, message: str, retry: bool = False) -> bool:
    """Native message box; returns True when the user pressed Retry. Falls back to stderr."""
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        answer = messagebox.askretrycancel(title, message) if retry else messagebox.showerror(title, message)
        root.destroy()
        return bool(answer) if retry else False
    except Exception:
        print(f"{title}\n{message}", file=sys.stderr)
        return False


# --------------------------------------------------------------------------- UI
class Progress:
    """Tk window when available, plain console otherwise. Worker thread + polling, so it never freezes."""

    def __init__(self):
        self.fraction, self.message, self.lines, self.error, self.done = 0.0, tr("Starte ...", "Starting ..."), [], "", False
        self._tk = None
        try:
            import tkinter as tk
            from tkinter import ttk
            self._tk = tk
            self.root = tk.Tk()
            self.root.title("YTKaraoke Unlimited")
            self.root.resizable(False, False)
            self.root.attributes("-topmost", True)
            self.root.after(1500, lambda: self.root.attributes("-topmost", False))
            tk.Label(self.root, text=tr("Einrichtung – nur beim ersten Start", "Setup – first start only"),
                     font=("Segoe UI", 13, "bold")).pack(padx=18, pady=(16, 2), anchor="w")
            tk.Label(self.root, justify="left", wraplength=470, text=tr(
                "Alles Nötige wird automatisch heruntergeladen und eingerichtet. Das dauert je nach Internet "
                "etwa 5–20 Minuten. Du musst nichts tun und kannst das Fenster offen lassen.",
                "Everything needed is downloaded and set up automatically. Depending on your connection this "
                "takes about 5–20 minutes. You do not need to do anything; just leave this window open."),
            ).pack(padx=18, anchor="w")
            self.label = tk.Label(self.root, text=self.message, anchor="w", wraplength=470, justify="left")
            self.label.pack(padx=18, pady=(12, 0), fill="x")
            self.bar = ttk.Progressbar(self.root, length=470, maximum=100)
            self.bar.pack(padx=18, pady=8)
            self.details_open = False
            self.btn = tk.Button(self.root, text=tr("Details anzeigen", "Show details"), relief="flat",
                                 command=self._toggle_details)
            self.btn.pack(padx=14, anchor="w")
            self.text = tk.Text(self.root, height=9, width=66, state="disabled", font=("Consolas", 8))
            self.root.protocol("WM_DELETE_WINDOW", self._close)
            self.root.update_idletasks()
            w, h = 510, self.root.winfo_reqheight() + 8
            x, y = (self.root.winfo_screenwidth() - w) // 2, (self.root.winfo_screenheight() - h) // 3
            self.root.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            self._tk = None

    def _toggle_details(self):
        self.details_open = not self.details_open
        if self.details_open:
            self.text.pack(padx=18, pady=(2, 14))
            self.btn.config(text=tr("Details verbergen", "Hide details"))
        else:
            self.text.pack_forget()
            self.btn.config(text=tr("Details anzeigen", "Show details"))
        self.root.update_idletasks()
        self.root.geometry(f"510x{self.root.winfo_reqheight() + 8}")

    def _close(self):
        from tkinter import messagebox
        if messagebox.askyesno(tr("Einrichtung abbrechen?", "Cancel setup?"),
                               tr("Die Einrichtung ist noch nicht fertig. Wirklich abbrechen? "
                                  "Beim nächsten Start geht es dort weiter, wo es aufgehört hat.",
                                  "Setup is not finished. Really cancel? "
                                  "The next start continues where it stopped.")):
            os._exit(0)

    def report(self, fraction: float, message: str) -> None:
        self.fraction, self.message = fraction, message
        if self._tk is None:
            print(f"[{int(fraction * 100):3d}%] {message}", flush=True)

    def line(self, text: str) -> None:
        self.lines.append(text)
        log(text)

    def run(self, work) -> bool:
        """Run `work()` in a thread while showing progress; returns success."""
        result = {"ok": False}
        self.done = False

        def target():
            try:
                work()
                result["ok"] = True
            except Exception as exc:                         # noqa: BLE001
                self.error = str(exc)
                log(traceback.format_exc())
            self.done = True

        threading.Thread(target=target, daemon=True).start()
        if self._tk is None:
            while not self.done:
                time.sleep(0.2)
            return result["ok"]

        def tick():
            self.label.config(text=self.message)
            self.bar["value"] = self.fraction * 100
            if self.lines and self.details_open:
                self.text.config(state="normal")
                self.text.delete("1.0", "end")
                self.text.insert("end", "\n".join(self.lines[-30:]))
                self.text.see("end")
                self.text.config(state="disabled")
            if self.done:
                self.root.destroy()
            else:
                self.root.after(150, tick)

        tick()
        self.root.mainloop()
        return result["ok"]


# ------------------------------------------------------------------------- start
def start_app(python: Path) -> int:
    """Launch src/main.py detached and watch it for a few seconds; report an early crash."""
    app = ROOT / "src" / "main.py"
    exe = str(python)
    APP_STDERR.parent.mkdir(parents=True, exist_ok=True)
    err = open(APP_STDERR, "wb")
    kwargs = {"cwd": str(ROOT), "stdin": subprocess.DEVNULL, "stdout": err, "stderr": err}
    if os.name == "nt":
        w = python.with_name("pythonw.exe")
        if w.exists():
            exe = str(w)                                     # no console window
        kwargs["creationflags"] = 0x00000008 | 0x00000200    # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen([exe, str(app)], **kwargs)
    finally:
        err.close()                                          # the child keeps its own handle
    deadline = time.time() + CRASH_WINDOW_S
    while time.time() < deadline:
        code = proc.poll()
        if code is not None:
            if code == 0:
                return 0                                     # user closed the window quickly: fine
            text = tail(APP_STDERR) + "\n" + tail(APP_LOG)
            hint = diagnose(text)
            log(f"app exited with code {code}\n{text}")
            show_message(
                tr("YTKaraoke konnte nicht starten", "YTKaraoke could not start"),
                (hint + "\n\n" if hint else "") +
                tr(f"Technische Details:\n{tail(APP_STDERR, 6)}\n\nLogdateien: {ROOT / 'logs'}",
                   f"Technical details:\n{tail(APP_STDERR, 6)}\n\nLog files: {ROOT / 'logs'}"))
            return 1
        time.sleep(0.5)
    return 0


def run_setup(python: Path) -> bool:
    """Everything that must exist before the app can open. True when ready."""
    setup = core.CoreSetup(python=str(python), log=log)
    if not setup.needs_work():
        return True

    free = core.free_disk_gb(ROOT)
    if 0 <= free < MIN_FREE_GB:                              # -1 = unknown: do not block
        show_message(tr("Zu wenig Speicherplatz", "Not enough disk space"), tr(
            f"Für die Einrichtung werden etwa {MIN_FREE_GB:.0f} GB freier Speicher benötigt, "
            f"verfügbar sind {free:.1f} GB. Bitte Platz schaffen oder den Ordner "
            "auf ein anderes Laufwerk verschieben und erneut starten.",
            f"Setup needs about {MIN_FREE_GB:.0f} GB of free space, but only "
            f"{free:.1f} GB are available. Please free some space or move this "
            "folder to another drive and start again."))
        return False

    while True:
        if not internet_ok():
            if show_message(tr("Keine Internetverbindung", "No internet connection"), tr(
                    "Für die erste Einrichtung wird Internet benötigt (pypi.org / huggingface.co sind nicht "
                    "erreichbar). Verbindung, Firewall oder VPN prüfen.",
                    "The first setup needs internet (pypi.org / huggingface.co are not reachable). "
                    "Check your connection, firewall or VPN."), retry=True):
                continue
            return False
        ui = Progress()
        setup.report, setup.log = ui.report, ui.line
        if ui.run(setup.ensure_all):
            return True
        details = ui.error or tr("Unbekannter Fehler", "Unknown error")
        hint = diagnose(details + "\n" + tail(LOG_FILE, 30))
        if not show_message(tr("Einrichtung fehlgeschlagen", "Setup failed"), (hint + "\n\n" if hint else "") + tr(
                f"{details}\n\nLog: {LOG_FILE}\n\nErneut versuchen?",
                f"{details}\n\nLog: {LOG_FILE}\n\nTry again?"), retry=True):
            return False


def main() -> int:
    if sys.version_info < MIN_PYTHON:
        show_message("YTKaraoke", f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ required (found {sys.version.split()[0]}). "
                                  "Start with run.bat / run.sh, which fetch the right Python automatically.")
        return 1
    lock = SetupLock()
    if not lock.acquire():
        show_message("YTKaraoke", tr("Die Einrichtung läuft bereits in einem anderen Fenster.",
                                     "Setup is already running in another window."))
        return 1
    try:
        python = find_or_create_env()
        if not run_setup(python):
            return 1
    except Exception as exc:                                  # noqa: BLE001
        log(traceback.format_exc())
        show_message(tr("Einrichtung fehlgeschlagen", "Setup failed"), f"{exc}\n\nLog: {LOG_FILE}")
        return 1
    finally:
        lock.release()
    return start_app(python)


if __name__ == "__main__":
    sys.exit(main())
