# src/backend/setup/download.py
"""Download / unzip helpers with progress callbacks (stdlib only)."""
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

Progress = Callable[[float, str], None]       # fraction 0..1, message
UA = "Mozilla/5.0 (YTKaraokeUnlimited setup)"


def download_file(url: str, dest: Path, progress: Optional[Progress] = None, label: str = "",
                  min_bytes: int = 1, retries: int = 3, timeout: int = 30) -> Path:
    """Download to `dest` via a .part file. After a network error the next attempt resumes from the bytes
    already on disk (HTTP Range; a server that ignores Range simply restarts the file). Raises RuntimeError
    after `retries` attempts and leaves no .part file behind then."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    part.unlink(missing_ok=True)                                  # never trust a leftover of an earlier run
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resume = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": UA}
            if resume:
                headers["Range"] = f"bytes={resume}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resume and getattr(resp, "status", 200) == 206:
                    mode = "ab"
                else:
                    mode, resume = "wb", 0
                total = int(resp.headers.get("Content-Length") or 0) + resume
                done, t0 = resume, time.time()
                with open(part, mode) as out:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if progress:
                            mb = done / 1e6
                            speed = (done - resume) / 1e6 / max(time.time() - t0, 1e-3)
                            txt = f"{label or dest.name}: {mb:.0f}" + (f" / {total / 1e6:.0f} MB" if total else " MB")
                            progress(done / total if total else 0.0, f"{txt} ({speed:.1f} MB/s)")
            if total and part.stat().st_size < total:
                raise OSError(f"connection closed early ({part.stat().st_size} of {total} bytes)")
            size = part.stat().st_size
            if size < min_bytes:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"download too small ({size} bytes)")
            os.replace(part, dest)
            return dest
        except urllib.error.HTTPError as exc:
            last_error = exc
            part.unlink(missing_ok=True)                          # 416 / 404 / ...: start clean next time
        except (urllib.error.URLError, OSError, RuntimeError, TimeoutError) as exc:
            last_error = exc                                      # keep the .part: the next attempt resumes
        if attempt < retries:
            time.sleep(2 * attempt)
    part.unlink(missing_ok=True)
    raise RuntimeError(f"Download failed: {url} ({last_error})")


def extract_zip(zip_path: Path, dest_dir: Path, strip_top_folder: bool = False,
                only_suffixes: Optional[tuple] = None) -> list:
    """Unzip; optionally drop the single top-level folder GitHub archives have."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        prefix = ""
        if strip_top_folder and names:
            first = names[0].split("/")[0] + "/"
            if all(n.startswith(first) for n in names):
                prefix = first
        for name in names:
            rel = name[len(prefix):]
            if only_suffixes and not rel.lower().endswith(only_suffixes):
                continue
            target = (dest_dir / rel).resolve()
            if dest_dir.resolve() not in target.parents:          # zip-slip guard
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            written.append(target)
    return written
