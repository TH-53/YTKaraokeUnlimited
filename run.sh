#!/bin/sh
# Starts YTKaraoke Unlimited (Linux / macOS).  Use:  bash run.sh
# First start downloads everything needed -- including Python -- into this folder.
cd "$(dirname "$0")" || exit 1
ROOT=$(pwd)
PYVER=3.11

say() { case "${LC_ALL:-${LANG:-}}" in de*) printf '%s\n' "$1";; *) printf '%s\n' "$2";; esac; }

find_python() {
  for d in venv .venv; do
    if [ -x "$ROOT/$d/bin/python" ] && "$ROOT/$d/bin/python" -c "import sys" >/dev/null 2>&1; then
      PYEXE="$ROOT/$d/bin/python"
      return 0
    fi
  done
  return 1
}

fetch() {  # fetch URL OUTFILE
  if command -v curl >/dev/null 2>&1; then curl -fL --retry 3 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then wget -q -O "$2" "$1"
  else
    say "Es wird curl oder wget benoetigt." "curl or wget is required."
    return 1
  fi
}

bootstrap() {
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64|Linux-amd64)   target=x86_64-unknown-linux-musl ;;
    Linux-aarch64|Linux-arm64)  target=aarch64-unknown-linux-musl ;;
    Darwin-arm64)               target=aarch64-apple-darwin ;;
    Darwin-x86_64)              target=x86_64-apple-darwin ;;
    *) say "Dieses System wird nicht unterstuetzt." "This system is not supported."; return 1 ;;
  esac
  UV="$ROOT/runtime/uv/uv"
  if [ ! -x "$UV" ]; then
    say "[1/3] Lade den Python-Verwalter herunter (uv) ..." "[1/3] Downloading the Python manager (uv) ..."
    mkdir -p "$ROOT/runtime/uv" || return 1
    fetch "https://github.com/astral-sh/uv/releases/latest/download/uv-$target.tar.gz" "$ROOT/runtime/uv/uv.tar.gz" || return 1
    tar -xzf "$ROOT/runtime/uv/uv.tar.gz" -C "$ROOT/runtime/uv" --strip-components=1 || return 1
    rm -f "$ROOT/runtime/uv/uv.tar.gz"
    chmod +x "$UV"
  fi
  export UV_PYTHON_INSTALL_DIR="$ROOT/runtime/python"
  export UV_CACHE_DIR="$ROOT/runtime/uv-cache"
  export UV_PYTHON_PREFERENCE=only-managed
  export UV_PYTHON_DOWNLOADS=automatic
  say "[2/3] Lade Python $PYVER herunter ..." "[2/3] Downloading Python $PYVER ..."
  "$UV" python install "$PYVER" || return 1
  say "[3/3] Erstelle die private Umgebung (.venv) ..." "[3/3] Creating the private environment (.venv) ..."
  rm -rf "$ROOT/.venv"
  "$UV" venv "$ROOT/.venv" --python "$PYVER" --seed || return 1
}

if [ ! -f "$ROOT/src/main.py" ]; then
  say "Dieser Ordner ist unvollstaendig. Bitte die ZIP-Datei komplett entpacken." "This folder is incomplete. Please extract the whole zip file."
  exit 1
fi

if ! find_python; then
  say "Erster Start: Python wird automatisch vorbereitet (keine Installation, kein sudo)." \
      "First start: preparing Python automatically (no installation, no sudo)."
  if ! bootstrap || ! find_python; then
    say "Einrichtung nicht abgeschlossen. Internetverbindung pruefen und erneut starten." \
        "Setup could not finish. Check your internet connection and run this again."
    exit 1
  fi
fi

exec "$PYEXE" launcher.py
