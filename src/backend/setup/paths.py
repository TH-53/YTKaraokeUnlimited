# src/backend/setup/paths.py
"""Single source of truth for where things live on disk."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # project root (contains run.bat, src/, bin/)
BIN_DIR = ROOT / "bin"
TOOLS_DIR = BIN_DIR / "tools"                       # ffmpeg / ffprobe
MODELS_DIR = BIN_DIR / "models"
SEPARATOR_MODEL = MODELS_DIR / "Primary" / "mdx_net.onnx"
COMPONENTS_DIR = ROOT / "components"                # optional add-ons (SOFA, ...)
CONFIG_DIR = ROOT / "config"
LOG_DIR = ROOT / "logs"
REQUIREMENTS = ROOT / "requirements.txt"
SETTINGS_FILE = CONFIG_DIR / "settings.json"
COMPONENTS_FILE = CONFIG_DIR / "components.json"
