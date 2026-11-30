"""Hybrid audio stem separation.

Two execution paths are exposed through one stable interface:

* ``local:primary`` (default): the model already shipped with the app. This
  path never downloads anything and keeps the existing custom MDX-Net runner.
* ``official:*``: selected models/presets from the official ``audio-separator``
  package. The package handles model downloads on first use and caches them in
  the project tree.

The hybrid facade keeps the rest of the pipeline independent from either
implementation and makes model choice an explicit per-request setting.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import shutil
import sys
import threading
import uuid
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any
from .resource_manager import LazyResource, gpu_gate, sweeper

import numpy as np
import psutil
import soundfile as sf
import torch

# Add PyTorch's bundled CUDA binaries to the Windows DLL search path.
# ONNX Runtime itself is imported lazily so the official-package-only path and
# lightweight tests do not require the local ONNX runtime at module import time.
if sys.platform == "win32":
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.exists(torch_lib):
        os.add_dll_directory(torch_lib)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "bin" / "models"
TOOLS_DIR = PROJECT_ROOT / "bin" / "tools"
OFFICIAL_MODEL_DIR = MODELS_DIR / "AudioSeparator"
OFFICIAL_OUTPUT_DIR = PROJECT_ROOT / "content" / "generated" / ".audio-separator-cache"


def _ensure_ffmpeg_runtime() -> Path | None:
    """Make the app-bundled FFmpeg discoverable to subprocess-based packages.

    audio-separator checks FFmpeg with ``subprocess(["ffmpeg", ...])`` rather
    than accepting our Python-level path, so adding the DLL directory alone is
    not enough on Windows. Put the bundled tools directory at the front of PATH
    for the current process and return the resolved executable when present.
    """
    ffmpeg = TOOLS_DIR / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not ffmpeg.exists():
        return None

    tools = str(TOOLS_DIR.resolve())
    path_parts = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    if tools not in path_parts:
        os.environ["PATH"] = tools + os.pathsep + os.environ.get("PATH", "")

    if os.name == "nt":
        try:
            os.add_dll_directory(tools)
        except (AttributeError, FileNotFoundError, OSError):
            pass

    return ffmpeg.resolve()

LOCAL_PRIMARY_SELECTION = "local:primary"
OFFICIAL_PRESET_PREFIX = "official:preset:"
OFFICIAL_MODEL_PREFIX = "official:model:"

# These direct model choices are documented by the official package and are
# deliberately limited to two-stem karaoke/instrumental use cases so every
# exposed choice remains compatible with this app's expected outputs.
OFFICIAL_DIRECT_MODELS = (
    {
        "id": f"{OFFICIAL_MODEL_PREFIX}model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "label": "BS-Roformer 12.9755",
        "description": "Official single model; strong general-purpose vocal/instrumental separation.",
        "filename": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    },
    {
        "id": f"{OFFICIAL_MODEL_PREFIX}UVR_MDXNET_KARA_2.onnx",
        "label": "UVR MDX Karaoke 2",
        "description": "Official single model aimed at karaoke / vocal removal.",
        "filename": "UVR_MDXNET_KARA_2.onnx",
    },
    {
        "id": f"{OFFICIAL_MODEL_PREFIX}UVR-MDX-NET-Inst_HQ_3.onnx",
        "label": "UVR MDX Instrumental HQ 3",
        "description": "Official MDX model aimed at high-quality instrumental extraction.",
        "filename": "UVR-MDX-NET-Inst_HQ_3.onnx",
    },
)

# Fallback metadata used when an older/newer installed package does not expose
# the preset helper expected by this adapter. These ids are the current
# official preset ids published by audio-separator.
OFFICIAL_PRESET_FALLBACKS = (
    ("instrumental_clean", "Instrumental Clean", "Cleanest instrumental with minimal vocal bleed."),
    ("instrumental_full", "Instrumental Full", "Maximum instrument preservation."),
    ("instrumental_balanced", "Instrumental Balanced", "Balanced noise/fullness tradeoff for instrumentals."),
    ("instrumental_low_resource", "Instrumental Low Resource", "Lower-resource ensemble for constrained hardware."),
    ("vocal_balanced", "Vocal Balanced", "Balanced vocal extraction for cleaner lyric alignment."),
    ("vocal_clean", "Vocal Clean", "Minimal instrumental bleed in the vocal stem."),
    ("vocal_full", "Vocal Full", "Maximum vocal capture, including harmonies."),
    ("vocal_rvc", "Vocal RVC", "Vocal-focused ensemble intended for training data."),
    ("karaoke", "Karaoke", "Lead-vocal removal using the official karaoke ensemble."),
)


@dataclass(frozen=True)
class SeparatorOption:
    id: str
    label: str
    description: str
    source: str
    kind: str
    available: bool = True
    downloads_on_first_use: bool = False
    package_version: str | None = None
    filename: str | None = None
    model_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _audio_separator_available() -> bool:
    return importlib.util.find_spec("audio_separator") is not None


def _audio_separator_version() -> str | None:
    try:
        return metadata.version("audio-separator")
    except metadata.PackageNotFoundError:
        return None


def _sanitize_output_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return cleaned.strip("._-") or "separator"


def normalize_selection(selection: str | None) -> str:
    """Normalize UI/API selection ids, including legacy tier aliases."""
    value = (selection or LOCAL_PRIMARY_SELECTION).strip()
    legacy = {
        "primary": LOCAL_PRIMARY_SELECTION,
        "local": LOCAL_PRIMARY_SELECTION,
        "fast": "local:fast",
        "quality": "local:quality",
    }
    return legacy.get(value, value)


def local_selection_to_tier(selection: str) -> str:
    normalized = normalize_selection(selection)
    if not normalized.startswith("local:"):
        raise ValueError(f"Not a local separator selection: {selection}")
    return normalized.split(":", 1)[1]


class StemSeparator:
    """Existing bundled local separator, kept offline and dependency-light."""

    TIERS = {
        "fast": MODELS_DIR / "Fast",
        "primary": MODELS_DIR / "Primary",
        "quality": MODELS_DIR / "Quality",
    }

    PREFERRED_FILENAMES = {
        "fast": "fast.onnx",
        "primary": "mdx_net.onnx",
    }

    def __init__(self, tier: str = "primary"):
        try:                                   # pip-installed CUDA libraries must be loadable before ORT opens a session
            from .setup import accel
            accel.preload_cuda_libs()
        except Exception:                      # noqa: BLE001
            pass
        import onnxruntime as ort

        tier_key = tier.lower()
        if tier_key not in self.TIERS:
            raise ValueError(f"Unknown local tier '{tier}'. Choose from: {list(self.TIERS.keys())}")

        tier_folder = self.TIERS[tier_key]
        tier_folder.mkdir(parents=True, exist_ok=True)

        preferred = tier_folder / self.PREFERRED_FILENAMES[tier_key] if tier_key in self.PREFERRED_FILENAMES else None
        if preferred and preferred.exists():
            model_file = preferred
        else:
            model_files = sorted(tier_folder.glob("*.onnx"))
            if not model_files:
                raise FileNotFoundError(f"No .onnx model found in tier directory: {tier_folder}")
            model_file = model_files[0]

        self.tier = tier_key
        self.model_path = str(model_file)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        vram_total = None
        if torch.cuda.is_available():
            try:
                vram_total = torch.cuda.mem_get_info()[1]
            except Exception:                  # noqa: BLE001
                pass
        self.providers = choose_ort_providers(ort.get_available_providers(), torch.cuda.is_available(), vram_total)
        self._cpu_fallback_used = False

        def _open(providers):
            opts = ort.SessionOptions()
            if any((p[0] if isinstance(p, tuple) else p) == "DmlExecutionProvider" for p in providers):
                opts.enable_mem_pattern = False                    # required by the DirectML provider
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            return ort.InferenceSession(self.model_path, sess_options=opts, providers=providers)

        self._open_session = _open
        try:
            self.session = _open(self.providers)
        except Exception as exc:
            logging.warning(
                "GPU provider initialization failed (%s). Falling back strictly to CPUExecutionProvider.",
                exc,
            )
            self.providers = ["CPUExecutionProvider"]
            self.session = _open(self.providers)

        active_provider = self.session.get_providers()[0]
        logging.info("Local stem separator '%s' loaded on provider: %s", self.tier, active_provider)

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

    def _get_optimal_batch_size(self) -> int:
        # gpu_gate deliberately admits more than one concurrent GPU-heavy job
        # when there's enough free VRAM for it (see resource_manager.py) --
        # e.g. separating song A while song B's forced-alignment is still
        # running. Each call used to size its batch off "all currently free
        # VRAM/RAM" as if it had the GPU to itself, checked at the moment it
        # started; two jobs starting around the same time could each see
        # (and then actually allocate) the same free headroom, over-
        # committing it together and risking an OOM neither one would have
        # caused alone. Dividing by how many gate slots are in use right now
        # (this call's own slot included) gives each concurrent job a
        # conservative share of the budget instead.
        concurrent_jobs = max(1, gpu_gate.in_use)
        active_provider = self.session.get_providers()[0]
        if active_provider == "CUDAExecutionProvider":
            free_vram_gb = torch.cuda.mem_get_info()[0] / (1024**3)
            batch_size = max(1, int(free_vram_gb // 1.2 // concurrent_jobs))
            logging.info(
                "Dynamic batching (GPU): %.1fGB VRAM free, %d concurrent job(s) -> batch size: %s",
                free_vram_gb,
                concurrent_jobs,
                batch_size,
            )
            return batch_size

        if active_provider == "DmlExecutionProvider":
            logging.info("Dynamic batching (DirectML): fixed small batch (VRAM cannot be probed) -> 2")
            return 2

        free_ram_gb = psutil.virtual_memory().available / (1024**3)
        batch_size = max(1, int(free_ram_gb // 2.0 // concurrent_jobs))
        logging.info(
            "Dynamic batching (CPU): %.1fGB RAM free, %d concurrent job(s) -> batch size: %s",
            free_ram_gb,
            concurrent_jobs,
            batch_size,
        )
        return batch_size

    def _run_batch(self, batch_data: np.ndarray) -> np.ndarray:
        try:
            return self.session.run(self.output_names, {self.input_name: batch_data})[0]
        except Exception as exc:
            if self.session.get_providers()[0] == "CPUExecutionProvider":
                raise
            logging.warning("GPU inference failed (%s); continuing on the CPU.", exc)
            self.providers = ["CPUExecutionProvider"]
            self.session = self._open_session(self.providers)
            return self.session.run(self.output_names, {self.input_name: batch_data})[0]

    def separate_vocals(self, audio_path: str, vocal_out: str, instrumental_out: str) -> None:
        logging.info("Running local MDX-Net separation on: %s", audio_path)

        # STFT / iSTFT / mixing run on the CPU on purpose: for a whole song they need several GB,
        # which overflowed small GPUs (4 GB cards: "CUDA out of memory"). Only the ONNX model --
        # processed in small batches -- uses the graphics card.
        math_device = torch.device("cpu")
        waveform, sr = _load_audio(audio_path, math_device)

        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 2:
            waveform = waveform[:2, :]

        if sr != 44100:
            waveform = _resample(waveform, sr, 44100)
            sr = 44100

        n_fft = 6144
        hop_length = 1024
        dim_f = 3072
        dim_t = 256

        window = torch.hann_window(n_fft, device=math_device)
        stft = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )

        total_frames = stft.shape[2]
        stft_truncated = stft[:, :dim_f, :]
        mix_spec = torch.stack(
            [
                stft_truncated[0].real,
                stft_truncated[0].imag,
                stft_truncated[1].real,
                stft_truncated[1].imag,
            ],
            dim=0,
        )

        del stft, stft_truncated
        pad_frames = (dim_t - (total_frames % dim_t)) % dim_t
        if pad_frames > 0:
            mix_spec = torch.nn.functional.pad(mix_spec, (0, pad_frames))

        padded_frames = mix_spec.shape[2]
        chunks = mix_spec.unfold(2, dim_t, dim_t).permute(2, 0, 1, 3)
        num_chunks = chunks.shape[0]

        batch_size = self._get_optimal_batch_size()
        inst_chunks_list: list[np.ndarray] = []

        for index in range(0, num_chunks, batch_size):
            batch_data = chunks[index : index + batch_size].contiguous().cpu().numpy().astype(np.float32)
            batch_output = self._run_batch(batch_data)
            inst_chunks_list.append(batch_output)

        inst_chunks = np.concatenate(inst_chunks_list, axis=0)
        inst_chunks_torch = torch.from_numpy(inst_chunks)
        inst_spec = inst_chunks_torch.permute(1, 2, 0, 3).reshape(4, 3072, padded_frames)
        inst_spec = inst_spec[:, :, :total_frames]

        inst_real = torch.stack([inst_spec[0], inst_spec[2]], dim=0)
        inst_imag = torch.stack([inst_spec[1], inst_spec[3]], dim=0)
        inst_stft_truncated = torch.complex(inst_real, inst_imag)
        inst_stft = torch.nn.functional.pad(inst_stft_truncated, (0, 0, 0, 1))

        inst_waveform = torch.istft(
            inst_stft,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
        )

        min_len = min(waveform.shape[1], inst_waveform.shape[1])
        orig_trimmed = waveform[:, :min_len]
        inst_trimmed = inst_waveform[:, :min_len]
        vocal_trimmed = orig_trimmed - inst_trimmed

        Path(vocal_out).parent.mkdir(parents=True, exist_ok=True)
        sf.write(vocal_out, vocal_trimmed.cpu().numpy().T, sr)
        sf.write(instrumental_out, inst_trimmed.cpu().numpy().T, sr)

        logging.info(
            "Local separation complete:\n - %s\n - %s",
            vocal_out,
            instrumental_out,
        )


def _load_audio(path: str, device) -> tuple:
    """Read an audio file as a (channels, samples) float32 tensor plus its sample rate.

    Uses soundfile (always installed) instead of torchaudio.load: torchaudio >= 2.9 decodes
    through torchcodec, which is not installed by default and needs matching FFmpeg libraries.
    """
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(data.T)).to(device), int(sr)


def _resample(waveform: "torch.Tensor", sr: int, target_sr: int) -> "torch.Tensor":
    """Polyphase resampling without torchaudio."""
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(int(sr), int(target_sr))
    out = resample_poly(waveform.cpu().numpy(), target_sr // g, sr // g, axis=1)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).to(waveform.device)


def choose_ort_providers(available, torch_cuda: bool, vram_total_bytes=None) -> list:
    """Best ONNX Runtime providers for this machine, always ending with the CPU as safety net:
    CUDA (NVIDIA) > DirectML (AMD / Intel / any DirectX 12 GPU on Windows) > CPU."""
    if "CUDAExecutionProvider" in available and torch_cuda:
        return [("CUDAExecutionProvider", {
            "device_id": 0,
            "arena_extend_strategy": "kNextPowerOfTwo",
            "gpu_mem_limit": min(6 * 1024 * 1024 * 1024, int(vram_total_bytes * 0.7)) if vram_total_bytes else 6 * 1024 * 1024 * 1024,
            "cudnn_conv_algo_search": "HEURISTIC",
        }), "CPUExecutionProvider"]
    if "DmlExecutionProvider" in available:
        return [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class _OfficialSeparatorBackend:
    """One cached audio-separator instance for one official selection."""

    def __init__(self, selection: str):
        try:                                   # audio-separator's torch code may call torchaudio.load (needs torchcodec)
            from .setup.audio_compat import install_torchaudio_fallback
            install_torchaudio_fallback()
        except Exception:                      # noqa: BLE001
            pass
        try:
            from audio_separator.separator import Separator
        except ImportError as exc:
            raise RuntimeError(
                "Extra separation models are not installed. "
                "Install \"More vocal-separation models\" under Settings -> Add-ons."
            ) from exc

        OFFICIAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        OFFICIAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        ffmpeg = _ensure_ffmpeg_runtime()
        if ffmpeg is None:
            logging.warning(
                "Bundled FFmpeg was not found at %s. Official audio-separator "
                "requires an executable named ffmpeg on PATH.",
                TOOLS_DIR,
            )
        else:
            logging.info("Using bundled FFmpeg for official audio-separator: %s", ffmpeg)

        self.selection = selection
        self.lock = threading.Lock()
        package_version = _audio_separator_version()

        preset = selection.removeprefix(OFFICIAL_PRESET_PREFIX) if selection.startswith(OFFICIAL_PRESET_PREFIX) else None
        model_filename = selection.removeprefix(OFFICIAL_MODEL_PREFIX) if selection.startswith(OFFICIAL_MODEL_PREFIX) else None

        kwargs: dict[str, Any] = {
            "output_dir": str(OFFICIAL_OUTPUT_DIR),
            "model_file_dir": str(OFFICIAL_MODEL_DIR),
            "output_format": "WAV",
        }
        if preset:
            kwargs["ensemble_preset"] = preset

        logging.info(
            "Initializing official audio-separator %s for selection %s%s",
            package_version or "(unknown version)",
            selection,
            f" (preset={preset})" if preset else f" (model={model_filename})",
        )
        self.separator = Separator(**kwargs)
        if model_filename:
            self.separator.load_model(model_filename=model_filename)
        else:
            self.separator.load_model()

    def separate(self, audio_path: str, vocal_out: str, instrumental_out: str) -> None:
        request_id = _sanitize_output_stem(uuid.uuid4().hex)
        output_names = {
            "Vocals": f"{request_id}_vocals",
            "Instrumental": f"{request_id}_instrumental",
        }

        with self.lock:
            output_files = self.separator.separate(audio_path, custom_output_names=output_names)

        normalized_outputs = [Path(path) for path in (output_files if isinstance(output_files, list) else [output_files])]
        vocals = next((path for path in normalized_outputs if path.stem.lower() == f"{request_id}_vocals".lower()), None)
        instrumental = next(
            (path for path in normalized_outputs if path.stem.lower() == f"{request_id}_instrumental".lower()),
            None,
        )

        if vocals is None or instrumental is None:
            # Be defensive in case a compatible package revision decorates
            # custom output names differently.
            for path in normalized_outputs:
                name = path.stem.lower()
                if vocals is None and "vocal" in name:
                    vocals = path
                if instrumental is None and "instrumental" in name:
                    instrumental = path

        if vocals is None or instrumental is None:
            raise RuntimeError(
                f"Official audio-separator selection '{self.selection}' did not produce both Vocals and Instrumental stems. "
                f"Outputs: {[str(path) for path in normalized_outputs]}"
            )

        Path(vocal_out).parent.mkdir(parents=True, exist_ok=True)
        Path(instrumental_out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(vocals, vocal_out)
        shutil.copyfile(instrumental, instrumental_out)

        # Clean up only our two temporary files. The model cache and other
        # generated artifacts remain intact.
        for source in (vocals, instrumental):
            try:
                source.unlink(missing_ok=True)
            except OSError:
                logging.debug("Could not remove temporary separator output: %s", source)

        logging.info(
            "Official audio-separator %s produced:\n - %s\n - %s",
            self.selection,
            vocal_out,
            instrumental_out,
        )


class HybridStemSeparator:
    """Routes separation requests to the local model or official package."""

    def __init__(self):
        self._local: dict[str, LazyResource[StemSeparator]] = {}
        self._official: dict[str, _OfficialSeparatorBackend] = {}
        self._backend_lock = threading.Lock()

    @staticmethod
    def normalize_selection(selection: str | None) -> str:
        return normalize_selection(selection)

    @staticmethod
    def _preset_options() -> list[SeparatorOption]:
        if not _audio_separator_available():
            return []

        package_version = _audio_separator_version()
        options: list[SeparatorOption] = []

        try:
            from audio_separator.separator import Separator

            inspector = Separator(info_only=True)
            presets = inspector.list_ensemble_presets() or {}
            for preset_id, preset in presets.items():
                options.append(
                    SeparatorOption(
                        id=f"{OFFICIAL_PRESET_PREFIX}{preset_id}",
                        label=preset.get("name", preset_id),
                        description=preset.get("description", "Official audio-separator ensemble preset."),
                        source="official",
                        kind="preset",
                        available=True,
                        downloads_on_first_use=True,
                        package_version=package_version,
                        model_count=len(preset.get("models", []) or []),
                    )
                )
        except Exception as exc:
            logging.warning("Could not introspect official audio-separator presets: %s", exc)
            for preset_id, label, description in OFFICIAL_PRESET_FALLBACKS:
                options.append(
                    SeparatorOption(
                        id=f"{OFFICIAL_PRESET_PREFIX}{preset_id}",
                        label=label,
                        description=description,
                        source="official",
                        kind="preset",
                        available=True,
                        downloads_on_first_use=True,
                        package_version=package_version,
                    )
                )
        return options

    def options(self) -> dict[str, Any]:
        package_available = _audio_separator_available()
        package_version = _audio_separator_version()

        local = SeparatorOption(
            id=LOCAL_PRIMARY_SELECTION,
            label="Primary (Offline)",
            description="Use the bundled Primary/mdx_net.onnx model. No model download required.",
            source="local",
            kind="local",
            available=True,
            downloads_on_first_use=False,
        )

        official: list[SeparatorOption] = self._preset_options()
        official.extend(
            SeparatorOption(
                id=item["id"],
                label=item["label"],
                description=item["description"],
                source="official",
                kind="model",
                available=package_available,
                downloads_on_first_use=True,
                package_version=package_version,
                filename=item["filename"],
                model_count=1,
            )
            for item in OFFICIAL_DIRECT_MODELS
        )

        if not package_available:
            official = [
                SeparatorOption(
                    **{**asdict(option), "available": False}
                )
                for option in official
            ]

        return {
            "default": LOCAL_PRIMARY_SELECTION,
            "official_available": package_available,
            "official_package_version": package_version,
            "options": [local.to_dict()] + [item.to_dict() for item in official],
        }

    def _official_backend(self, selection: str) -> _OfficialSeparatorBackend:
        with self._backend_lock:
            backend = self._official.get(selection)
            if backend is None:
                backend = _OfficialSeparatorBackend(selection)
                self._official[selection] = backend
            return backend

    def _local_backend(self, tier: str) -> StemSeparator:
        with self._backend_lock:
            lazy = self._local.get(tier)
            if lazy is None:
                lazy = LazyResource(f"local-separator-{tier}", lambda t=tier: StemSeparator(tier=t))
                sweeper.register(lazy, idle_timeout=900)  # 15 min idle -> free VRAM
                self._local[tier] = lazy
            return lazy.get()

    def _validate_official_selection(self, selection: str) -> None:
        if not _audio_separator_available():
            raise RuntimeError(
                "Official audio-separator support is not installed. "
                "Install the project's requirements to enable downloadable model choices."
            )

        if selection.startswith(OFFICIAL_PRESET_PREFIX):
            preset_id = selection.removeprefix(OFFICIAL_PRESET_PREFIX)
            allowed = {option.id.removeprefix(OFFICIAL_PRESET_PREFIX) for option in self._preset_options()}
            if preset_id not in allowed:
                raise ValueError(f"Unsupported official preset '{preset_id}'.")
            return

        if selection.startswith(OFFICIAL_MODEL_PREFIX):
            filename = selection.removeprefix(OFFICIAL_MODEL_PREFIX)
            allowed = {item["filename"] for item in OFFICIAL_DIRECT_MODELS}
            if filename not in allowed:
                raise ValueError(f"Unsupported official model '{filename}'.")
            return

        raise ValueError(f"Unknown separator selection '{selection}'.")

    def separate_vocals(
        self,
        audio_path: str,
        vocal_out: str,
        instrumental_out: str,
        selection: str | None = None,
    ) -> dict[str, str]:
        selection_key = normalize_selection(selection)

        if selection_key.startswith("local:"):
            tier = local_selection_to_tier(selection_key)
            backend = self._local_backend(tier)
            backend.separate_vocals(audio_path, vocal_out, instrumental_out)
            return {
                "selection": selection_key,
                "source": "local",
                "label": "Primary (Offline)" if tier == "primary" else f"Local {tier.title()}",
            }

        self._validate_official_selection(selection_key)
        backend = self._official_backend(selection_key)
        backend.separate(audio_path, vocal_out, instrumental_out)

        description = selection_key
        for option in self.options()["options"]:
            if option["id"] == selection_key:
                description = option["label"]
                break
        return {
            "selection": selection_key,
            "source": "official",
            "label": description,
        }


# Backwards-compatible alias for code that imported StemSeparator as the app's
# generic separator. New application code should use HybridStemSeparator.
HybridSeparator = HybridStemSeparator