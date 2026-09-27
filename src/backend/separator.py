import os
import sys
import logging
from pathlib import Path
import numpy as np
import psutil
import soundfile as sf
import torch
import torchaudio

# Add PyTorch's bundled CUDA binaries to Windows DLL search path before importing ONNX Runtime
if sys.platform == "win32":
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.exists(torch_lib):
        os.add_dll_directory(torch_lib)

import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "bin" / "models"


class StemSeparator:
    TIERS = {
        "fast": MODELS_DIR / "Fast",
        "primary": MODELS_DIR / "Primary",
        "quality": MODELS_DIR / "Quality",
    }

    def __init__(self, tier: str = "primary"):
        tier_key = tier.lower()
        if tier_key not in self.TIERS:
            raise ValueError(f"Unknown tier '{tier}'. Choose from: {list(self.TIERS.keys())}")

        tier_folder = self.TIERS[tier_key]
        tier_folder.mkdir(parents=True, exist_ok=True)

        model_files = list(tier_folder.glob("*.onnx"))
        if not model_files:
            raise FileNotFoundError(f"No .onnx model found in tier directory: {tier_folder}")

        self.model_path = str(model_files[0])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Configure ONNX Runtime Providers
        available_providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in available_providers and torch.cuda.is_available():
            self.providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "gpu_mem_limit": 6 * 1024 * 1024 * 1024,
                        "cudnn_conv_algo_search": "EXHAUSTIVE",
                    },
                ),
                "CPUExecutionProvider",
            ]
        else:
            self.providers = ["CPUExecutionProvider"]

        # Attempt ONNX Session load with fallback protection
        try:
            self.session = ort.InferenceSession(self.model_path, providers=self.providers)
        except Exception as e:
            logging.warning(f"CUDA provider initialization failed ({e}). Falling back strictly to CPUExecutionProvider.")
            self.providers = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(self.model_path, providers=self.providers)

        active_provider = self.session.get_providers()[0]
        logging.info(f"Stem Separator loaded on provider: {active_provider}")

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _get_optimal_batch_size(self) -> int:
        active_provider = self.session.get_providers()[0]
        if active_provider == "CUDAExecutionProvider":
            free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
            batch_size = max(1, int(free_vram_gb // 1.2))
            logging.info(f"Dynamic Batching (GPU): {free_vram_gb:.1f}GB VRAM free -> Batch size: {batch_size}")
            return batch_size
        else:
            free_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
            batch_size = max(1, int(free_ram_gb // 2.0))
            logging.info(f"Dynamic Batching (CPU Fallback): {free_ram_gb:.1f}GB RAM free -> Batch size: {batch_size}")
            return batch_size

    def separate_vocals(self, audio_path: str, vocal_out: str, instrumental_out: str):
        logging.info(f"Running MDX-Net STFT stem separation on: {audio_path}")

        waveform, sr = torchaudio.load(audio_path)
        waveform = waveform.to(self.device)

        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 2:
            waveform = waveform[:2, :]

        if sr != 44100:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=44100).to(self.device)
            waveform = resampler(waveform)
            sr = 44100

        n_fft = 6144
        hop_length = 1024
        dim_f = 3072
        dim_t = 256

        window = torch.hann_window(n_fft, device=self.device)
        stft = torch.stft(
            waveform, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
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

        pad_frames = (dim_t - (total_frames % dim_t)) % dim_t
        if pad_frames > 0:
            mix_spec = torch.nn.functional.pad(mix_spec, (0, pad_frames))

        padded_frames = mix_spec.shape[2]
        chunks = mix_spec.unfold(2, dim_t, dim_t).permute(2, 0, 1, 3)
        num_chunks = chunks.shape[0]

        batch_size = self._get_optimal_batch_size()
        inst_chunks_list = []

        for i in range(0, num_chunks, batch_size):
            batch_data = chunks[i: i + batch_size].contiguous().cpu().numpy().astype(np.float32)
            batch_output = self.session.run(self.output_names, {self.input_name: batch_data})[0]
            inst_chunks_list.append(batch_output)

        inst_chunks = np.concatenate(inst_chunks_list, axis=0)

        inst_chunks_torch = torch.from_numpy(inst_chunks).to(self.device)
        inst_spec = inst_chunks_torch.permute(1, 2, 0, 3).reshape(4, 3072, padded_frames)
        inst_spec = inst_spec[:, :, :total_frames]

        inst_real = torch.stack([inst_spec[0], inst_spec[2]], dim=0)
        inst_imag = torch.stack([inst_spec[1], inst_spec[3]], dim=0)
        inst_stft_truncated = torch.complex(inst_real, inst_imag)

        inst_stft = torch.nn.functional.pad(inst_stft_truncated, (0, 0, 0, 1))

        inst_waveform = torch.istft(
            inst_stft, n_fft=n_fft, hop_length=hop_length, window=window
        )

        min_len = min(waveform.shape[1], inst_waveform.shape[1])
        orig_trimmed = waveform[:, :min_len]
        inst_trimmed = inst_waveform[:, :min_len]

        vocal_trimmed = orig_trimmed - inst_trimmed

        Path(vocal_out).parent.mkdir(parents=True, exist_ok=True)
        sf.write(vocal_out, vocal_trimmed.cpu().numpy().T, sr)
        sf.write(instrumental_out, inst_trimmed.cpu().numpy().T, sr)

        logging.info(
            f"Successfully generated stem audio files at:\n - {vocal_out}\n - {instrumental_out}"
        )