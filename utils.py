"""Fungsi kecil yang dipakai bersama oleh semua lab."""
import random

import numpy as np
import soundfile as sf
import torch


def get_device():
    """CUDA (NVIDIA) -> MPS (Mac Apple Silicon) -> CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed=42):
    """Supaya hasil bisa diulang."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_audio(path):
    """Baca file WAV menjadi tensor (channel, samples) dan sample rate.

    Memakai soundfile karena torchaudio.load versi baru butuh paket torchcodec.
    """
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T), sr
