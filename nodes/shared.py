"""Shared utilities for Dots TTS nodes.

Provides model caching, audio format conversion, and logging setup.
"""

import logging
import os
import tempfile
import threading
from typing import Optional

import numpy as np
import torch

import comfy.model_management as mm

logger = logging.getLogger("DotsTTS")

# ---------------------------------------------------------------------------
# Model cache (thread-safe)
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_cache: dict[str, object] = {}


def cache_get(key: str) -> Optional[object]:
    with _lock:
        return _cache.get(key)


def cache_put(key: str, value: object) -> None:
    with _lock:
        _cache[key] = value


def cache_clear() -> None:
    with _lock:
        _cache.clear()


# ---------------------------------------------------------------------------
# Audio conversion helpers (ComfyUI AUDIO ↔ raw tensors)
# ---------------------------------------------------------------------------

def comfy_audio_to_numpy(audio_dict: dict, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Convert a ComfyUI AUDIO dict to a mono numpy array (1D).

    ComfyUI AUDIO format: ``{"waveform": torch.Tensor, "sample_rate": int}``
    where ``waveform`` has shape ``(batch, channels, samples)``.

    Returns ``(audio_np, sample_rate)`` with ``audio_np`` of shape ``(samples,)``.
    """
    waveform = audio_dict["waveform"]
    sr = audio_dict["sample_rate"]

    # Squeeze batch and channel dims → 1D
    audio = waveform.squeeze().cpu().numpy()
    if audio.ndim > 1:
        # Take first channel if still multi-channel
        audio = audio[0]

    return audio.astype(np.float32), sr


def numpy_audio_to_comfy(audio_np: np.ndarray, sample_rate: int) -> dict:
    """Convert a 1D numpy audio array to a ComfyUI AUDIO dict.

    ComfyUI expects ``waveform`` shape ``(1, 1, samples)``.
    """
    tensor = torch.from_numpy(audio_np).float().unsqueeze(0).unsqueeze(0)
    return {"waveform": tensor, "sample_rate": sample_rate}


# ---------------------------------------------------------------------------
# Temp-file helper (reference audio for dots_tts needs a file path)
# ---------------------------------------------------------------------------

_temp_files: list[str] = []


def save_temp_audio(audio_np: np.ndarray, sample_rate: int) -> str:
    """Write audio to a temporary WAV file and return its path."""
    import soundfile as sf

    fd, path = tempfile.mkstemp(suffix=".wav", prefix="dots_tts_prompt_")
    os.close(fd)
    sf.write(path, audio_np, sample_rate)
    _temp_files.append(path)
    return path


def cleanup_temp_files() -> None:
    for path in _temp_files:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
    _temp_files.clear()


# ---------------------------------------------------------------------------
# Interrupt handling
# ---------------------------------------------------------------------------

def check_interrupt() -> None:
    """Check if ComfyUI processing was interrupted and raise if so."""
    try:
        mm.throw_exception_if_processing_interrupted()
    except Exception:
        cleanup_temp_files()
        raise


# ---------------------------------------------------------------------------
# Seed helpers
# ---------------------------------------------------------------------------

def manual_seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
