"""Dots TTS nodes for ComfyUI."""

from .model_loader import DotsTTSModelLoader
from .generate import DotsTTSGenerate

__all__ = [
    "DotsTTSModelLoader",
    "DotsTTSGenerate",
]
