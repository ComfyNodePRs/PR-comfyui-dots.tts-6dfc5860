"""ComfyUI custom nodes for Dots TTS — zero-shot text-to-speech.

Provides two nodes:
  - DotsTTSModelLoader — loads a Dots TTS model from HuggingFace/local path
  - DotsTTSGenerate   — text → speech with optional voice cloning

Model weights are auto-downloaded from HuggingFace on first use.
"""

__version__ = "0.1.0"

import importlib.util
import logging
import sys
from typing import Any, Dict

_HERE = __path__[0] if hasattr(__path__, '__getitem__') else __file__  # type: ignore

logger = logging.getLogger("DotsTTS")
logger.propagate = False

if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[DotsTTS] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------

_REQUIRED_PACKAGES = {
    "dots_tts": {
        "pip": "dots-tts",
        "hint": "Install: pip install dots-tts",
    },
    "soundfile": {
        "pip": "soundfile",
        "hint": "Install: pip install soundfile",
    },
}


def _check_deps() -> list[str]:
    missing: list[str] = []
    for mod_name, info in _REQUIRED_PACKAGES.items():
        if importlib.util.find_spec(mod_name) is None:
            missing.append(f"{mod_name} ({info['pip']})")
            logger.error("Missing package: %s — %s", mod_name, info["hint"])
    return missing


# ---------------------------------------------------------------------------
# Node registration
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS: Dict[str, Any] = {}
NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {}

missing_deps = _check_deps()

if not missing_deps:
    try:
        from .nodes import DotsTTSModelLoader, DotsTTSGenerate

        NODE_CLASS_MAPPINGS["DotsTTSModelLoader"] = DotsTTSModelLoader
        NODE_DISPLAY_NAME_MAPPINGS["DotsTTSModelLoader"] = "Dots TTS Model Loader"

        NODE_CLASS_MAPPINGS["DotsTTSGenerate"] = DotsTTSGenerate
        NODE_DISPLAY_NAME_MAPPINGS["DotsTTSGenerate"] = "Dots TTS Generate"

        logger.info(
            "Registered %d nodes (v%s): %s",
            len(NODE_CLASS_MAPPINGS),
            __version__,
            ", ".join(NODE_DISPLAY_NAME_MAPPINGS.values()),
        )
    except Exception as e:
        logger.error("Failed to register nodes: %s", e, exc_info=True)
        NODE_CLASS_MAPPINGS.clear()
        NODE_DISPLAY_NAME_MAPPINGS.clear()
else:
    logger.error(
        "Missing dependencies: %s. Install them and restart ComfyUI.",
        ", ".join(missing_deps),
    )

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
