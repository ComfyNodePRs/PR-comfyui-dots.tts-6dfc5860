"""DotsTTSModelLoader — Load a Dots TTS model from local ComfyUI/models/TTS/ or HuggingFace.

Models are stored in ``ComfyUI/models/TTS/<model_name>/``. If a model folder is
missing or empty, the loader auto-downloads it from HuggingFace on first use.
"""

import logging
import os

logger = logging.getLogger("DotsTTS")

# ---------------------------------------------------------------------------
# Resolve the TTS models directory — register it so ComfyUI knows about it
# ---------------------------------------------------------------------------

TTS_DIR: str | None = None

try:
    import folder_paths

    if "TTS" not in folder_paths.folder_names_and_paths:
        folder_paths.add_model_folder_path(
            "TTS", os.path.join(folder_paths.models_dir, "TTS")
        )
    TTS_DIR = folder_paths.get_folder_paths("TTS")[0]
except (ImportError, AttributeError, IndexError):
    pass

if TTS_DIR is None:
    # Fallback: relative from custom_nodes/comfyui-dots.tts/nodes/
    _here = os.path.dirname(os.path.abspath(__file__))
    _candidate = os.path.abspath(
        os.path.join(_here, "..", "..", "..", "models", "TTS")
    )
    if os.path.isdir(_candidate):
        TTS_DIR = _candidate

# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

MODEL_NAMES = (
    "rednote-hilab/dots.tts-base",
    "rednote-hilab/dots.tts-soar",
    "rednote-hilab/dots.tts-mf",
)

PRECISION_OPTIONS = ("bfloat16", "float16", "float32")


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


class DotsTTSModelLoader:
    """Load a Dots TTS model from local ``ComfyUI/models/TTS/`` or HuggingFace Hub.

    Models are stored in ``ComfyUI/models/TTS/<model_name>/``. Select one from the
    dropdown — if the folder is missing or empty it will be auto-downloaded.
    Use ``custom`` to load from an arbitrary filesystem path or HF repo ID.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (
                    MODEL_NAMES + ("custom",),
                    {
                        "default": "rednote-hilab/dots.tts-soar",
                        "tooltip": (
                            "Model variant to use.\n\n"
                            "Local model path: ``ComfyUI/models/TTS/<repo_org>/<repo_name>/``.\n"
                            "If the folder is missing or empty, auto-downloads from HuggingFace.\n"
                            "Select 'custom' to enter an arbitrary path or HF repo ID."
                        ),
                    },
                ),
                "custom_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Used when model_name is 'custom'. "
                            "Enter a HuggingFace repo ID or a local filesystem path."
                        ),
                    },
                ),
                "precision": (
                    PRECISION_OPTIONS,
                    {
                        "default": "bfloat16",
                        "tooltip": (
                            "Model precision. 'bfloat16' for Ampere+ GPUs, "
                            "'float16' for older GPUs, 'float32' for CPU."
                        ),
                    },
                ),
                "max_generate_length": (
                    "INT",
                    {
                        "default": 500,
                        "min": 100,
                        "max": 2000,
                        "step": 50,
                        "tooltip": (
                            "Maximum total audio patch count (prompt + generated). "
                            "Higher = longer possible output but more VRAM."
                        ),
                    },
                ),
                "auto_download": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label": "Auto-download if missing",
                        "tooltip": (
                            "When enabled, the model is downloaded from HuggingFace "
                            "if the local folder is missing or empty."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("DOTSTTS_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "DotsTTS"
    DESCRIPTION = (
        "Loads a Dots TTS model.\n"
        "Models are stored in ComfyUI/models/TTS/ and auto-downloaded if missing.\n\n"
        "Variants:\n"
        "• base — pretrain, full CFG / NFE control\n"
        "• soar — + SCA alignment, highest zero-shot fidelity (recommended)\n"
        "• mf — + MeanFlow distillation, NFE=4, CFG fused (guidance_scale no-op)"
    )

    @classmethod
    def IS_CHANGED(cls, model_name, custom_path, precision, max_generate_length, auto_download):
        return float("nan")

    def _ensure_local_model(self, model_name: str) -> str:
        """Resolve *model_name* to an on-disk path, downloading if necessary."""
        if TTS_DIR is None:
            raise RuntimeError(
                "ComfyUI/models/TTS/ directory not found. "
                "Create it manually or set up ComfyUI's folder_paths."
            )

        local_path = os.path.join(TTS_DIR, model_name)

        if os.path.isdir(local_path) and os.listdir(local_path):
            return local_path

        # Folder missing or empty — auto-download from HuggingFace
        logger.info(
            "Local model not found at %s — downloading %s ...",
            local_path, model_name,
        )

        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=model_name,
            local_dir=local_path,
            local_dir_use_symlinks=False,
        )

        logger.info("Download complete: %s", local_path)
        return local_path

    def load_model(
        self,
        model_name: str,
        custom_path: str,
        precision: str,
        max_generate_length: int,
        auto_download: bool,
    ):
        # ---------------------------------------------------------------
        # Step 1 — resolve the model path
        # ---------------------------------------------------------------
        if model_name == "custom":
            resolved = custom_path.strip()
            if not resolved:
                raise ValueError("custom_path must be provided when model_name='custom'.")
        else:
            if auto_download:
                resolved = self._ensure_local_model(model_name)
            else:
                if TTS_DIR is None:
                    raise RuntimeError("ComfyUI/models/TTS/ directory not found.")
                candidate = os.path.join(TTS_DIR, model_name)
                if not os.path.isdir(candidate) or not os.listdir(candidate):
                    raise FileNotFoundError(
                        f"Model folder not found at {candidate} "
                        "and auto_download is disabled."
                    )
                resolved = candidate

        # ---------------------------------------------------------------
        # Step 2 — check cache
        # ---------------------------------------------------------------
        from .shared import cache_get, cache_put

        cache_key = f"model_{resolved}_{precision}_{max_generate_length}"
        cached = cache_get(cache_key)
        if cached is not None:
            logger.info("Using cached model: %s", resolved)
            return (cached,)

        # ---------------------------------------------------------------
        # Step 3 — load
        # ---------------------------------------------------------------
        logger.info(
            "Loading model: %s (precision=%s, max_generate_length=%d)",
            resolved, precision, max_generate_length,
        )

        from dots_tts.runtime import DotsTtsRuntime

        if max_generate_length > 500:
            logger.warning("max_generate_length=%d may require significant VRAM.", max_generate_length)

        runtime = DotsTtsRuntime.from_pretrained(
            resolved,
            precision=precision,
            max_generate_length=max_generate_length,
        )

        cache_put(cache_key, runtime)
        logger.info("Model loaded and cached: %s", resolved)
        return (runtime,)
