"""DotsTTSGenerate — Text-to-speech generation node.

Takes a loaded DotsTTS model, text, and optional reference audio for voice cloning.
Outputs an AUDIO tensor consumable by downstream ComfyUI nodes.
"""

import logging

import numpy as np
import torch

from .shared import (
    check_interrupt,
    cleanup_temp_files,
    comfy_audio_to_numpy,
    manual_seed_all,
    numpy_audio_to_comfy,
    save_temp_audio,
    logger,
)

try:
    from comfy.utils import ProgressBar
    _PBAR = True
except ImportError:
    _PBAR = False

TEMPLATE_OPTIONS = ("tts", "instruction_tts", "text_to_audio")
ODE_METHOD_OPTIONS = ("euler",)


class DotsTTSGenerate:
    """Generate speech from text using a loaded Dots TTS model.

    Supports zero-shot voice cloning by providing a reference audio clip and its
    transcript.  When no reference audio is provided the model generates with a
    random voice.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "DOTSTTS_MODEL",
                    {
                        "tooltip": "The Dots TTS model from DotsTTSModelLoader.",
                    },
                ),
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Hello, this is a quick speech synthesis test.",
                        "tooltip": "Text to synthesize into speech.",
                    },
                ),
                "num_steps": (
                    "INT",
                    {
                        "default": 10,
                        "min": 4,
                        "max": 64,
                        "step": 1,
                        "tooltip": (
                            "Diffusion sampling steps.\n"
                            "• base/soar: 10 (default), 32 for best quality\n"
                            "• mf (MeanFlow): 4 (NFE=4 is the recommended setting)"
                        ),
                    },
                ),
                "guidance_scale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.1,
                        "tooltip": (
                            "Classifier-free guidance scale.\n"
                            "• base/soar: 1.0–1.2 recommended\n"
                            "• mf (MeanFlow): no-op (CFG is fused into the student model)"
                        ),
                    },
                ),
                "speaker_scale": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 0.0,
                        "max": 5.0,
                        "step": 0.1,
                        "tooltip": "Scale applied to the reference speaker embedding.",
                    },
                ),
                "template_name": (
                    TEMPLATE_OPTIONS,
                    {
                        "default": "tts",
                        "tooltip": (
                            "Generation template. 'tts' for standard TTS, "
                            "'instruction_tts' for instruction-following, "
                            "'text_to_audio' for general audio generation."
                        ),
                    },
                ),
                "language": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Language tag. Leave empty for auto-detect, or specify "
                            "a language code (e.g. 'EN', 'ZH', 'JA'). "
                            "Set to 'none' to skip language tagging."
                        ),
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 2**31 - 1,
                        "tooltip": "Random seed for reproducibility. 0 = fully random.",
                    },
                ),
                "normalize_text": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Whether to normalize text before inference.",
                    },
                ),
            },
            "optional": {
                "prompt_audio": (
                    "AUDIO",
                    {
                        "tooltip": (
                            "Reference audio for voice cloning (3-15 seconds of "
                            "clear speech). If not connected, generates a random voice."
                        ),
                    },
                ),
                "prompt_text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": (
                            "Exact transcript of the reference audio. "
                            "Required when prompt_audio is connected."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "DotsTTS"
    DESCRIPTION = (
        "Generate speech from text using Dots TTS. Supports zero-shot voice "
        "cloning from reference audio.\n\n"
        "Model variant notes:\n"
        "• base / soar — standard model, guidance_scale is active, 10-32 steps\n"
        "• mf (MeanFlow) — distilled, guidance_scale is a no-op, NFE=4 recommended\n\n"
        "Outputs a 48 kHz mono WAV audio tensor."
    )

    def generate(
        self,
        model,
        text: str,
        num_steps: int,
        guidance_scale: float,
        speaker_scale: float,
        template_name: str,
        language: str,
        seed: int,
        normalize_text: bool,
        prompt_audio: dict = None,
        prompt_text: str = "",
    ):
        check_interrupt()

        # --- Seed ---
        actual_seed = seed if seed != 0 else int(torch.randint(0, 2**31, (1,)).item())
        manual_seed_all(actual_seed)

        # --- Resolve language ---
        lang = language.strip() or None
        if lang == "none":
            lang = None

        # --- Prepare reference audio ---
        prompt_audio_path = None
        if prompt_audio is not None:
            audio_np, sr = comfy_audio_to_numpy(prompt_audio)
            prompt_audio_path = save_temp_audio(audio_np, sr)

        pt = prompt_text.strip() or None

        # --- Detect model variant for parameter guidance ---
        model_path = str(getattr(model, "pretrained_path", "")).lower()
        is_mf = "mf" in model_path or "meanflow" in model_path
        if is_mf and guidance_scale != 0.0:
            logger.warning(
                "dots.tts-mf detected: guidance_scale=%.1f is a no-op "
                "(CFG is fused into the student model). Set num_steps=4 for the recommended NFE.",
                guidance_scale,
            )

        # --- Progress ---
        pbar = ProgressBar(1) if _PBAR else None
        if pbar:
            pbar.update_absolute(0, 1)

        # --- Generate ---
        result = model.generate(
            text=text,
            prompt_audio_path=prompt_audio_path,
            prompt_text=pt,
            template_name=template_name,
            language=lang,
            speaker_scale=speaker_scale,
            ode_method="euler",
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            normalize_text=normalize_text,
        )

        audio_tensor = result["audio"]  # shape (1, samples), float32 on CPU
        sample_rate = result["sample_rate"]

        # Convert to ComfyUI AUDIO format: (1, 1, samples)
        audio_np = audio_tensor.float().cpu().squeeze().numpy()
        comfy_audio = numpy_audio_to_comfy(audio_np, sample_rate)

        duration = len(audio_np) / sample_rate
        logger.info(
            "Generated %.2fs of audio at %dHz (seed=%d, steps=%d, gs=%.1f, ss=%.1f)",
            duration,
            sample_rate,
            actual_seed,
            num_steps,
            guidance_scale,
            speaker_scale,
        )

        # Cleanup temp files
        cleanup_temp_files()

        if pbar:
            pbar.update_absolute(1, 1)

        return (comfy_audio,)
