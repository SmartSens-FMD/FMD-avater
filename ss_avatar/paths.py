"""Local model layout. Set AVATAR_MODELS before importing the inference modules."""

import os
from pathlib import Path

MODELS_ROOT = Path(os.environ.get("AVATAR_MODELS", "checkpoints")).expanduser().resolve()
FP8_PATH = Path(os.environ.get("AVATAR_A2V_CHECKPOINT", MODELS_ROOT / "avatar-fp8.safetensors")).expanduser()
