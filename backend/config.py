from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class Settings:
    model_name: str = os.getenv("MODEL_NAME", "distilgpt2")
    device: str = os.getenv("MODEL_DEVICE", "auto")
    green_fraction: float = float(os.getenv("WATERMARK_GREEN_FRACTION", "0.25"))
    logit_bias: float = float(os.getenv("WATERMARK_LOGIT_BIAS", "2.0"))
    detection_threshold: float = float(os.getenv("WATERMARK_Z_THRESHOLD", "4.0"))
    protocol_path: Path = Path(
        os.getenv("WEBUI_PROTOCOL_PATH", ROOT_DIR / "frontend" / "dist" / "protocol.bin")
    )
    webui_library_path: Path | None = (
        Path(value) if (value := os.getenv("WEBUI_FFI_LIBRARY")) else None
    )


settings = Settings()
