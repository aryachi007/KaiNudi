"""Configuration and environment helpers for the ISL FastAPI + LangGraph + Groq backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

SUPPORTED_LANGUAGES = {"en", "hi", "kn", "ta"}
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "ta": "Tamil",
}

PRIMARY_GROQ_MODEL = "openai/gpt-oss-120b"
FALLBACK_GROQ_MODEL = "openai/gpt-oss-20b"

DEFAULT_BASE_LABELS: List[str] = [
    "Hi, thank you!",
    "Hi, I am cycling.",
    "Thank you for the fish.",
    "Hi, look at the plane.",
    "I saw a cow while cycling.",
    "Hi, look at the fish.",
    "Thank you, have a safe flight.",
    "There is a cow and a fish.",
]

_PLACEHOLDER_PREFIXES = ("your_", "https://your-")


def _is_real_value(value: str) -> bool:
    cleaned = value.strip()
    if not cleaned:
        return False
    return not any(cleaned.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    supabase_url: str = os.getenv("SUPABASE_URL", "").strip()
    supabase_service_role_key: str = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    artifacts_dir: Path = Path(os.getenv("ARTIFACTS_DIR", str(ROOT_DIR / "backend" / "artifacts")))
    feature_spec_path: Path = Path(os.getenv("FEATURE_SPEC_PATH", str(ROOT_DIR / "ml" / "feature_spec.json")))

    @property
    def groq_configured(self) -> bool:
        return _is_real_value(self.groq_api_key)

    @property
    def supabase_configured(self) -> bool:
        return _is_real_value(self.supabase_url) and _is_real_value(self.supabase_service_role_key)


settings = Settings()
