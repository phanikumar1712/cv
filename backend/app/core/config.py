"""
Application configuration via environment variables (12-factor style).

Values are read from the process environment and from backend/.env (which is
git-ignored — see .env.example for the template). No secrets are hard-coded.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",  # resolved relative to the CWD (run uvicorn from backend/)
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Model artifacts -------------------------------------------------
    MODEL_PATH: Path = BACKEND_DIR.parent / "models" / "best_model.keras"
    CLASS_NAMES_PATH: Path = BACKEND_DIR.parent / "models" / "class_names.json"

    # --- Firebase Cloud Messaging (Admin SDK) ----------------------------
    FIREBASE_ENABLED: bool = False  # false -> mock mode (local dev, no crash)
    FIREBASE_PROJECT_ID: str = ""
    FIREBASE_CREDENTIALS_PATH: str = ""  # service-account JSON; NEVER commit it
    HOSPITAL_FCM_TOPIC: str = "hospital-alerts"

    # --- CORS ------------------------------------------------------------
    FRONTEND_URL: str = "http://localhost:5173"

    # --- Upload limits ----------------------------------------------------
    MAX_UPLOAD_MB: int = 8

    @field_validator("MODEL_PATH", "CLASS_NAMES_PATH", mode="before")
    @classmethod
    def _resolve_relative_to_backend(cls, value):
        """Relative paths in .env are interpreted relative to backend/."""
        path = Path(value)
        return path if path.is_absolute() else (BACKEND_DIR / path).resolve()

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    @property
    def cors_origins(self) -> list[str]:
        """Comma-separated FRONTEND_URL is allowed; localhost variants added for dev."""
        origins = [o.strip() for o in self.FRONTEND_URL.split(",") if o.strip()]
        for dev in ("http://localhost:5173", "http://127.0.0.1:5173"):
            if dev not in origins:
                origins.append(dev)
        return origins


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton (FastAPI dependency-friendly)."""
    return Settings()
