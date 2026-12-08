"""
Application configuration loaded from environment variables.

All secrets and service URLs are configured here — never hardcoded.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Environment-driven application settings.

    Values are read from a ``.env`` file (if present) and can be
    overridden by actual environment variables.
    """

    # ── Legal_QA Service ──────────────────────────────────────
    legal_qa_base_url: str = "http://localhost:8000"
    legal_qa_timeout: int = 120  # seconds – ML inference is slow

    # ── Database ──────────────────────────────────────────────
    database_url: str = "sqlite:///./conversations.db"

    # ── CORS ──────────────────────────────────────────────────
    cors_origins: str = "*"

    # ── Server ────────────────────────────────────────────────
    app_host: str = "0.0.0.0"
    app_port: int = 8080

    # ── OpenAI API ────────────────────────────────────────────
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    # Speech-to-text models tried in order (first one that works wins).
    openai_transcribe_models: str = "gpt-transcribe,gpt-4o-transcribe,whisper-1"

    # ── Admin Panel & Auth ────────────────────────────────────
    admin_username: str = "admin"
    admin_password: str = "admin123"
    admin_secret_key: str = "legal-qa-admin-secret-key-change-in-production"
    admin_session_expiry_hours: int = 24

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a list."""
        if not self.cors_origins or self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
