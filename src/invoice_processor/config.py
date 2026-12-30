
"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Settings used by the application."""

    gemini_api_key: str
    gemini_model: str


def load_settings() -> Settings:
    """Load Gemini settings from environment variables."""

    load_dotenv()

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv(
            "GEMINI_MODEL",
            "gemini-2.5-flash",
        ),
    )
