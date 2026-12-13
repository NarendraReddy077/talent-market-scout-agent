"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for the Talent Market Scout Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_primary_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_PRIMARY_MODEL")
    gemini_fallback_model: str = Field(
        default="gemini-2.5-flash-lite", alias="GEMINI_FALLBACK_MODEL"
    )

    adzuna_app_id: str = Field(default="", alias="ADZUNA_APP_ID")
    adzuna_app_key: str = Field(default="", alias="ADZUNA_APP_KEY")

    default_user_id: str = Field(default="default-csm", alias="DEFAULT_USER_ID")
    min_postings_threshold: int = Field(default=15, ge=1, alias="MIN_POSTINGS_THRESHOLD")
    default_target_postings: int = Field(default=50, ge=5, le=250, alias="DEFAULT_TARGET_POSTINGS")
    analysis_batch_size: int = Field(default=40, ge=5, le=200, alias="ANALYSIS_BATCH_SIZE")
    max_search_retries: int = 2
    store_persist_path: str = Field(
        default=".data/user_preferences.json", alias="STORE_PERSIST_PATH"
    )

    @property
    def effective_gemini_api_key(self) -> str:
        """Return whichever Gemini/Google API key is configured."""
        return self.gemini_api_key or self.google_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
