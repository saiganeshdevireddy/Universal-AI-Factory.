from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Universal AI Factory API"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    supabase_url: str | None = None
    supabase_anon_key: str | None = None
    supabase_storage_bucket: str = "project-assets"
    max_classification_classes: int = Field(default=32, ge=2, le=64)
    max_category_values: int = Field(default=64, ge=2, le=128)
    max_encoded_features: int = Field(default=512, ge=2, le=1024)
    max_training_rows: int = Field(default=20_000, ge=10, le=50_000)
    max_training_cells: int = Field(default=500_000, ge=20, le=2_000_000)

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @property
    def supabase_configured(self) -> bool:
        return bool(self.supabase_url and self.supabase_anon_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
