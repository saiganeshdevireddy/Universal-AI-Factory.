import base64
import json
import ipaddress
import re
from functools import lru_cache
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _list_setting(value: str | list[str]) -> list[str]:
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


def _origin(value: str, https_only: bool = False) -> bool:
    try:
        parsed = urlsplit(value)
        _ = parsed.port
        return (value == value.strip() and "*" not in value and "?" not in value and "#" not in value
                and bool(re.fullmatch(r"(?:\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9.-]+)(?::[0-9]{1,5})?", parsed.netloc))
                and parsed.scheme in ({"https"} if https_only else {"http", "https"})
                and not parsed.netloc.endswith(":") and bool(parsed.hostname) and _valid_host(parsed.hostname or "") and parsed.username is None and parsed.password is None
                and not parsed.path and not parsed.query and not parsed.fragment
                and not any(c.isspace() for c in value))
    except ValueError:
        return False


def _valid_host(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return (len(value) <= 253 and all(
            re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
            for label in value.split(".")
        ))


def _local_host(value: str) -> bool:
    if value.lower() == "localhost" or value.lower().endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(value)
        return address.is_loopback or address.is_unspecified
    except ValueError:
        return False


def _privileged_key(value: str) -> bool:
    if value.startswith("sb_secret_"):
        return True
    try:
        parts = value.split(".")
        if len(parts) == 3:
            payload = parts[1] + "=" * (-len(parts[1]) % 4)
            return json.loads(base64.urlsafe_b64decode(payload)).get("role") == "service_role"
    except (ValueError, TypeError, AttributeError):
        pass
    return False


class Settings(BaseSettings):
    app_name: str = "Universal AI Factory API"
    app_env: Literal["development", "test", "production"] = "development"
    api_v1_prefix: str = "/api/v1"
    allowed_hosts: Annotated[list[str], NoDecode] = ["localhost", "127.0.0.1", "::1"]
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    supabase_url: str | None = None
    supabase_anon_key: str | None = Field(default=None, repr=False)
    supabase_storage_bucket: str = "project-assets"
    max_classification_classes: int = Field(default=32, ge=2, le=64)
    max_category_values: int = Field(default=64, ge=2, le=128)
    max_encoded_features: int = Field(default=512, ge=2, le=1024)
    max_training_rows: int = Field(default=20_000, ge=10, le=50_000)
    max_training_cells: int = Field(default=500_000, ge=20, le=2_000_000)

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True)

    @field_validator("cors_origins", "allowed_hosts", mode="before")
    @classmethod
    def parse_lists(cls, value: str | list[str]) -> list[str]:
        return _list_setting(value)

    @model_validator(mode="after")
    def validate_security_settings(self):
        if not self.allowed_hosts or not all(_valid_host(host) for host in self.allowed_hosts):
            raise ValueError("ALLOWED_HOSTS must contain explicit host names or IP addresses")
        if not self.cors_origins or not all(_origin(origin, self.app_env == "production") for origin in self.cors_origins):
            raise ValueError("CORS_ORIGINS must contain explicit valid origins")
        if self.supabase_anon_key and _privileged_key(self.supabase_anon_key):
            raise ValueError("SUPABASE_ANON_KEY must be a public key")
        if self.app_env == "production":
            if any(_local_host(host) for host in self.allowed_hosts):
                raise ValueError("Production ALLOWED_HOSTS must contain public host names")
            if any(_local_host(urlsplit(origin).hostname or "") for origin in self.cors_origins):
                raise ValueError("Production CORS_ORIGINS must not use localhost")
            if not self.supabase_url or not _origin(self.supabase_url.removesuffix("/"), True) or _local_host(urlsplit(self.supabase_url).hostname or "") or not self.supabase_anon_key:
                raise ValueError("Production requires an HTTPS SUPABASE_URL and public SUPABASE_ANON_KEY")
        return self

    @property
    def supabase_configured(self) -> bool:
        return bool(self.supabase_url and self.supabase_anon_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
