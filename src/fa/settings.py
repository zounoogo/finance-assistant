"""Application settings: a YAML profile (configs/profiles/<profile>.yaml) overridden by env vars.

Priority, highest first:
    explicit keyword arguments > environment variables > .env file > profile YAML > field defaults

Nested fields are overridden with a double underscore, e.g. ``ENCODER__MAX_LENGTH=256``.
The configs directory defaults to ``<repo>/configs`` and can be moved with ``CONFIG_DIR``
(needed in the Docker image, where the package is installed in site-packages).
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

Profile = Literal["local", "demo"]
CorpusName = Literal["fiqa", "sujet"]

PROFILES: tuple[str, ...] = ("local", "demo")
DEFAULT_PROFILE = "local"
_REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class CorpusConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: Literal["en", "fr"]


class EncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["st", "onnx"]
    model: str = Field(description="Hugging Face model id (st) or model directory (onnx)")
    max_length: int = Field(default=512, gt=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    profile: Profile = DEFAULT_PROFILE
    artifacts_dir: Path = Path("artifacts")
    artifacts_lock: Path = Path("artifacts.lock.json")
    data_dir: Path = Path("data")
    corpora: dict[CorpusName, CorpusConfig]
    encoder: EncoderConfig
    index_type: Literal["flat", "sq8"]
    rrf_k: int = Field(default=60, gt=0)
    top_k_candidates: int = Field(default=100, gt=0)
    rate_limit: str = "30/minute"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    port: int = Field(default=10000, gt=0, lt=65536)

    # LLM client (used from P2 on). The model has no default: it must be chosen explicitly.
    llm_backend: Literal["ollama", "gemini", "fake"] = "ollama"
    llm_model: str | None = None
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)
    llm_cache_path: Path | None = Path("data/cache/llm.sqlite")
    ollama_url: str = "http://localhost:11434"
    gemini_api_key: SecretStr | None = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        profile = _resolve_profile(init_settings, env_settings, dotenv_settings)
        yaml_settings = _ProfileYamlSource(settings_cls, profile_file(profile))
        return init_settings, env_settings, dotenv_settings, yaml_settings, file_secret_settings


class _ProfileYamlSource(YamlConfigSettingsSource):
    """YAML source that refuses unknown keys, so a typo in a profile fails loudly."""

    def __init__(self, settings_cls: type[BaseSettings], yaml_file: Path) -> None:
        _check_yaml_keys(yaml_file, set(settings_cls.model_fields))
        super().__init__(settings_cls, yaml_file=yaml_file, yaml_file_encoding="utf-8")


def config_dir() -> Path:
    return Path(os.environ.get("CONFIG_DIR", _REPO_CONFIG_DIR))


def profile_file(profile: str) -> Path:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}: expected one of {PROFILES}")
    path = config_dir() / "profiles" / f"{profile}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Profile file not found: {path} (set CONFIG_DIR?)")
    return path


def _resolve_profile(*sources: PydanticBaseSettingsSource) -> str:
    """Return the profile from the first source that sets it (same priority as the fields)."""
    for source in sources:
        value: Any = source().get("profile")
        if value:
            return str(value)
    return DEFAULT_PROFILE


def _check_yaml_keys(path: Path, allowed: set[str]) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {unknown}")
    if "profile" in data:
        raise ValueError(f"{path} must not set 'profile': it is chosen by the file name")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded once."""
    return Settings()
