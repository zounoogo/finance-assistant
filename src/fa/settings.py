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
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

Profile = Literal["local", "demo"]
CorpusName = Literal["fiqa", "sujet", "financebench", "qonto"]

PROFILES: tuple[str, ...] = ("local", "demo")
DEFAULT_PROFILE = "local"
_REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class CorpusConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: Literal["en", "fr"]
    mode: Literal["bm25", "dense", "hybrid"] = Field(
        default="hybrid", description="Retrieval of /v1/ask"
    )
    rerank: bool = Field(default=True, description="Apply the reranker on this corpus")
    chunking: Literal["plain", "table"] | None = Field(
        default=None, description="Chunking variant of the PDF corpora (financebench only)"
    )


class EncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["st", "onnx"]
    model: str = Field(description="Hugging Face model id (st) or model directory (onnx)")
    max_length: int = Field(default=512, gt=0)


class RerankerConfig(BaseModel):
    """Cross-encoder applied to the hybrid top ``top_n_in``; ``top_k_out`` passages are kept.

    ``model`` is a Hugging Face id (type ``st``) or a directory relative to ``artifacts_dir``
    (type ``onnx``).
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["none", "st", "onnx"] = "none"
    model: str | None = None
    top_n_in: int = Field(default=50, gt=0)
    top_k_out: int = Field(default=5, gt=0)

    @model_validator(mode="after")
    def _check(self) -> "RerankerConfig":
        if self.top_k_out > self.top_n_in:
            raise ValueError(
                f"top_k_out ({self.top_k_out}) must not exceed top_n_in ({self.top_n_in})"
            )
        if self.type != "none" and not self.model:
            raise ValueError(f"reranker type {self.type!r} needs a model")
        return self


class LLMConfig(BaseModel):
    """One LLM role (generator, judge, fallback judge) with the quotas of its model.

    The model has no default and is read from the environment (LLM__MODEL, JUDGE__MODEL,
    JUDGE_FALLBACK__MODEL).
    """

    model_config = ConfigDict(extra="forbid")

    backend: Literal["ollama", "gemini", "fake"] = "ollama"
    model: str | None = None
    rpm: int = Field(default=5, gt=0, description="Requests per minute, shared by the process")
    tpm: int | None = Field(default=None, gt=0, description="Input tokens per minute")
    daily_budget: int = Field(default=100, gt=0, description="Calls per day before BudgetExceeded")
    timeout_s: float = Field(default=60.0, gt=0)


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k_context: int = Field(default=5, gt=0, le=8)
    max_context_chars: int = Field(default=12000, gt=0)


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
    ask_rate_limit: str = "6/minute"  # /v1/ask, per IP: each call may cost an LLM call
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    port: int = Field(default=10000, gt=0, lt=65536)

    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

    # LLM client (P2): `llm` generates, `judge` grades; backend, model and quotas live there.
    llm: LLMConfig = Field(default_factory=LLMConfig)
    judge: LLMConfig = Field(default_factory=lambda: LLMConfig(backend="gemini"))
    judge_fallback: LLMConfig = Field(default_factory=lambda: LLMConfig(backend="gemini"))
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
