from pathlib import Path

import pytest
from pydantic import ValidationError

from fa.settings import Settings, config_dir

_FIELD_ENV_VARS = [name.upper() for name in Settings.model_fields]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Ignore the developer's real env vars and .env file."""
    for var in [*_FIELD_ENV_VARS, "CONFIG_DIR"]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CONFIG_DIR", str(config_dir()))
    monkeypatch.chdir(tmp_path)  # .env is looked up in the working directory
    return tmp_path


def test_default_profile_is_local() -> None:
    settings = Settings()
    assert settings.profile == "local"
    assert settings.encoder.type == "st"
    assert settings.encoder.model == "intfloat/multilingual-e5-small"
    assert settings.index_type == "flat"
    assert set(settings.corpora) == {"fiqa", "sujet"}
    assert settings.corpora["sujet"].language == "fr"


def test_demo_profile_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROFILE", "demo")
    settings = Settings()
    assert settings.profile == "demo"
    assert settings.encoder.type == "onnx"
    assert settings.index_type == "sq8"


def test_shared_defaults_in_both_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    for profile in ("local", "demo"):
        monkeypatch.setenv("PROFILE", profile)
        settings = Settings()
        assert settings.rrf_k == 60
        assert settings.top_k_candidates == 100
        assert settings.rate_limit == "30/minute"
        assert settings.port == 10000


def test_env_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROFILE", "demo")
    monkeypatch.setenv("PORT", "8080")
    monkeypatch.setenv("RRF_K", "30")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    settings = Settings()
    assert settings.port == 8080
    assert settings.rrf_k == 30
    assert settings.log_level == "DEBUG"
    assert settings.index_type == "sq8"  # untouched fields still come from the YAML


def test_nested_env_override_keeps_other_yaml_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENCODER__MAX_LENGTH", "128")
    settings = Settings()
    assert settings.encoder.max_length == 128
    assert settings.encoder.model == "intfloat/multilingual-e5-small"


def test_dotenv_selects_profile_and_env_beats_dotenv(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    (isolated_env / ".env").write_text("PROFILE=demo\nPORT=9000\n", encoding="utf-8")
    assert Settings().profile == "demo"
    assert Settings().port == 9000
    monkeypatch.setenv("PORT", "7000")
    assert Settings().port == 7000


def test_init_kwargs_have_highest_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROFILE", "local")
    settings = Settings(profile="demo")
    assert settings.profile == "demo"
    assert settings.index_type == "sq8"


def test_unknown_profile_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROFILE", "prod")
    with pytest.raises(ValueError, match="Unknown profile 'prod'"):
        Settings()


def test_invalid_env_value_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INDEX_TYPE", "hnsw")
    with pytest.raises(ValidationError):
        Settings()


def test_unknown_yaml_key_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    profiles = tmp_path / "cfg" / "profiles"
    profiles.mkdir(parents=True)
    source = (config_dir() / "profiles" / "local.yaml").read_text(encoding="utf-8")
    (profiles / "local.yaml").write_text(source + "rrf_kk: 10\n", encoding="utf-8")
    monkeypatch.setenv("CONFIG_DIR", str(tmp_path / "cfg"))
    with pytest.raises(ValueError, match="rrf_kk"):
        Settings()
