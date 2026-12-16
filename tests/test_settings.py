import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from fa.settings import Settings, config_dir

_FIELD_ENV_VARS = [name.upper() for name in Settings.model_fields]
_NESTED_PREFIXES = (
    "LLM__",
    "JUDGE__",
    "JUDGE_FALLBACK__",
    "RERANKER__",
    "GENERATION__",
    "ENCODER__",
    "CORPORA__",
)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Ignore the developer's real env vars and .env file."""
    for var in [*_FIELD_ENV_VARS, "CONFIG_DIR"]:
        monkeypatch.delenv(var, raising=False)
    for var in [v for v in os.environ if v.startswith(_NESTED_PREFIXES)]:
        monkeypatch.delenv(var)
    monkeypatch.setenv("CONFIG_DIR", str(config_dir()))
    monkeypatch.chdir(tmp_path)  # .env is looked up in the working directory
    return tmp_path


def test_default_profile_is_local() -> None:
    settings = Settings()
    assert settings.profile == "local"
    assert settings.encoder.type == "st"
    assert settings.encoder.model == "intfloat/multilingual-e5-small"
    assert settings.index_type == "flat"
    assert set(settings.corpora) == {"fiqa", "sujet", "financebench", "qonto"}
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


# --- P2 fields (step 2.1) ----------------------------------------------------------------------


def test_local_profile_p2_fields() -> None:
    settings = Settings(profile="local")
    assert settings.corpora["financebench"].language == "en"
    assert settings.corpora["financebench"].chunking == "table"
    assert {name: c.mode for name, c in settings.corpora.items() if name != "fiqa"} == {
        "financebench": "dense",
        "qonto": "hybrid",
        "sujet": "bm25",
    }
    assert not any(settings.corpora[name].rerank for name in ("financebench", "qonto", "sujet"))
    assert settings.corpora["qonto"].language == "fr"
    assert settings.corpora["qonto"].rerank is False
    assert settings.corpora["fiqa"].chunking is None
    assert settings.reranker.type == "st"
    assert settings.reranker.model
    assert settings.llm.backend == "ollama"
    assert settings.generation.k_context == 5


def test_demo_profile_p2_fields() -> None:
    settings = Settings(profile="demo")
    assert set(settings.corpora) == {"fiqa", "sujet"}  # P2 corpora arrive with the artifacts
    assert settings.reranker.type == "none"
    assert settings.llm.backend == "gemini"
    assert settings.llm.model is None  # never in the YAML
    assert settings.llm.rpm > 0
    assert settings.llm.daily_budget > 0
    assert settings.generation.max_context_chars > 0


def test_llm_model_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__MODEL", "some-model")
    monkeypatch.setenv("LLM__RPM", "12")
    settings = Settings(profile="demo")
    assert settings.llm.model == "some-model"
    assert settings.llm.rpm == 12
    assert settings.llm.backend == "gemini"  # other nested fields keep the YAML value


def test_env_beats_dotenv_for_nested_llm_fields(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    (isolated_env / ".env").write_text("LLM__MODEL=from-dotenv\nLLM__RPM=3\n", encoding="utf-8")
    settings = Settings(profile="demo")
    assert (settings.llm.model, settings.llm.rpm) == ("from-dotenv", 3)
    monkeypatch.setenv("LLM__MODEL", "from-env")
    assert Settings(profile="demo").llm.model == "from-env"


def test_init_kwargs_beat_env_for_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RERANKER__TOP_N_IN", "30")
    assert Settings(profile="local").reranker.top_n_in == 30
    explicit = Settings(profile="local", reranker={"type": "none", "top_n_in": 10})
    assert explicit.reranker.top_n_in == 10
    assert explicit.reranker.type == "none"


def test_reranker_top_k_out_cannot_exceed_top_n_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RERANKER__TOP_N_IN", "3")
    with pytest.raises(ValidationError, match="top_k_out"):
        Settings(profile="local")


def test_real_reranker_needs_a_model() -> None:
    with pytest.raises(ValidationError, match="needs a model"):
        Settings(profile="demo", reranker={"type": "onnx"})


def test_unknown_corpus_or_chunking_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        Settings(profile="local", corpora={"other": {"language": "en"}})
    with pytest.raises(ValidationError):
        Settings(profile="local", corpora={"financebench": {"language": "en", "chunking": "x"}})


def test_unknown_llm_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__MODL", "typo")
    with pytest.raises(ValidationError):
        Settings(profile="local")


def test_each_llm_role_has_its_model_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE__MODEL", "judge-model")
    monkeypatch.setenv("JUDGE_FALLBACK__MODEL", "spare-model")
    settings = Settings(profile="local")
    assert (settings.llm.rpm, settings.llm.tpm, settings.llm.daily_budget) == (12, 200000, 480)
    judge, spare = settings.judge, settings.judge_fallback
    assert (judge.model, judge.rpm, judge.tpm, judge.daily_budget) == (
        "judge-model",
        25,
        14000,
        14000,
    )
    assert (spare.model, spare.rpm, spare.tpm, spare.daily_budget) == (
        "spare-model",
        12,
        200000,
        480,
    )
