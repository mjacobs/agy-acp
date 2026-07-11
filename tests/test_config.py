import pytest

from agy_acp.config import (
    DEFAULT_LOCATION,
    DEFAULT_MODELS,
    DEFAULT_TIMEOUT_SECONDS,
    BridgeConfig,
    ConfigError,
)


def test_from_env_api_key():
    cfg = BridgeConfig.from_env({"GEMINI_API_KEY": "sk-test"})
    assert cfg.api_key == "sk-test"
    assert cfg.vertex is False
    assert cfg.models == DEFAULT_MODELS
    assert cfg.location == DEFAULT_LOCATION


def test_from_env_vertex():
    cfg = BridgeConfig.from_env(
        {"AGY_ACP_VERTEX": "1", "AGY_ACP_PROJECT": "test-project"}
    )
    assert cfg.vertex is True
    assert cfg.project == "test-project"
    assert cfg.location == "global"
    assert cfg.api_key is None


def test_from_env_vertex_custom_location():
    cfg = BridgeConfig.from_env(
        {
            "AGY_ACP_VERTEX": "1",
            "AGY_ACP_PROJECT": "p",
            "AGY_ACP_LOCATION": "us-central1",
        }
    )
    assert cfg.location == "us-central1"


def test_from_env_models_override():
    cfg = BridgeConfig.from_env(
        {
            "GEMINI_API_KEY": "k",
            "AGY_ACP_MODELS": "gemini-3.5-flash, gemini-9-experimental",
        }
    )
    assert cfg.models == ("gemini-3.5-flash", "gemini-9-experimental")


def test_from_env_vertex_case_insensitive_falsy():
    for value in ("FALSE", "False", "false", "0", ""):
        cfg = BridgeConfig.from_env({"GEMINI_API_KEY": "k", "AGY_ACP_VERTEX": value})
        assert cfg.vertex is False, value


def test_from_env_vertex_case_insensitive_truthy():
    for value in ("1", "TRUE", "True", "yes", " 1 "):
        cfg = BridgeConfig.from_env({"AGY_ACP_VERTEX": value, "AGY_ACP_PROJECT": "p"})
        assert cfg.vertex is True, value


def test_from_env_no_auth_raises():
    with pytest.raises(ConfigError, match="auth"):
        BridgeConfig.from_env({})


def test_from_env_vertex_without_project_raises():
    with pytest.raises(ConfigError, match="AGY_ACP_PROJECT"):
        BridgeConfig.from_env({"AGY_ACP_VERTEX": "1"})


def test_timeout_defaults_when_unset():
    cfg = BridgeConfig.from_env({"GEMINI_API_KEY": "k"})
    assert cfg.timeout_seconds == DEFAULT_TIMEOUT_SECONDS


def test_timeout_explicit_value():
    cfg = BridgeConfig.from_env(
        {"GEMINI_API_KEY": "k", "AGY_ACP_TIMEOUT_SECONDS": "42"}
    )
    assert cfg.timeout_seconds == 42


def test_timeout_zero_disables():
    cfg = BridgeConfig.from_env(
        {"GEMINI_API_KEY": "k", "AGY_ACP_TIMEOUT_SECONDS": "0"}
    )
    assert cfg.timeout_seconds == 0


def test_timeout_non_integer_raises():
    with pytest.raises(ConfigError, match="AGY_ACP_TIMEOUT_SECONDS"):
        BridgeConfig.from_env(
            {"GEMINI_API_KEY": "k", "AGY_ACP_TIMEOUT_SECONDS": "soon"}
        )


def test_timeout_negative_raises():
    with pytest.raises(ConfigError, match=">= 0"):
        BridgeConfig.from_env(
            {"GEMINI_API_KEY": "k", "AGY_ACP_TIMEOUT_SECONDS": "-5"}
        )


def test_dual_auth_warns_vertex_wins(capsys):
    cfg = BridgeConfig.from_env(
        {
            "GEMINI_API_KEY": "k",
            "AGY_ACP_VERTEX": "1",
            "AGY_ACP_PROJECT": "p",
        }
    )
    # Vertex takes precedence, but the API key is still recorded.
    assert cfg.vertex is True
    assert cfg.api_key == "k"
    err = capsys.readouterr().err
    assert "GEMINI_API_KEY" in err and "AGY_ACP_VERTEX" in err
    assert "Vertex" in err
    assert "ignored" in err


def test_no_dual_auth_warning_when_only_one_set(capsys):
    BridgeConfig.from_env({"GEMINI_API_KEY": "k"})
    assert capsys.readouterr().err == ""
