import pytest

from agy_acp.config import DEFAULT_LOCATION, DEFAULT_MODELS, BridgeConfig, ConfigError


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
