import pytest

from agy_acp.config import BridgeConfig
from agy_acp.sdk_runner import BridgeError, add_remediation_hint, build_agent_config


def vertex_cfg(models=("gemini-3.5-flash",)):
    return BridgeConfig(
        api_key=None, vertex=True, project="test-project", location="global", models=models
    )


def api_cfg():
    return BridgeConfig(
        api_key="sk-test", vertex=False, project=None, location="global",
        models=("gemini-3.5-flash",),
    )


def test_build_vertex_readonly():
    config = build_agent_config(vertex_cfg(), "gemini-3.5-flash", agentic=False, cwd="/repo")
    assert config.vertex is True
    assert config.project == "test-project"
    assert config.location == "global"
    assert config.model == "gemini-3.5-flash"
    assert config.workspaces == ["/repo"]


def test_build_api_key():
    config = build_agent_config(api_cfg(), "gemini-3.5-flash", agentic=False, cwd="/repo")
    assert config.api_key == "sk-test"
    assert config.vertex is None or config.vertex is False


def test_build_agentic_enables_capabilities():
    config = build_agent_config(vertex_cfg(), "gemini-3.5-flash", agentic=True, cwd="/repo")
    # Agentic mode passes an explicit CapabilitiesConfig and allow-all policy.
    assert config.capabilities is not None


def test_thinking_suffix_parsed_off_model_name():
    config = build_agent_config(
        vertex_cfg(), "gemini-3.5-flash:high", agentic=False, cwd="/repo"
    )
    # The raw suffix must never reach the API as part of the model name.
    assert config.model == "gemini-3.5-flash" or (
        config.models and config.models[0].name == "gemini-3.5-flash"
    )


def test_remediation_hint_for_stale_adc():
    hinted = add_remediation_hint('auth: "invalid_grant" "reauth related error (invalid_rapt)"')
    assert "gcloud auth application-default login" in hinted


def test_remediation_hint_passthrough():
    assert add_remediation_hint("some other error") == "some other error"


# --- Adapted/added coverage: the brief's capabilities assertion is trivially
# true (capabilities always defaults non-None on LocalAgentConfig), so these
# tests verify the invariant that actually distinguishes the two modes: the
# policy set. Attribute access only -- no google.antigravity import here, so
# sdk_runner stays the sole SDK touchpoint.


def _has_policy(config, tool, decision):
    return any(
        p.tool == tool and p.decision.value == decision for p in config.policies
    )


def test_agentic_uses_allow_all_policy():
    config = build_agent_config(vertex_cfg(), "gemini-3.5-flash", agentic=True, cwd="/repo")
    assert _has_policy(config, "*", "APPROVE")
    # No blanket deny in agentic mode.
    assert not _has_policy(config, "*", "DENY")


def test_readonly_denies_writes():
    config = build_agent_config(vertex_cfg(), "gemini-3.5-flash", agentic=False, cwd="/repo")
    # Deny-by-default with read tools allowed back.
    assert _has_policy(config, "*", "DENY")
    assert _has_policy(config, "view_file", "APPROVE")
    # Write/exec tools are not individually allowed.
    assert not _has_policy(config, "edit_file", "APPROVE")
    assert not _has_policy(config, "run_command", "APPROVE")


def test_thinking_level_applied_to_endpoint():
    config = build_agent_config(
        vertex_cfg(), "gemini-3.5-flash:high", agentic=False, cwd="/repo"
    )
    text_target = next(t for t in config.models if t.name == "gemini-3.5-flash")
    assert text_target.endpoint is not None
    assert text_target.endpoint.options is not None
    assert text_target.endpoint.options.thinking_level.value == "high"


def test_no_thinking_level_leaves_options_unset():
    config = build_agent_config(
        vertex_cfg(), "gemini-3.5-flash", agentic=False, cwd="/repo"
    )
    text_target = next(t for t in config.models if t.name == "gemini-3.5-flash")
    # No suffix -> no options object attached.
    assert text_target.endpoint.options is None


def test_bridge_error_is_exception():
    assert issubclass(BridgeError, Exception)


def test_extra_high_falls_back_to_high(capsys):
    # SDK 0.1.6 ThinkingLevel has no EXTRA_HIGH; maximum-thinking requests
    # must degrade to the highest available level, not to none.
    config = build_agent_config(
        vertex_cfg(), "gemini-3.5-flash:extra_high", agentic=False, cwd="/repo"
    )
    text_target = next(t for t in config.models if t.name == "gemini-3.5-flash")
    assert text_target.endpoint.options is not None
    assert text_target.endpoint.options.thinking_level.value == "high"
    assert "falling back to 'high'" in capsys.readouterr().err


async def test_run_prompt_wraps_construction_errors(monkeypatch):
    import agy_acp.sdk_runner as sdk_runner

    def boom(*args, **kwargs):
        raise RuntimeError("bad config shape")

    monkeypatch.setattr(sdk_runner, "build_agent_config", boom)
    with pytest.raises(BridgeError, match="bad config shape"):
        async for _ in sdk_runner.run_prompt(
            api_cfg(), "gemini-3.5-flash", agentic=False, cwd="/repo", prompt="hi"
        ):
            pass
