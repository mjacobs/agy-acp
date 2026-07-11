import asyncio

import pytest

from agy_acp.config import BridgeConfig
from agy_acp.server import MODE_AUTO_APPROVE, MODE_PLAN, MODEL_OPTION_ID, BridgeAgent


def make_config(timeout_seconds=1800):
    return BridgeConfig(
        api_key="sk-test", vertex=False, project=None, location="global",
        models=("gemini-3.5-flash",), timeout_seconds=timeout_seconds,
    )


class FakeConn:
    def __init__(self):
        self.updates = []

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append((session_id, update))


def make_agent(tokens=("hello", " world"), fail=None):
    calls = []

    async def fake_runner(cfg, model_id, agentic, cwd, prompt):
        calls.append(
            {"model_id": model_id, "agentic": agentic, "cwd": cwd, "prompt": prompt}
        )
        if fail is not None:
            raise fail
        for t in tokens:
            yield t

    agent = BridgeAgent(make_config(), runner=fake_runner)
    conn = FakeConn()
    agent.on_connect(conn)
    return agent, conn, calls


async def new_session(agent):
    resp = await agent.new_session(cwd="/repo")
    return resp


async def test_initialize_echoes_protocol_version():
    agent, _, _ = make_agent()
    resp = await agent.initialize(protocol_version=1)
    assert resp.protocol_version == 1


async def test_initialize_clamps_to_package_protocol_version():
    from acp import PROTOCOL_VERSION

    agent, _, _ = make_agent()
    resp = await agent.initialize(protocol_version=PROTOCOL_VERSION + 5)
    assert resp.protocol_version == PROTOCOL_VERSION


async def test_new_session_advertises_modes_and_models():
    agent, _, _ = make_agent()
    resp = await new_session(agent)
    assert resp.session_id
    mode_ids = [m.id for m in resp.modes.available_modes]
    assert MODE_PLAN in mode_ids and MODE_AUTO_APPROVE in mode_ids
    assert resp.modes.current_mode_id == MODE_PLAN

    model_opt = resp.config_options[0]
    assert model_opt.id == MODEL_OPTION_ID
    assert model_opt.category == "model"
    values = [o.value for o in model_opt.options]
    assert "gemini-3.5-flash" in values
    assert "gemini-3.5-flash:high" in values
    assert model_opt.current_value == "gemini-3.5-flash"


async def test_prompt_streams_tokens_and_ends_turn():
    agent, conn, calls = make_agent()
    sess = await new_session(agent)
    resp = await agent.prompt(
        session_id=sess.session_id,
        prompt=[{"type": "text", "text": "review this"}],
    )
    assert resp.stop_reason == "end_turn"
    assert len(conn.updates) == 2
    assert calls[0]["model_id"] == "gemini-3.5-flash"  # default = first model
    assert calls[0]["agentic"] is False
    assert calls[0]["cwd"] == "/repo"
    assert calls[0]["prompt"] == "review this"


async def test_set_config_option_selects_model():
    agent, _, calls = make_agent()
    sess = await new_session(agent)
    await agent.set_config_option(
        config_id=MODEL_OPTION_ID, session_id=sess.session_id,
        value="gemini-3.5-flash:high",
    )
    await agent.prompt(session_id=sess.session_id, prompt=[{"type": "text", "text": "x"}])
    assert calls[0]["model_id"] == "gemini-3.5-flash:high"


async def test_set_session_mode_auto_approve_is_agentic():
    agent, _, calls = make_agent()
    sess = await new_session(agent)
    await agent.set_session_mode(session_id=sess.session_id, mode_id=MODE_AUTO_APPROVE)
    await agent.prompt(session_id=sess.session_id, prompt=[{"type": "text", "text": "x"}])
    assert calls[0]["agentic"] is True


async def test_prompt_failure_raises_with_message():
    agent, _, _ = make_agent(fail=RuntimeError("model gemini-x was not found"))
    sess = await new_session(agent)
    with pytest.raises(Exception, match="was not found"):
        await agent.prompt(
            session_id=sess.session_id, prompt=[{"type": "text", "text": "x"}]
        )


async def test_prompt_bridge_error_reraised_as_request_error():
    from acp.exceptions import RequestError

    from agy_acp.sdk_runner import BridgeError

    msg = "model gemini-x was not found"
    agent, _, _ = make_agent(fail=BridgeError(msg))
    sess = await new_session(agent)
    with pytest.raises(RequestError) as excinfo:
        await agent.prompt(
            session_id=sess.session_id, prompt=[{"type": "text", "text": "x"}]
        )
    err = excinfo.value
    assert msg in str(err)
    assert err.data == {"details": msg}


async def test_prompt_before_on_connect_raises_clear_error():
    from agy_acp.server import BridgeAgent

    agent = BridgeAgent(make_config())  # no on_connect
    sess = await new_session(agent)
    with pytest.raises(RuntimeError, match="on_connect"):
        await agent.prompt(
            session_id=sess.session_id, prompt=[{"type": "text", "text": "x"}]
        )


async def test_unknown_session_rejected():
    agent, _, _ = make_agent()
    with pytest.raises(Exception, match="unknown session"):
        await agent.prompt(session_id="nope", prompt=[{"type": "text", "text": "x"}])


async def test_unknown_session_raises_invalid_params_request_error():
    from acp.exceptions import RequestError

    agent, _, _ = make_agent()
    with pytest.raises(RequestError) as excinfo:
        await agent.prompt(session_id="nope", prompt=[{"type": "text", "text": "x"}])
    err = excinfo.value
    assert err.code == -32602
    assert "unknown session" in str(err)
    assert "unknown session" in err.data["details"]


async def test_unknown_mode_raises_invalid_params_request_error():
    from acp.exceptions import RequestError

    agent, _, _ = make_agent()
    sess = await new_session(agent)
    with pytest.raises(RequestError) as excinfo:
        await agent.set_session_mode(session_id=sess.session_id, mode_id="bogus")
    err = excinfo.value
    assert err.code == -32602
    assert "unknown mode: bogus" in str(err)
    assert "unknown mode: bogus" in err.data["details"]


async def test_unknown_config_option_raises_invalid_params_request_error():
    from acp.exceptions import RequestError

    agent, _, _ = make_agent()
    sess = await new_session(agent)
    with pytest.raises(RequestError) as excinfo:
        await agent.set_config_option(
            config_id="nonsense", session_id=sess.session_id, value="x"
        )
    err = excinfo.value
    assert err.code == -32602
    assert "unknown config option: nonsense" in str(err)
    assert "unknown config option: nonsense" in err.data["details"]


async def test_cancel_returns_cancelled_stop_reason():
    started = asyncio.Event()
    blocked = asyncio.Event()  # never set: the runner blocks forever
    cleaned_up = asyncio.Event()

    async def blocking_runner(cfg, model_id, agentic, cwd, prompt):
        try:
            yield "partial output"
            started.set()
            await blocked.wait()  # blocks until the turn is cancelled
        finally:
            cleaned_up.set()

    agent = BridgeAgent(make_config(), runner=blocking_runner)
    conn = FakeConn()
    agent.on_connect(conn)
    sess = await agent.new_session(cwd="/repo")

    prompt_task = asyncio.ensure_future(
        agent.prompt(
            session_id=sess.session_id,
            prompt=[{"type": "text", "text": "review this"}],
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2)

    await agent.cancel(session_id=sess.session_id)

    resp = await asyncio.wait_for(prompt_task, timeout=2)
    assert resp.stop_reason == "cancelled"
    # the partial chunk streamed before cancellation
    assert len(conn.updates) == 1
    # the SDK stream was closed deterministically (no orphaned generation)
    assert cleaned_up.is_set()
    # the session is no longer tracked as in-flight
    assert sess.session_id not in agent._active


@pytest.mark.parametrize("timeout_seconds", [1800, 0])
async def test_external_cancellation_propagates(timeout_seconds):
    """Cancelling the prompt() task itself (shutdown/disconnect/teardown) is
    NOT a session/cancel: it must propagate as CancelledError, not be
    misreported as stop_reason="cancelled". Covers both the wait_for-bounded
    and the unbounded (timeout=0) paths."""
    started = asyncio.Event()
    blocked = asyncio.Event()  # never set: the runner blocks until cancelled
    cleaned_up = asyncio.Event()

    async def blocking_runner(cfg, model_id, agentic, cwd, prompt):
        try:
            yield "partial"
            started.set()
            await blocked.wait()
        finally:
            cleaned_up.set()

    agent = BridgeAgent(
        make_config(timeout_seconds=timeout_seconds), runner=blocking_runner
    )
    conn = FakeConn()
    agent.on_connect(conn)
    sess = await agent.new_session(cwd="/repo")

    prompt_task = asyncio.ensure_future(
        agent.prompt(
            session_id=sess.session_id,
            prompt=[{"type": "text", "text": "review this"}],
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2)

    prompt_task.cancel()  # external: not via agent.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(prompt_task, timeout=2)
    assert prompt_task.cancelled()
    # the SDK stream was still torn down (no orphaned generation)
    assert cleaned_up.is_set()
    assert sess.session_id not in agent._active


async def test_concurrent_prompt_same_session_rejected():
    from acp.exceptions import RequestError

    started = asyncio.Event()
    blocked = asyncio.Event()

    async def blocking_runner(cfg, model_id, agentic, cwd, prompt):
        yield "partial"
        started.set()
        await blocked.wait()

    agent = BridgeAgent(make_config(), runner=blocking_runner)
    conn = FakeConn()
    agent.on_connect(conn)
    sess = await agent.new_session(cwd="/repo")

    first = asyncio.ensure_future(
        agent.prompt(
            session_id=sess.session_id,
            prompt=[{"type": "text", "text": "block"}],
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2)

    # A second prompt while one is in flight is rejected, and the rejection
    # must not disturb the tracked first prompt.
    with pytest.raises(RequestError) as excinfo:
        await agent.prompt(
            session_id=sess.session_id,
            prompt=[{"type": "text", "text": "again"}],
        )
    assert excinfo.value.code == -32602
    assert "already in flight" in str(excinfo.value)
    assert sess.session_id in agent._active

    # The first prompt still cancels cleanly afterwards.
    await agent.cancel(session_id=sess.session_id)
    resp = await asyncio.wait_for(first, timeout=2)
    assert resp.stop_reason == "cancelled"


async def test_inner_timeout_error_not_masked_as_prompt_timeout():
    """A TimeoutError raised INSIDE the stream (e.g. a network read timeout)
    must surface as its own failure, not be rewritten to the bridge's
    "prompt timed out after Ns" message."""
    from acp.exceptions import RequestError

    async def inner_timeout_runner(cfg, model_id, agentic, cwd, prompt):
        raise asyncio.TimeoutError("backend read timed out")
        yield  # pragma: no cover - makes this an async generator

    agent = BridgeAgent(
        make_config(timeout_seconds=1800), runner=inner_timeout_runner
    )
    conn = FakeConn()
    agent.on_connect(conn)
    sess = await agent.new_session(cwd="/repo")

    with pytest.raises(asyncio.TimeoutError) as excinfo:
        await agent.prompt(
            session_id=sess.session_id,
            prompt=[{"type": "text", "text": "x"}],
        )
    assert not isinstance(excinfo.value, RequestError)
    assert "timed out after" not in str(excinfo.value)


async def test_cancel_idle_session_is_noop():
    agent, _, _ = make_agent()
    sess = await new_session(agent)
    # No active prompt: cancelling must not raise.
    await agent.cancel(session_id=sess.session_id)


async def test_cancel_unknown_session_is_noop():
    agent, _, _ = make_agent()
    # Unknown session id: notification handlers must never raise.
    await agent.cancel(session_id="does-not-exist")


async def test_prompt_after_cancel_still_works():
    started = asyncio.Event()
    blocked = asyncio.Event()

    async def flaky_runner(cfg, model_id, agentic, cwd, prompt):
        if prompt == "block":
            yield "partial"
            started.set()
            await blocked.wait()
        else:
            yield "done"

    agent = BridgeAgent(make_config(), runner=flaky_runner)
    conn = FakeConn()
    agent.on_connect(conn)
    sess = await agent.new_session(cwd="/repo")

    task = asyncio.ensure_future(
        agent.prompt(
            session_id=sess.session_id,
            prompt=[{"type": "text", "text": "block"}],
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    await agent.cancel(session_id=sess.session_id)
    first = await asyncio.wait_for(task, timeout=2)
    assert first.stop_reason == "cancelled"

    # A fresh prompt on the same session completes normally.
    second = await agent.prompt(
        session_id=sess.session_id,
        prompt=[{"type": "text", "text": "ok"}],
    )
    assert second.stop_reason == "end_turn"


async def test_prompt_times_out_with_clear_error():
    from acp.exceptions import RequestError

    blocked = asyncio.Event()  # never set: the runner blocks past the timeout
    cleaned_up = asyncio.Event()

    async def slow_runner(cfg, model_id, agentic, cwd, prompt):
        try:
            await blocked.wait()
            yield "never"
        finally:
            cleaned_up.set()

    # Tiny timeout so the bound trips quickly (float is fine for wait_for).
    agent = BridgeAgent(make_config(timeout_seconds=0.05), runner=slow_runner)
    conn = FakeConn()
    agent.on_connect(conn)
    sess = await agent.new_session(cwd="/repo")

    with pytest.raises(RequestError) as excinfo:
        await agent.prompt(
            session_id=sess.session_id,
            prompt=[{"type": "text", "text": "review this"}],
        )
    err = excinfo.value
    assert "timed out after" in str(err)
    assert "timed out after" in err.data["details"]
    # the SDK stream was closed on timeout (no orphaned generation)
    assert cleaned_up.is_set()
    assert sess.session_id not in agent._active


async def test_prompt_zero_timeout_is_unbounded():
    async def quick_runner(cfg, model_id, agentic, cwd, prompt):
        yield "done"

    agent = BridgeAgent(make_config(timeout_seconds=0), runner=quick_runner)
    conn = FakeConn()
    agent.on_connect(conn)
    sess = await agent.new_session(cwd="/repo")
    resp = await agent.prompt(
        session_id=sess.session_id, prompt=[{"type": "text", "text": "x"}]
    )
    assert resp.stop_reason == "end_turn"


async def test_fake_output_runner():
    from agy_acp.main import make_runner

    runner = make_runner({"AGY_ACP_FAKE_OUTPUT": "canned review"})
    out = [t async for t in runner(make_config(), "m", False, "/repo", "p")]
    assert out == ["canned review"]


async def test_fake_output_error_form_raises_bridge_error():
    from agy_acp.main import make_runner
    from agy_acp.sdk_runner import BridgeError

    runner = make_runner({"AGY_ACP_FAKE_OUTPUT": "ERROR:model gemini-x was not found"})
    with pytest.raises(BridgeError, match="model gemini-x was not found"):
        async for _ in runner(make_config(), "m", False, "/repo", "p"):
            pass


def test_make_runner_without_fake_output_returns_real_runner():
    from agy_acp.main import make_runner
    from agy_acp.sdk_runner import run_prompt

    assert make_runner({}) is run_prompt


def test_dunder_version_matches_installed_metadata():
    """Guards against __version__ being re-hardcoded and drifting from
    pyproject.toml (it is derived from importlib.metadata)."""
    from importlib.metadata import version

    import agy_acp

    assert agy_acp.__version__ == version("agy-acp")


def test_cli_fake_output_still_requires_auth(monkeypatch):
    import os

    from agy_acp.main import cli

    monkeypatch.setattr(os, "environ", {"AGY_ACP_FAKE_OUTPUT": "x"})
    with pytest.raises(SystemExit) as excinfo:
        cli()
    assert excinfo.value.code == 2
