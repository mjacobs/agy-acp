"""BridgeAgent: the ACP server surface.

Implements exactly the subset roborev's acp_agent.go exercises:
initialize, session/new, session/set_mode, session/set_config_option,
session/prompt. One SDK chat call per prompt.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from acp import (
    PROTOCOL_VERSION,
    Agent,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    text_block,
    update_agent_message,
)
from acp.exceptions import RequestError
from acp.schema import (
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionMode,
    SessionModeState,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
)

from agy_acp.config import BridgeConfig
from agy_acp.models import expand_model_options
from agy_acp.sdk_runner import BridgeError, run_prompt

MODE_PLAN = "plan"
MODE_AUTO_APPROVE = "auto-approve"
MODEL_OPTION_ID = "model"


def _invalid_params(message: str) -> RequestError:
    """Build an ``invalid_params`` (-32602) error carrying a readable message.

    acp's connection.py wraps an uncaught exception (e.g. a bare ``ValueError``)
    into a generic "Internal error" and only tucks ``str(exc)`` under
    ``data.details``. Constructing the RequestError ourselves — with the real
    text as the JSON-RPC ``message`` and mirrored in ``data.details`` — matches
    the prompt-path pattern so clients read the actual reason.
    """
    return RequestError(-32602, message, {"details": message})


@dataclass
class _Session:
    cwd: str
    mode: str = MODE_PLAN
    model_id: str = ""


class BridgeAgent(Agent):
    def __init__(self, config: BridgeConfig, runner=run_prompt) -> None:
        self._config = config
        self._runner = runner
        self._sessions: dict[str, _Session] = {}
        # In-flight prompt consumption task per session, so a concurrent
        # session/cancel notification can interrupt it. acp dispatches each
        # request as an independent asyncio task, so a cancel CAN arrive
        # while prompt() is streaming.
        self._active: dict[str, asyncio.Task] = {}
        self._conn = None

    def on_connect(self, conn) -> None:
        self._conn = conn

    async def initialize(
        self, protocol_version: int, **kwargs: Any
    ) -> InitializeResponse:
        # Never advertise a version newer than this build actually speaks:
        # clamp the client's requested version down to the acp package's own
        # PROTOCOL_VERSION.
        return InitializeResponse(
            protocol_version=min(protocol_version, PROTOCOL_VERSION)
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        session_id = uuid4().hex
        default_model = self._config.models[0]
        self._sessions[session_id] = _Session(cwd=cwd, model_id=default_model)

        modes = SessionModeState(
            current_mode_id=MODE_PLAN,
            available_modes=[
                SessionMode(id=MODE_PLAN, name="Plan (read-only)"),
                SessionMode(id=MODE_AUTO_APPROVE, name="Auto-approve (agentic)"),
            ],
        )
        model_option = self._model_option(default_model)
        return NewSessionResponse(
            session_id=session_id, modes=modes, config_options=[model_option]
        )

    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> SetSessionModeResponse:
        session = self._require_session(session_id)
        if mode_id not in (MODE_PLAN, MODE_AUTO_APPROVE):
            raise _invalid_params(f"unknown mode: {mode_id}")
        session.mode = mode_id
        return SetSessionModeResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        session = self._require_session(session_id)
        if config_id != MODEL_OPTION_ID:
            raise _invalid_params(f"unknown config option: {config_id}")
        session.model_id = str(value)
        return SetSessionConfigOptionResponse(
            config_options=[self._model_option(session.model_id)]
        )

    async def prompt(
        self, session_id: str, prompt: list, **kwargs: Any
    ) -> PromptResponse:
        if self._conn is None:
            raise RuntimeError(
                "prompt() called before on_connect(); no ACP connection bound"
            )
        session = self._require_session(session_id)
        text = _prompt_text(prompt)
        agentic = session.mode == MODE_AUTO_APPROVE

        # The SDK stream runs in its own task so session/cancel can interrupt
        # it. Keep a handle to the underlying async generator to close it
        # deterministically (GC-based aclose is non-deterministic and could
        # orphan the SDK's backend generation).
        stream = self._runner(
            self._config, session.model_id, agentic, session.cwd, text
        )

        async def _consume() -> None:
            async for token in stream:
                await self._conn.session_update(
                    session_id=session_id,
                    update=update_agent_message(text_block(token)),
                )

        task = asyncio.ensure_future(_consume())
        self._active[session_id] = task
        timeout = self._config.timeout_seconds
        try:
            if timeout and timeout > 0:
                # Bound the whole prompt (streaming loop included). On expiry
                # wait_for cancels `task`, which unwinds the runner's cleanup.
                await asyncio.wait_for(task, timeout)
            else:
                await task
        except asyncio.TimeoutError as exc:
            message = f"prompt timed out after {timeout}s"
            raise RequestError(
                -32603, message, {"details": message}
            ) from exc
        except asyncio.CancelledError:
            # A session/cancel cancels this inner task (not the prompt request
            # itself), so we return a normal PromptResponse with
            # stop_reason="cancelled" rather than erroring. Guard on
            # task.cancelled() so an outer cancellation (e.g. shutdown) that
            # merely propagates through `await task` is re-raised, not masked.
            if task.cancelled():
                return PromptResponse(stop_reason="cancelled")
            raise
        except BridgeError as exc:
            # acp's connection.py wraps an uncaught exception into a generic
            # "Internal error" and only tucks str(exc) under data.details. Raise
            # a RequestError ourselves so the real SDK message lands in the
            # JSON-RPC error's message (and data.details) where clients read it.
            message = str(exc)
            raise RequestError(
                -32603, message, {"details": message}
            ) from exc
        finally:
            if self._active.get(session_id) is task:
                del self._active[session_id]
            # Safe no-op once the stream is exhausted; on cancel it throws
            # GeneratorExit into the suspended runner so its `async with
            # Agent(...)` cleanup (and ChatResponse.cancel()) runs.
            await stream.aclose()
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        # session/cancel is a fire-and-forget notification. Cancelling an idle
        # or unknown session is a safe no-op (no active task tracked).
        task = self._active.get(session_id)
        if task is not None and not task.done():
            task.cancel()

    def _model_option(self, current_value: str) -> SessionConfigOptionSelect:
        return SessionConfigOptionSelect(
            id=MODEL_OPTION_ID,
            name="Model",
            type="select",
            category="model",
            current_value=current_value,
            options=[
                SessionConfigSelectOption(value=v, name=v)
                for v in expand_model_options(self._config.models)
            ],
        )

    def _require_session(self, session_id: str) -> _Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise _invalid_params(f"unknown session: {session_id}")
        return session


def _prompt_text(prompt: list) -> str:
    parts = []
    for block in prompt:
        if isinstance(block, dict):
            text = block.get("text", "")
        else:
            text = getattr(block, "text", "")
        if text:
            parts.append(text)
    return "\n".join(parts)
