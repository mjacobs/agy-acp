"""The only module that imports google.antigravity.

Maps bridge/session state onto one SDK Agent.chat() call. Iterating the
ChatResponse yields conversational text tokens only; model reasoning
stays on the separate response.thoughts stream and is never forwarded
(this is what prevents thinking-bleed in review output).
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from typing import AsyncIterator

from google.antigravity import (
    Agent,
    BuiltinTools,
    CapabilitiesConfig,
    GeminiModelOptions,
    LocalAgentConfig,
    ThinkingLevel,
)
from google.antigravity.hooks import policy

from agy_acp.config import BridgeConfig
from agy_acp.models import parse_model_id

_ADC_MARKERS = ("invalid_rapt", "invalid_grant")
_ADC_HINT = (
    " (hint: refresh Application Default Credentials with "
    "`gcloud auth application-default login`)"
)

# Read-only policy set for plan mode: deny everything, then allow the SDK's
# canonical read-only tools back. Using BuiltinTools.read_only() (rather than a
# hand-picked subset) keeps this aligned with the SDK's own definition of
# "read-only" and, crucially, re-allows `finish` so a plan-mode turn can still
# terminate cleanly. All write/exec tools (create_file, edit_file, run_command)
# remain denied.
_READONLY_POLICIES = [policy.deny("*")] + [
    policy.allow(tool.value) for tool in BuiltinTools.read_only()
]


class BridgeError(Exception):
    """SDK-level failure, message safe to surface over ACP."""


def add_remediation_hint(message: str) -> str:
    if any(marker in message for marker in _ADC_MARKERS):
        return message + _ADC_HINT
    return message


def build_agent_config(
    cfg: BridgeConfig, model_id: str, agentic: bool, cwd: str
) -> LocalAgentConfig:
    model_name, thinking = parse_model_id(model_id)

    kwargs: dict = {
        "model": model_name,
        "workspaces": [cwd],
    }
    if cfg.vertex:
        kwargs["vertex"] = True
        kwargs["project"] = cfg.project
        kwargs["location"] = cfg.location
    else:
        kwargs["api_key"] = cfg.api_key

    if agentic:
        kwargs["capabilities"] = CapabilitiesConfig()
        kwargs["policies"] = [policy.allow_all()]
    else:
        kwargs["policies"] = list(_READONLY_POLICIES)

    config = LocalAgentConfig(**kwargs)

    if thinking is not None:
        _apply_thinking_level(config, thinking)

    return config


def _apply_thinking_level(config: LocalAgentConfig, thinking: str) -> None:
    """Set GeminiModelOptions.thinking_level on the resolved model targets.

    LocalAgentConfig normalizes the top-level ``model`` shorthand into
    ``config.models`` (a list of ModelTarget) at construction time, each with an
    endpoint (GeminiAPIEndpoint or VertexEndpoint) that carries an ``options``
    field. We patch the thinking level onto those endpoints after construction.
    A level unknown to the SDK's ThinkingLevel enum (e.g. ``extra_high`` on SDK
    0.1.6) falls back to HIGH: a user asking for maximum thinking must get the
    highest available, not none. If the SDK's internal shape changes (alpha),
    degrade gracefully: warn on stderr and run without thinking rather than
    failing a review.
    """
    try:
        try:
            # Attempt the requested level first: forward-compatible with SDK
            # versions that add new levels (e.g. EXTRA_HIGH).
            level = ThinkingLevel(thinking)
        except ValueError:
            level = ThinkingLevel.HIGH
            print(
                f"agy-acp: thinking level {thinking!r} not supported by SDK; "
                "falling back to 'high'",
                file=sys.stderr,
            )
        options = GeminiModelOptions(thinking_level=level)
        targets = config.models or []
        applied = False
        for target in targets:
            if target.endpoint is not None:
                target.endpoint.options = options
                applied = True
        if not applied:
            print(
                f"agy-acp: thinking level {thinking!r} requested but the SDK "
                "resolved no model endpoints; running without it",
                file=sys.stderr,
            )
    except Exception as exc:  # alpha SDK: never fail a review over thinking
        print(
            f"agy-acp: could not apply thinking level {thinking!r}: {exc}; "
            "running without it",
            file=sys.stderr,
        )


async def run_prompt(
    cfg: BridgeConfig, model_id: str, agentic: bool, cwd: str, prompt: str
) -> AsyncIterator[str]:
    try:
        config = build_agent_config(cfg, model_id, agentic, cwd)
        async with Agent(config) as agent:
            response = await agent.chat(prompt)
            try:
                async for token in response:
                    yield token
            except (asyncio.CancelledError, GeneratorExit):
                # Bridge-level cancel or timeout: abort the active SDK turn so
                # the backend stops generating instead of orphaning the stream.
                # ChatResponse.cancel() is a safe no-op if already done.
                with contextlib.suppress(Exception):
                    await response.cancel()
                raise
    except BridgeError:
        raise
    except Exception as exc:
        raise BridgeError(add_remediation_hint(str(exc))) from exc
