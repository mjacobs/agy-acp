"""Bridge configuration from environment variables."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Mapping

DEFAULT_MODELS: tuple[str, ...] = ("gemini-3.5-flash", "gemini-3.1-pro-preview")
DEFAULT_LOCATION = "global"
# Generous default bound on a whole prompt, matching review workloads
# (roborev's own agy invocation uses a 30-minute print-timeout). Set
# AGY_ACP_TIMEOUT_SECONDS=0 to disable the bound entirely.
DEFAULT_TIMEOUT_SECONDS = 1800


class ConfigError(Exception):
    """Invalid or missing bridge configuration."""


@dataclass(frozen=True)
class BridgeConfig:
    api_key: str | None
    vertex: bool
    project: str | None
    location: str
    models: tuple[str, ...]
    # Whole-prompt timeout in seconds; 0 means no bound.
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "BridgeConfig":
        api_key = env.get("GEMINI_API_KEY") or None
        vertex = env.get("AGY_ACP_VERTEX", "").strip().lower() not in (
            "",
            "0",
            "false",
        )
        project = env.get("AGY_ACP_PROJECT") or None
        location = env.get("AGY_ACP_LOCATION") or DEFAULT_LOCATION

        models_raw = env.get("AGY_ACP_MODELS", "")
        if models_raw.strip():
            models = tuple(m.strip() for m in models_raw.split(",") if m.strip())
        else:
            models = DEFAULT_MODELS

        timeout_raw = env.get("AGY_ACP_TIMEOUT_SECONDS", "")
        if timeout_raw.strip():
            try:
                timeout_seconds = int(timeout_raw.strip())
            except ValueError as exc:
                raise ConfigError(
                    "AGY_ACP_TIMEOUT_SECONDS must be an integer number of "
                    f"seconds (0 disables), got {timeout_raw!r}"
                ) from exc
            if timeout_seconds < 0:
                raise ConfigError(
                    "AGY_ACP_TIMEOUT_SECONDS must be >= 0 (0 disables the "
                    "bound)"
                )
        else:
            timeout_seconds = DEFAULT_TIMEOUT_SECONDS

        if vertex and not project:
            raise ConfigError(
                "AGY_ACP_VERTEX is set but AGY_ACP_PROJECT is missing"
            )
        if not vertex and not api_key:
            raise ConfigError(
                "no auth configured: set GEMINI_API_KEY, or AGY_ACP_VERTEX=1 "
                "with AGY_ACP_PROJECT (uses Application Default Credentials)"
            )
        if vertex and api_key:
            # Both are set but the SDK branch uses Vertex (sdk_runner) and
            # silently ignores the API key. Make the precedence visible.
            print(
                "agy-acp: both GEMINI_API_KEY and AGY_ACP_VERTEX are set; "
                "using Vertex AI (GEMINI_API_KEY ignored)",
                file=sys.stderr,
            )

        return cls(
            api_key=api_key,
            vertex=vertex,
            project=project,
            location=location,
            models=models,
            timeout_seconds=timeout_seconds,
        )
