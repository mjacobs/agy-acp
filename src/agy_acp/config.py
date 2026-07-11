"""Bridge configuration from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

DEFAULT_MODELS: tuple[str, ...] = ("gemini-3.5-flash", "gemini-3.1-pro-preview")
DEFAULT_LOCATION = "global"


class ConfigError(Exception):
    """Invalid or missing bridge configuration."""


@dataclass(frozen=True)
class BridgeConfig:
    api_key: str | None
    vertex: bool
    project: str | None
    location: str
    models: tuple[str, ...]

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

        if vertex and not project:
            raise ConfigError(
                "AGY_ACP_VERTEX is set but AGY_ACP_PROJECT is missing"
            )
        if not vertex and not api_key:
            raise ConfigError(
                "no auth configured: set GEMINI_API_KEY, or AGY_ACP_VERTEX=1 "
                "with AGY_ACP_PROJECT (uses Application Default Credentials)"
            )

        return cls(
            api_key=api_key,
            vertex=vertex,
            project=project,
            location=location,
            models=models,
        )
