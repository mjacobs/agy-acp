"""Model-ID grammar: NAME or NAME:LEVEL (thinking suffix)."""

from __future__ import annotations

from typing import Sequence

THINKING_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high", "extra_high")


def parse_model_id(model_id: str) -> tuple[str, str | None]:
    """Split a model ID into (base_name, thinking_level).

    Only known thinking levels are treated as suffixes; anything else
    stays part of the model name.
    """
    base, sep, suffix = model_id.rpartition(":")
    if sep and suffix in THINKING_LEVELS:
        return base, suffix
    return model_id, None


def expand_model_options(models: Sequence[str]) -> list[str]:
    """Advertised option values: each base model plus all :level variants.

    roborev validates its configured model by exact membership in this
    list, so every ID a user may configure must appear here.
    """
    seen: dict[str, None] = {}
    for name in models:
        seen.setdefault(name)
        for level in THINKING_LEVELS:
            seen.setdefault(f"{name}:{level}")
    return list(seen)
