"""Console entry point: run the ACP stdio server."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Mapping

from acp import run_agent

from agy_acp.config import BridgeConfig, ConfigError
from agy_acp.sdk_runner import run_prompt
from agy_acp.server import BridgeAgent


def make_runner(env: Mapping[str, str]):
    """Real SDK runner, or a canned-output fake when AGY_ACP_FAKE_OUTPUT is set.

    The fake keeps contract tests offline and lets users smoke-test their
    roborev [acp] wiring without burning API calls.
    """
    fake = env.get("AGY_ACP_FAKE_OUTPUT")
    if fake is None:
        return run_prompt

    async def fake_runner(cfg, model_id, agentic, cwd, prompt):
        yield fake

    return fake_runner


def cli() -> None:
    try:
        config = BridgeConfig.from_env(os.environ)
    except ConfigError as exc:
        print(f"agy-acp: {exc}", file=sys.stderr)
        raise SystemExit(2)

    agent = BridgeAgent(config, runner=make_runner(os.environ))
    asyncio.run(run_agent(agent))


if __name__ == "__main__":
    cli()
