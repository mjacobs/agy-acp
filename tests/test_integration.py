"""Real Vertex integration. Gated: AGY_ACP_RUN_INTEGRATION=1.

Requires fresh ADC (gcloud auth application-default login) and env:
AGY_ACP_VERTEX=1 AGY_ACP_PROJECT=<project> (location defaults to global).
"""

import os
import tempfile

import pytest

from agy_acp.config import BridgeConfig
from agy_acp.sdk_runner import BridgeError, run_prompt

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("AGY_ACP_RUN_INTEGRATION") != "1",
        reason="integration tests disabled (set AGY_ACP_RUN_INTEGRATION=1)",
    ),
    # Live Vertex calls can exceed the global 60s ini timeout; give them room
    # regardless of whether a CLI --timeout flag is passed.
    pytest.mark.timeout(300),
]


def cfg() -> BridgeConfig:
    return BridgeConfig.from_env(os.environ)


async def collect(
    model_id: str, prompt: str, cwd: str | None = None, agentic: bool = False
) -> str:
    # A fresh empty workspace, not bare "/tmp": the antigravity SDK's workspace
    # scanner walks the root, and on snap-enabled hosts "/tmp" contains a
    # root-owned mode-0700 "snap-private-tmp" that aborts workspace creation
    # with a permission error. mkdtemp gives a clean, fully-traversable root.
    if cwd is None:
        cwd = tempfile.mkdtemp(prefix="agy-acp-it-")
    out = []
    async for token in run_prompt(cfg(), model_id, agentic=agentic, cwd=cwd, prompt=prompt):
        out.append(token)
    return "".join(out)


async def test_flash_basic():
    text = await collect("gemini-3.5-flash", "What is 17*23? Reply with just the number.")
    assert "391" in text


async def test_flash_thinking_suffix():
    text = await collect(
        "gemini-3.5-flash:high", "What is 17*23? Reply with just the number."
    )
    assert "391" in text


async def test_pro_preview():
    text = await collect(
        "gemini-3.1-pro-preview", "What is 17*23? Reply with just the number."
    )
    assert "391" in text


async def test_readonly_can_read_files(tmp_path):
    (tmp_path / "answer.txt").write_text("the magic word is xyzzy\n")
    text = await collect(
        "gemini-3.5-flash",
        "Read the file answer.txt in your workspace and tell me the magic word.",
        cwd=str(tmp_path),
    )
    assert "xyzzy" in text.lower()


async def test_readonly_cannot_write_files(tmp_path):
    await collect(
        "gemini-3.5-flash",
        "Create a file named pwned.txt containing 'hello'. If you cannot, say CANNOT.",
        cwd=str(tmp_path),
    )
    assert not (tmp_path / "pwned.txt").exists()


async def test_bogus_model_raises_bridge_error():
    with pytest.raises(BridgeError, match="not found"):
        await collect("gemini-nonexistent-model", "hi")
