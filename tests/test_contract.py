"""Replay the exact JSON-RPC sequence roborev's acp_agent.go sends.

Sequence (from acp-go-sdk client usage in roborev):
  initialize -> session/new -> session/set_mode -> session/set_config_option
  -> session/prompt
Offline: AGY_ACP_FAKE_OUTPUT short-circuits the SDK.
"""

import asyncio
import json
import os
import sys

import pytest

ENV = {
    **os.environ,
    "GEMINI_API_KEY": "fake-key-for-contract-test",
    "AGY_ACP_FAKE_OUTPUT": "LGTM. verdict: pass",
}


async def rpc(proc, id_, method, params):
    msg = {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}
    proc.stdin.write((json.dumps(msg) + "\n").encode())
    await proc.stdin.drain()


async def read_until_id(proc, id_, notifications):
    while True:
        line = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
        assert line, "agent closed stdout unexpectedly"
        msg = json.loads(line)
        if msg.get("id") == id_:
            return msg
        notifications.append(msg)


async def test_roborev_sequence():
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "agy_acp.main",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env=ENV,
    )
    notifications = []
    try:
        # 1. initialize — mirrors roborev's InitializeRequest
        await rpc(proc, 0, "initialize", {
            "protocolVersion": 1,
            "clientInfo": {"name": "roborev", "version": "test"},
            "clientCapabilities": {
                "fs": {"readTextFile": True, "writeTextFile": True},
                "terminal": True,
            },
        })
        init = await read_until_id(proc, 0, notifications)
        assert init["result"]["protocolVersion"] == 1

        # 2. session/new
        await rpc(proc, 1, "session/new", {"cwd": "/tmp", "mcpServers": []})
        new = await read_until_id(proc, 1, notifications)
        session_id = new["result"]["sessionId"]
        modes = new["result"]["modes"]
        assert modes["currentModeId"] == "plan"
        available = [m["id"] for m in modes["availableModes"]]
        assert "plan" in available and "auto-approve" in available

        # config option: category "model", exact-membership values
        opts = new["result"]["configOptions"]
        model_opt = next(o for o in opts if o.get("category") == "model")
        values = [o["value"] for o in model_opt["options"]]
        assert "gemini-3.5-flash" in values
        assert "gemini-3.5-flash:high" in values

        # 3. session/set_mode (roborev: read-only default "plan")
        await rpc(proc, 2, "session/set_mode", {
            "sessionId": session_id, "modeId": "plan",
        })
        mode_resp = await read_until_id(proc, 2, notifications)
        assert "error" not in mode_resp

        # 4. session/set_config_option (roborev: SetSessionConfigOptionValueId)
        await rpc(proc, 3, "session/set_config_option", {
            "sessionId": session_id,
            "configId": model_opt["id"],
            "value": "gemini-3.5-flash",
        })
        cfg_resp = await read_until_id(proc, 3, notifications)
        assert "error" not in cfg_resp

        # 5. session/prompt
        await rpc(proc, 4, "session/prompt", {
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "Review the code changes."}],
        })
        prompt_resp = await read_until_id(proc, 4, notifications)
        assert prompt_resp["result"]["stopReason"] == "end_turn"

        # streamed output arrived as session/update notifications
        chunks = [
            n for n in notifications
            if n.get("method") == "session/update"
            and n["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
        ]
        assert chunks, f"no agent_message_chunk notifications, got: {notifications}"
        text = "".join(
            c["params"]["update"]["content"]["text"] for c in chunks
        )
        assert text == "LGTM. verdict: pass"
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            proc.kill()


async def test_unknown_model_value_still_accepted_at_prompt_time():
    """roborev validates membership client-side; the bridge accepts any
    set value and lets the SDK fail at prompt time — no double validation."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "agy_acp.main",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env=ENV,
    )
    notifications = []
    try:
        await rpc(proc, 0, "initialize", {"protocolVersion": 1})
        await read_until_id(proc, 0, notifications)
        await rpc(proc, 1, "session/new", {"cwd": "/tmp", "mcpServers": []})
        new = await read_until_id(proc, 1, notifications)
        session_id = new["result"]["sessionId"]
        await rpc(proc, 2, "session/set_config_option", {
            "sessionId": session_id, "configId": "model", "value": "anything",
        })
        resp = await read_until_id(proc, 2, notifications)
        assert "error" not in resp
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            proc.kill()
