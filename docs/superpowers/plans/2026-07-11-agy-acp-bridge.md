# agy-acp Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python ACP stdio server (`agy-acp`) wrapping the google-antigravity SDK, giving roborev model-selectable native Gemini reviews via its existing `[acp]` agent config.

**Architecture:** One process per review: roborev spawns `agy-acp`, drives ACP over stdio (initialize → session/new → set_mode → set_config_option → prompt), the bridge maps the session onto one `Agent.chat()` call against Vertex/Gemini API and streams text tokens back as agent-message-chunk updates. Model reasoning stays on the SDK's separate thoughts stream and is never forwarded.

**Tech Stack:** Python ≥3.10 (dev-pinned 3.13), uv/hatchling packaging, `google-antigravity==0.1.6` (exact pin), `agent-client-protocol==0.11.0` (exact pin), pytest + pytest-asyncio.

**Spec:** `docs/superpowers/specs/2026-07-11-agy-acp-bridge-design.md`

## Global Constraints

- Dependencies: exactly two runtime deps, both exact-pinned: `google-antigravity==0.1.6`, `agent-client-protocol==0.11.0`.
- Python: `requires-python = ">=3.10"`; develop/test on 3.13 (`uv python pin 3.13`) — the SDK's wheels are tested through 3.13 only.
- Modes advertised: `plan` (default, read-only) and `auto-approve` (agentic). These exact IDs — they are roborev's ACP defaults.
- Model config option: ACP select option with `id="model"`, `category="model"`; option values must exactly contain any model ID a user configures in roborev (`validateConfiguredModel` does exact membership).
- Model ID grammar: `NAME` or `NAME:LEVEL` where LEVEL ∈ `minimal|low|medium|high|extra_high`.
- Vertex location default: `global` (regional endpoints 404 for current Gemini models).
- `LocalAgentConfig` construction: top-level shorthand kwargs (`model=`, `vertex=`, `project=`, `location=`, `api_key=`) — never bare `models=[ModelTarget(...)]` alone (alpha bug: spurious GEMINI_API_KEY validation from the default image-model target).
- Never forward `response.thoughts`; iterate the response object directly (text tokens only).
- Env config surface: `GEMINI_API_KEY`, `AGY_ACP_VERTEX`, `AGY_ACP_PROJECT`, `AGY_ACP_LOCATION`, `AGY_ACP_MODELS`; test hook `AGY_ACP_FAKE_OUTPUT`; integration gate `AGY_ACP_RUN_INTEGRATION=1`.
- Commit trailer: `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`; NO `Claude-Session:` trailer.
- Integration tests hit the real Vertex project `test-project`, location `global` — run them generously today (expiring credit), gated off by default in CI.

## File Structure

```
agy-acp/
  pyproject.toml                 # packaging, deps, entry point, pytest config
  .python-version                # 3.13 (uv python pin)
  src/agy_acp/
    __init__.py                  # version string only
    config.py                    # BridgeConfig: env parsing + validation
    models.py                    # model-ID grammar: parse + advertised-option expansion
    sdk_runner.py                # the ONLY module importing google.antigravity
    server.py                    # BridgeAgent (acp.Agent impl), session state
    main.py                      # cli() entry point
  tests/
    test_config.py
    test_models.py
    test_server.py               # fake runner injected, no SDK, no network
    test_contract.py             # golden JSON-RPC replay of roborev's exact sequence
    test_integration.py          # env-gated, real Vertex
  README.md
```

---

### Task 1: Project scaffold + BridgeConfig

**Files:**
- Create: `pyproject.toml`
- Create: `.python-version`
- Create: `src/agy_acp/__init__.py`
- Create: `src/agy_acp/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing (first task)
- Produces: `BridgeConfig` frozen dataclass with fields `api_key: str | None`, `vertex: bool`, `project: str | None`, `location: str`, `models: tuple[str, ...]`; classmethod `BridgeConfig.from_env(env: Mapping[str, str]) -> BridgeConfig` (raises `ConfigError` on invalid); module constants `DEFAULT_MODELS`, `DEFAULT_LOCATION`; exception `ConfigError(Exception)`.

- [ ] **Step 1: Scaffold the package**

```bash
cd ~/dev/projects/agy-acp
uv python pin 3.13
mkdir -p src/agy_acp tests
```

Write `pyproject.toml`:

```toml
[project]
name = "agy-acp"
version = "0.1.0"
description = "ACP stdio bridge exposing the Google Antigravity SDK to ACP clients (roborev, Zed, ...)"
requires-python = ">=3.10"
dependencies = [
    "google-antigravity==0.1.6",
    "agent-client-protocol==0.11.0",
]

[project.scripts]
agy-acp = "agy_acp.main:cli"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[dependency-groups]
dev = [
    "pytest>=8",
    "pytest-asyncio>=0.24",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

Write `src/agy_acp/__init__.py`:

```python
"""agy-acp: ACP stdio bridge for the Google Antigravity SDK."""

__version__ = "0.1.0"
```

- [ ] **Step 2: Write the failing tests for BridgeConfig**

`tests/test_config.py`:

```python
import pytest

from agy_acp.config import DEFAULT_LOCATION, DEFAULT_MODELS, BridgeConfig, ConfigError


def test_from_env_api_key():
    cfg = BridgeConfig.from_env({"GEMINI_API_KEY": "sk-test"})
    assert cfg.api_key == "sk-test"
    assert cfg.vertex is False
    assert cfg.models == DEFAULT_MODELS
    assert cfg.location == DEFAULT_LOCATION


def test_from_env_vertex():
    cfg = BridgeConfig.from_env(
        {"AGY_ACP_VERTEX": "1", "AGY_ACP_PROJECT": "test-project"}
    )
    assert cfg.vertex is True
    assert cfg.project == "test-project"
    assert cfg.location == "global"
    assert cfg.api_key is None


def test_from_env_vertex_custom_location():
    cfg = BridgeConfig.from_env(
        {
            "AGY_ACP_VERTEX": "1",
            "AGY_ACP_PROJECT": "p",
            "AGY_ACP_LOCATION": "us-central1",
        }
    )
    assert cfg.location == "us-central1"


def test_from_env_models_override():
    cfg = BridgeConfig.from_env(
        {
            "GEMINI_API_KEY": "k",
            "AGY_ACP_MODELS": "gemini-3.5-flash, gemini-9-experimental",
        }
    )
    assert cfg.models == ("gemini-3.5-flash", "gemini-9-experimental")


def test_from_env_no_auth_raises():
    with pytest.raises(ConfigError, match="auth"):
        BridgeConfig.from_env({})


def test_from_env_vertex_without_project_raises():
    with pytest.raises(ConfigError, match="AGY_ACP_PROJECT"):
        BridgeConfig.from_env({"AGY_ACP_VERTEX": "1"})
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd ~/dev/projects/agy-acp && uv run pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agy_acp.config'` (the uv sync on first run will also install deps; the ~35MB google-antigravity wheel download is expected).

- [ ] **Step 4: Implement config.py**

```python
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
        vertex = env.get("AGY_ACP_VERTEX", "") not in ("", "0", "false")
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: 6 passed

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .python-version src/ tests/
git commit -m "feat: project scaffold and BridgeConfig env parsing

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: Model-ID grammar (parse + option expansion)

**Files:**
- Create: `src/agy_acp/models.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: nothing
- Produces: `THINKING_LEVELS: tuple[str, ...]` = `("minimal", "low", "medium", "high", "extra_high")`; `parse_model_id(model_id: str) -> tuple[str, str | None]` returning `(base_name, thinking_level_or_None)`; `expand_model_options(models: Sequence[str]) -> list[str]` returning base names plus all `:level` variants, order-stable, deduplicated.

- [ ] **Step 1: Write the failing tests**

`tests/test_models.py`:

```python
from agy_acp.models import THINKING_LEVELS, expand_model_options, parse_model_id


def test_parse_plain_model():
    assert parse_model_id("gemini-3.5-flash") == ("gemini-3.5-flash", None)


def test_parse_thinking_suffix():
    assert parse_model_id("gemini-3.5-flash:high") == ("gemini-3.5-flash", "high")
    assert parse_model_id("gemini-3.1-pro-preview:extra_high") == (
        "gemini-3.1-pro-preview",
        "extra_high",
    )


def test_parse_unknown_suffix_is_part_of_name():
    # Unknown suffixes are NOT treated as thinking levels; the whole
    # string is the model name (future model names may contain colons).
    assert parse_model_id("gemini-x:custom") == ("gemini-x:custom", None)


def test_expand_model_options():
    opts = expand_model_options(["gemini-3.5-flash"])
    assert opts[0] == "gemini-3.5-flash"
    assert "gemini-3.5-flash:high" in opts
    assert len(opts) == 1 + len(THINKING_LEVELS)


def test_expand_dedupes_and_keeps_order():
    opts = expand_model_options(["a", "a", "b"])
    assert opts[0] == "a"
    assert opts.count("a:high") == 1
    assert opts.index("a") < opts.index("b")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_models.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agy_acp.models'`

- [ ] **Step 3: Implement models.py**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_models.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/agy_acp/models.py tests/test_models.py
git commit -m "feat: model-ID grammar with thinking-level suffix

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: SDK runner (the only google.antigravity touchpoint)

**Files:**
- Create: `src/agy_acp/sdk_runner.py`
- Test: `tests/test_sdk_runner.py`

**Interfaces:**
- Consumes: `BridgeConfig` (Task 1), `parse_model_id` (Task 2)
- Produces: `BridgeError(Exception)`; `build_agent_config(cfg: BridgeConfig, model_id: str, agentic: bool, cwd: str) -> LocalAgentConfig`; `run_prompt(cfg: BridgeConfig, model_id: str, agentic: bool, cwd: str, prompt: str) -> AsyncIterator[str]` (async generator yielding text tokens, raising `BridgeError` with remediation hints on SDK failure); `add_remediation_hint(message: str) -> str`.

- [ ] **Step 1: Write the failing tests**

`tests/test_sdk_runner.py` — construction of `LocalAgentConfig` is network-free (endpoint validation happens at connection time), so these run offline:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_sdk_runner.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agy_acp.sdk_runner'`

- [ ] **Step 3: Implement sdk_runner.py**

```python
"""The only module that imports google.antigravity.

Maps bridge/session state onto one SDK Agent.chat() call. Iterating the
ChatResponse yields conversational text tokens only; model reasoning
stays on the separate response.thoughts stream and is never forwarded
(this is what prevents thinking-bleed in review output).
"""

from __future__ import annotations

import sys
from typing import AsyncIterator

from google.antigravity import Agent, LocalAgentConfig
from google.antigravity.hooks import policy
from google.antigravity.models import GeminiModelOptions, ThinkingLevel
from google.antigravity.types import CapabilitiesConfig

from agy_acp.config import BridgeConfig
from agy_acp.models import parse_model_id

_ADC_MARKERS = ("invalid_rapt", "invalid_grant")
_ADC_HINT = " (hint: refresh Application Default Credentials with `gcloud auth application-default login`)"

# Read-only policy set for plan mode: allow read tools, deny everything
# else (writes, shell). Mirrors the README's deny-then-allow ordering.
_READONLY_POLICIES = [
    policy.deny("*"),
    policy.allow("view_file"),
    policy.allow("list_directory"),
    policy.allow("search_directory"),
    policy.allow("find_file"),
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
        kwargs["policies"] = _READONLY_POLICIES

    config = LocalAgentConfig(**kwargs)

    if thinking is not None:
        _apply_thinking_level(config, thinking)

    return config


def _apply_thinking_level(config: LocalAgentConfig, thinking: str) -> None:
    """Set GeminiModelOptions.thinking_level on the resolved model targets.

    The top-level shorthand builds endpoints without options; patch the
    options in after construction. If the SDK's internal shape changes
    (alpha), degrade gracefully: warn on stderr and run without thinking.
    """
    try:
        options = GeminiModelOptions(thinking_level=ThinkingLevel(thinking))
        targets = config.models or []
        for target in targets:
            if target.endpoint is not None:
                target.endpoint.options = options
        if not targets:
            print(
                f"agy-acp: thinking level {thinking!r} requested but the SDK "
                "resolved no model targets; running without it",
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
    config = build_agent_config(cfg, model_id, agentic, cwd)
    try:
        async with Agent(config) as agent:
            response = await agent.chat(prompt)
            async for token in response:
                yield token
    except BridgeError:
        raise
    except Exception as exc:
        raise BridgeError(add_remediation_hint(str(exc))) from exc
```

Note: if `test_build_vertex_readonly` fails because `LocalAgentConfig` normalizes fields differently (e.g. `workspaces` stored as tuple, `model` folded into `models`), adjust the *assertions* to the SDK's actual normalized shape — the invariants that matter are: vertex routing fields set, model name without suffix, cwd in workspaces.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_sdk_runner.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/agy_acp/sdk_runner.py tests/test_sdk_runner.py
git commit -m "feat: SDK runner mapping bridge config to Agent.chat

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: Real Vertex integration of the runner (FRONT-LOADED — uses GCP credit)

**Files:**
- Create: `tests/test_integration.py`

**Interfaces:**
- Consumes: `run_prompt`, `BridgeConfig` (Tasks 1, 3)
- Produces: confidence + empirical answers to two open questions recorded as spec addendum: (a) do the read-only policies still allow chat + file reads, (b) does the post-construction thinking-level patch survive a real call.

- [ ] **Step 1: Write the env-gated integration tests**

`tests/test_integration.py`:

```python
"""Real Vertex integration. Gated: AGY_ACP_RUN_INTEGRATION=1.

Requires fresh ADC (gcloud auth application-default login) and env:
AGY_ACP_VERTEX=1 AGY_ACP_PROJECT=<project> (location defaults to global).
"""

import os

import pytest

from agy_acp.config import BridgeConfig
from agy_acp.sdk_runner import BridgeError, run_prompt

pytestmark = pytest.mark.skipif(
    os.environ.get("AGY_ACP_RUN_INTEGRATION") != "1",
    reason="integration tests disabled (set AGY_ACP_RUN_INTEGRATION=1)",
)


def cfg() -> BridgeConfig:
    return BridgeConfig.from_env(os.environ)


async def collect(model_id: str, prompt: str, cwd: str = "/tmp", agentic: bool = False) -> str:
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
```

- [ ] **Step 2: Run the integration suite for real**

Run:
```bash
AGY_ACP_RUN_INTEGRATION=1 AGY_ACP_VERTEX=1 AGY_ACP_PROJECT=test-project \
  uv run pytest tests/test_integration.py -v -x --timeout=300 2>&1 | tail -30
```
(add `pytest-timeout` to dev deps if not present: `uv add --group dev pytest-timeout`)

Expected: 6 passed. Watch specifically:
- `test_readonly_can_read_files` — validates the deny-then-allow policy ordering assumption. If it FAILS because reads are blocked, flip `_READONLY_POLICIES` ordering (allow entries first, `deny("*")` last) and re-run.
- `test_flash_thinking_suffix` — validates the post-construction options patch. If it FAILS, simplify `_apply_thinking_level` to a stderr warning (accept-and-ignore) and record the SDK limitation in the spec; the suffix grammar stays (forward-compatible).

- [ ] **Step 3: Record findings in the spec**

Append an "Appendix B: Integration findings (2026-07-11)" section to `docs/superpowers/specs/2026-07-11-agy-acp-bridge-design.md` stating what was observed for both open questions (policy ordering, thinking patch), plus observed latency per model.

- [ ] **Step 4: Commit**

```bash
git add tests/test_integration.py pyproject.toml docs/
git commit -m "test: real Vertex integration for the SDK runner

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: BridgeAgent ACP server

**Files:**
- Create: `src/agy_acp/server.py`
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: `BridgeConfig` (Task 1), `expand_model_options` (Task 2), `run_prompt` signature (Task 3)
- Produces: `BridgeAgent(config: BridgeConfig, runner=run_prompt)` implementing `acp.Agent`; constants `MODE_PLAN = "plan"`, `MODE_AUTO_APPROVE = "auto-approve"`, `MODEL_OPTION_ID = "model"`. Runner injection point: any callable with `(cfg, model_id, agentic, cwd, prompt) -> AsyncIterator[str]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_server.py` — drives the agent object directly (no transport):

```python
import pytest

from agy_acp.config import BridgeConfig
from agy_acp.server import MODE_AUTO_APPROVE, MODE_PLAN, MODEL_OPTION_ID, BridgeAgent


def make_config():
    return BridgeConfig(
        api_key="sk-test", vertex=False, project=None, location="global",
        models=("gemini-3.5-flash",),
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


async def test_unknown_session_rejected():
    agent, _, _ = make_agent()
    with pytest.raises(Exception, match="unknown session"):
        await agent.prompt(session_id="nope", prompt=[{"type": "text", "text": "x"}])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_server.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agy_acp.server'`

- [ ] **Step 3: Implement server.py**

```python
"""BridgeAgent: the ACP server surface.

Implements exactly the subset roborev's acp_agent.go exercises:
initialize, session/new, session/set_mode, session/set_config_option,
session/prompt. One SDK chat call per prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4
from typing import Any

from acp import (
    Agent,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    text_block,
    update_agent_message,
)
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
from agy_acp.sdk_runner import run_prompt

MODE_PLAN = "plan"
MODE_AUTO_APPROVE = "auto-approve"
MODEL_OPTION_ID = "model"


@dataclass
class _Session:
    cwd: str
    mode: str = MODE_PLAN
    model_id: str = ""
    fields: dict = field(default_factory=dict)


class BridgeAgent(Agent):
    def __init__(self, config: BridgeConfig, runner=run_prompt) -> None:
        self._config = config
        self._runner = runner
        self._sessions: dict[str, _Session] = {}
        self._conn = None

    def on_connect(self, conn) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(protocol_version=protocol_version)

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
        model_option = SessionConfigOptionSelect(
            id=MODEL_OPTION_ID,
            name="Model",
            category="model",
            current_value=default_model,
            options=[
                SessionConfigSelectOption(value=v, name=v)
                for v in expand_model_options(self._config.models)
            ],
        )
        return NewSessionResponse(
            session_id=session_id, modes=modes, config_options=[model_option]
        )

    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> SetSessionModeResponse:
        session = self._require_session(session_id)
        if mode_id not in (MODE_PLAN, MODE_AUTO_APPROVE):
            raise ValueError(f"unknown mode: {mode_id}")
        session.mode = mode_id
        return SetSessionModeResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        session = self._require_session(session_id)
        if config_id != MODEL_OPTION_ID:
            raise ValueError(f"unknown config option: {config_id}")
        session.model_id = str(value)
        return SetSessionConfigOptionResponse()

    async def prompt(self, session_id: str, prompt: list, **kwargs: Any) -> PromptResponse:
        session = self._require_session(session_id)
        text = _prompt_text(prompt)
        agentic = session.mode == MODE_AUTO_APPROVE

        async for token in self._runner(
            self._config, session.model_id, agentic, session.cwd, text
        ):
            await self._conn.session_update(
                session_id=session_id, update=update_agent_message(text_block(token))
            )
        return PromptResponse(stop_reason="end_turn")

    def _require_session(self, session_id: str) -> _Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise ValueError(f"unknown session: {session_id}")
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
```

Note: if the `acp` package's `Agent` base class requires additional abstract methods (e.g. `authenticate`, `cancel`), implement them as minimal no-ops (`authenticate` returning `None`, `cancel` returning `None`) — the tests will reveal exactly which are required at instantiation time.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_server.py -v`
Expected: 7 passed

- [ ] **Step 5: Run full offline suite**

Run: `uv run pytest -v` (without `AGY_ACP_RUN_INTEGRATION`)
Expected: all pass, integration skipped

- [ ] **Step 6: Commit**

```bash
git add src/agy_acp/server.py tests/test_server.py
git commit -m "feat: BridgeAgent ACP server with modes and model config option

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: Entry point + fake-output test hook

**Files:**
- Create: `src/agy_acp/main.py`
- Test: extend `tests/test_server.py` (one test) — subprocess smoke happens in Task 7

**Interfaces:**
- Consumes: `BridgeConfig.from_env`, `BridgeAgent`, `run_agent` from `acp`
- Produces: console script `agy-acp` → `agy_acp.main:cli`; env test hook `AGY_ACP_FAKE_OUTPUT` (when set, the runner yields that value verbatim instead of calling the SDK — enables offline contract testing); `make_runner(env) -> runner` helper.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_server.py`:

```python
async def test_fake_output_runner():
    from agy_acp.main import make_runner

    runner = make_runner({"AGY_ACP_FAKE_OUTPUT": "canned review"})
    out = [t async for t in runner(make_config(), "m", False, "/repo", "p")]
    assert out == ["canned review"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_server.py::test_fake_output_runner -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agy_acp.main'`

- [ ] **Step 3: Implement main.py**

```python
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
```

Note: `AGY_ACP_FAKE_OUTPUT` bypasses the SDK but NOT config validation — contract tests still set `GEMINI_API_KEY=fake` to satisfy `from_env`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_server.py -v`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add src/agy_acp/main.py tests/test_server.py
git commit -m "feat: agy-acp console entry point with fake-output test hook

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: roborev contract test (golden JSON-RPC replay)

**Files:**
- Create: `tests/test_contract.py`

**Interfaces:**
- Consumes: the installed `agy-acp` entry point (Task 6), `AGY_ACP_FAKE_OUTPUT` hook
- Produces: a CI-runnable pin of the exact wire sequence roborev's acp-go-sdk client emits. This suite is the upgrade gate for both pinned dependencies.

- [ ] **Step 1: Write the contract test**

`tests/test_contract.py`:

```python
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
```

Note: `python -m agy_acp.main` requires the `if __name__ == "__main__":` guard added in Task 6. If notification payload key names differ (e.g. `sessionUpdate` vs `session_update` casing in the wire format), print the raw notification in the assertion failure and adjust to the SDK's actual camelCase wire aliases — the schema uses camelCase aliases on the wire.

- [ ] **Step 2: Run the contract test**

Run: `uv run pytest tests/test_contract.py -v`
Expected: 2 passed (first run may reveal wire-casing details; fix assertions to match actual wire format, which IS the contract roborev sees — acp-go-sdk unmarshals the same camelCase)

- [ ] **Step 3: Commit**

```bash
git add tests/test_contract.py
git commit -m "test: golden JSON-RPC contract replay of roborev's ACP sequence

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 8: End-to-end with real roborev (uses GCP credit)

**Files:**
- Create: none in agy-acp (roborev config is external)
- Modify: `~/.roborev/config.toml` — NOT committed anywhere; user-local

**Interfaces:**
- Consumes: everything
- Produces: proof that `roborev review` works with `agent = "agy-sdk"` and an explicit model; latency/cost observations for README.

- [ ] **Step 1: Install the bridge as a uv tool**

```bash
cd ~/dev/projects/agy-acp && uv tool install --reinstall .
which agy-acp   # expect ~/.local/bin/agy-acp or uv tools shim
```

- [ ] **Step 2: Offline wiring smoke against roborev**

Point roborev at the bridge with the fake-output hook first (zero API cost). Add to `~/.roborev/config.toml` (keep a backup of the file first; coordinate with the user — this is their live config):

```toml
[acp]
name = "agy-sdk"
command = "agy-acp"
model = "gemini-3.5-flash"
```

Then in a scratch repo (create a throwaway git repo with one commit; do NOT use a real project repo):

```bash
mkdir -p /tmp/agy-acp-e2e && cd /tmp/agy-acp-e2e && git init -q
echo 'def add(a, b): return a - b  # bug' > calc.py
git add -A && git commit -qm "add calc"
AGY_ACP_FAKE_OUTPUT="fake review output" GEMINI_API_KEY=fake \
  roborev review --agent agy-sdk --wait HEAD
```

Expected: review completes with output "fake review output". This validates the full roborev→bridge ACP path with zero API calls. (Env vars must reach the daemon's child process — if the daemon doesn't inherit them, restart it from this shell or use `roborev review` in foreground mode; check `roborev review --help` for the direct/foreground flag.)

- [ ] **Step 3: Real review with Vertex**

Ensure the daemon environment has: `AGY_ACP_VERTEX=1 AGY_ACP_PROJECT=test-project` (and NO `AGY_ACP_FAKE_OUTPUT`). Then:

```bash
cd /tmp/agy-acp-e2e
roborev review --agent agy-sdk --wait HEAD
roborev show HEAD
```

Expected: a genuine gemini-3.5-flash review of the intentionally buggy commit (it should flag `a - b`), with **no thinking bleed** in the output. Repeat with the thinking variant:

```bash
# in ~/.roborev/config.toml set: model = "gemini-3.5-flash:high"
roborev review --agent agy-sdk --wait HEAD
```

Expected: review completes; output quality noticeably reasoned; still no bleed.

- [ ] **Step 4: Record results**

Append observed behavior (verdict quality, latency, absence of thinking bleed, any rough edges) to "Appendix B: Integration findings" in the spec. Restore the user's `~/.roborev/config.toml` if they want it reverted (ask).

- [ ] **Step 5: Commit spec updates**

```bash
cd ~/dev/projects/agy-acp
git add docs/
git commit -m "docs: record end-to-end roborev findings

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 9: README

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: everything (documents it)
- Produces: user-facing quickstart

- [ ] **Step 1: Write README.md**

```markdown
# agy-acp

ACP stdio bridge exposing the [Google Antigravity SDK](https://pypi.org/project/google-antigravity/)
to ACP clients — built for [roborev](https://roborev.io), works with any
[Agent Client Protocol](https://agentclientprotocol.com/) client.

Why: the antigravity CLI (`agy`) cannot select a Gemini model, and the
legacy `gemini` CLI is unavailable to most users. This bridge restores
**explicit Gemini model selection** (plus thinking-level control) for
API-key and Vertex users, with clean output — model reasoning stays on
the SDK's separate thoughts stream and never contaminates results.

## Install

```bash
uv tool install agy-acp   # or: pip install agy-acp
```

First run downloads the SDK's platform wheel (~35 MB), cached thereafter.

## Configure

Auth (pick one):

```bash
export GEMINI_API_KEY=...                      # Gemini Developer API
# or Vertex AI (uses Application Default Credentials):
export AGY_ACP_VERTEX=1 AGY_ACP_PROJECT=my-gcp-project
# optional, defaults to "global" (regional endpoints 404 for current models):
export AGY_ACP_LOCATION=global
```

Models advertised to the client (roborev requires exact membership):

```bash
export AGY_ACP_MODELS="gemini-3.5-flash,gemini-3.1-pro-preview"  # default
```

Every model is also advertised with thinking-level variants:
`NAME:minimal|low|medium|high|extra_high` (e.g. `gemini-3.5-flash:high`).

## Use with roborev

```toml
# ~/.roborev/config.toml or per-repo .roborev.toml
[acp]
name = "agy-sdk"
command = "agy-acp"
model = "gemini-3.5-flash"
```

Then `agent = "agy-sdk"` anywhere roborev routes agents (default agent,
per-workflow agents, backup agents, panel members).

Smoke-test the wiring without API calls:

```bash
AGY_ACP_FAKE_OUTPUT="hello from the bridge" GEMINI_API_KEY=fake \
  roborev review --agent agy-sdk --wait HEAD
```

## Modes

- `plan` (default): read-only — file reads allowed, writes and shell denied.
- `auto-approve`: agentic — all tools enabled. roborev selects this only
  for explicitly agentic jobs.

## Development

```bash
uv run pytest                              # offline suite
AGY_ACP_RUN_INTEGRATION=1 AGY_ACP_VERTEX=1 AGY_ACP_PROJECT=... \
  uv run pytest tests/test_integration.py  # real Vertex calls
```

Both dependencies are exact-pinned (`google-antigravity`,
`agent-client-protocol` — both pre-1.0); the contract test suite
(`tests/test_contract.py`) is the upgrade gate.
```

- [ ] **Step 2: Final full test run**

Run: `uv run pytest -v`
Expected: offline suite green, integration skipped

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README quickstart

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```
