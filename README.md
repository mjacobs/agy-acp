# agy-acp

ACP stdio bridge exposing the [Google Antigravity SDK](https://pypi.org/project/google-antigravity/)
to ACP clients — built for [roborev](https://roborev.io), works with any
[Agent Client Protocol](https://agentclientprotocol.com/) client.

Why: the antigravity CLI (`agy`) cannot select a Gemini model, and the
legacy `gemini` CLI is unavailable to most users. This bridge restores
**explicit Gemini model selection** (plus thinking-level control) for
API-key and Vertex users, with clean output — model reasoning stays on
the SDK's separate thoughts stream and never contaminates results.

> **Subscription (OAuth) users cannot use this bridge.** The
> `google-antigravity` SDK only authenticates via an API key or Vertex AI
> (Application Default Credentials) — there is no OAuth/subscription-login
> path. If you use Antigravity/Gemini through a consumer subscription (no
> `GEMINI_API_KEY`, no GCP project), the plain `agy` CLI is your route,
> though it can only run its default model — model selection is exactly
> what this bridge exists to restore for API-key and Vertex users.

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

Whole-prompt timeout (seconds), a safety bound on the entire `agent.chat`
turn so a wedged SDK/backend call surfaces a clear error instead of hanging:

```bash
export AGY_ACP_TIMEOUT_SECONDS=1800   # default (30m, matches review workloads)
```

Unset uses the 1800s default; `0` disables the bound entirely. On expiry the
prompt fails with `prompt timed out after Ns`.

Every model is also advertised with thinking-level variants:
`NAME:minimal|low|medium|high|extra_high` (e.g. `gemini-3.5-flash:high`).
`:extra_high` currently falls back to `high` with a stderr note — SDK 0.1.6's
`ThinkingLevel` enum doesn't have an EXTRA_HIGH value yet.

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

Smoke-test the wiring without API calls. Env vars set on the `roborev`
command line do **not** reach the bridge the daemon spawns (see the
env-var gotcha below), so configure a fake-output agent that carries them
via the `env` wrapper:

```toml
# ~/.roborev/config.toml or per-repo .roborev.toml
[acp]
name = "agy-smoke"
command = "env"
args = ["AGY_ACP_FAKE_OUTPUT=hello from the bridge", "GEMINI_API_KEY=fake", "agy-acp"]
model = "gemini-3.5-flash"
```

```bash
roborev review --agent agy-smoke --panel none --model gemini-3.5-flash --wait HEAD
```

Set `AGY_ACP_FAKE_OUTPUT` to `ERROR:some message` to exercise the failure
path instead — the bridge surfaces `some message` as the prompt's JSON-RPC
error without any SDK call.

### Gotchas learned from a real end-to-end run

- **A global workflow model (e.g. `review_model`) overrides `[acp].model`.**
  roborev resolves workflow-level models before falling back to the ACP
  agent's configured model, so if your global config sets one, the bridge
  gets handed that foreign model name, rejects it
  (`validateConfiguredModel`), and the job retries 3x before **silently
  failing over to a backup agent** — the review still completes, just not
  with Gemini, and the swap is visible only in the daemon log/activity
  trail. Fix: pass `--model <one of the advertised ids>` explicitly, or set
  the model at the repo level, whenever a global workflow model is
  configured.
- **Pass `--panel none`** for a single-agent bridge review when a
  `default_panel` is configured, otherwise the panel absorbs the run and
  `--agent` only applies to panel semantics.
- **To pass env vars the daemon's environment lacks**, use the env-wrapper
  form in the `[acp]` block instead of relying on the daemon's own
  environment:

  ```toml
  [acp]
  name = "agy-sdk"
  command = "env"
  args = ["AGY_ACP_VERTEX=1", "AGY_ACP_PROJECT=my-gcp-project", "agy-acp"]
  model = "gemini-3.5-flash"
  ```

- **Job listings show the agent as `acp`** (the canonical ACP agent name),
  not the configured `[acp].name` (`agy-sdk`) — that's expected, not a bug.

## Modes

- `plan` (default): read-only. Allows the SDK's canonical read-only tools
  (`view`/`list`/`search`/`find`/`read_url`/`finish`); denies writes and
  shell.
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
