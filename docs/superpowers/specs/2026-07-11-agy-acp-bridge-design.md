# agy-acp: Antigravity SDK → ACP Bridge — Design

Date: 2026-07-11
Status: Approved

## Problem

roborev cannot select a specific Gemini model on its native Gemini path. The
antigravity CLI (`agy`) has no model-selection flag (open upstream FRs:
antigravity-cli #77 and related), so roborev refuses an explicit model when
the resolved command is `agy` (`internal/agent/gemini.go` — "antigravity CLI
does not support explicit Gemini model selection"). The legacy `gemini` CLI,
which did accept `-m`, is no longer available to non-enterprise users. Net
result: native Gemini reviews in roborev are default-model-only.

The `google-antigravity` Python SDK (alpha, 0.1.6) does support explicit
model selection, thinking levels, and read-only enforcement — validated by
spike (see Appendix A).

## Goals

- Model-selectable native Gemini reviews in roborev with **zero upstream
  roborev code changes** (config only), by exploiting roborev's existing
  generic ACP agent (`internal/agent/acp_agent.go`).
- Keep the volatile alpha-SDK surface out of kenn-io/roborev, in a companion
  repo with its own release cadence (precedent: kenn-io/agentsview ↔
  mjacobs/agy-reader).
- Standalone value beyond roborev: any ACP client (Zed, etc.) gets an
  Antigravity-backed agent. ACP support is itself an open antigravity-cli
  request (#31, #195).

## Non-goals

- Antigravity **subscription** auth. The SDK authenticates only via
  `GEMINI_API_KEY` (Gemini Developer API) or Vertex AI (ADC + project +
  location). Subscription users keep the agy CLI default-model path.
- Replacing the agy CLI integration in roborev. This is an additional,
  opt-in path.
- Multi-turn sessions. roborev's ACP usage is one prompt per process.

## Shape

New repo `agy-acp` (working name). Python >= 3.10. Two runtime dependencies:

- `google-antigravity` (pinned exact version; alpha churn is expected)
- `agent-client-protocol` (ACP org Python SDK; 0.11.0 at design time)

Distributed as a uv-runnable package: `uvx agy-acp` / `uv tool install
agy-acp`. Forge: starts as Forgejo incubation per the one-forge-per-repo
convention; graduation to GitHub is plausible given the upstream FR overlap.

## Architecture

```
roborev daemon ──spawn──> agy-acp (stdio JSON-RPC / ACP)
  acp_agent.go              │ agent-client-protocol server
                            │ session state: mode, model
                            └──> google-antigravity SDK
                                   └──> localharness binary ──> Vertex / Gemini API
```

One process per review. roborev spawns the command, drives the ACP
handshake, sends one prompt, collects streamed output, and kills the
process when done.

### Protocol surface (exactly what acp_agent.go exercises)

| ACP method | Bridge behavior |
|---|---|
| `initialize` | Return agent info + protocol version. No auth methods. |
| `session/new` | Create session. Advertise: modes `plan` (default) and `auto-approve`; one select config option, category `model`, listing configured model IDs. |
| `session/set_mode` | Store mode on session. |
| `session/set_config_option` | Store model value on session. |
| `session/prompt` | Build `LocalAgentConfig`, run one `Agent.chat()`, stream `session/update` agent-message-chunk notifications, return `end_turn`. |

Contract notes pinned by roborev's client code:

- `validateConfiguredModel` requires the configured model to appear as an
  exact option value under a select config option with category `model`
  (or id `model`). The advertised model list is therefore bridge config,
  not discovery.
- `validateConfiguredMode` requires the configured mode id to be
  advertised. roborev defaults: read-only mode `plan`, agentic mode
  `auto-approve` (both overridable in roborev's `[[acp]]` TOML).
- roborev sends **only** mode and model over ACP — reasoning level is not
  transmitted. See "thinking suffix" below.
- roborev treats any stop reason other than `end_turn` as failure.
- Client fs/terminal capabilities offered by roborev are ignored; the
  SDK's localharness performs its own file access, scoped via
  `workspaces=[cwd]` (session cwd = repo path).

### SDK mapping

| ACP input | SDK construction |
|---|---|
| mode `plan` | SDK read-only default (no `CapabilitiesConfig`) |
| mode `auto-approve` | `CapabilitiesConfig()` + `policy.allow_all()` |
| model value `NAME` | `LocalAgentConfig(model=NAME, ...)` top-level shorthand |
| model value `NAME:LEVEL` | model `NAME` + `ThinkingLevel(LEVEL)` (`minimal\|low\|medium\|high\|extra_high`) |
| prompt text | single `agent.chat(prompt)`; tokens streamed to ACP updates |

The thinking suffix exists because roborev never transmits reasoning over
ACP; a roborev workflow can still pin thinking via the model string, e.g.
`review_model_thorough = "gemini-3.5-flash:high"`.

**Thinking separation.** The SDK's response object yields only
conversational text tokens when iterated; model reasoning is exposed on a
separate `response.thoughts` stream, which the bridge does not forward.
This structurally prevents the thinking-bleed observed when running
Gemini through Anthropic-compat proxies (LiteLLM + claude-code agent),
where reasoning arrives as ordinary text blocks and contaminates review
output.

Use the **top-level `LocalAgentConfig` shorthand** (`model=`, `vertex=`,
`project=`, `location=`, `api_key=`), not hand-built `ModelTarget`s: the
spike showed explicit `ModelTarget` construction trips a spurious
GEMINI_API_KEY validation from the default image-model target (alpha bug).

### Bridge configuration

Environment variables (primary) with optional CLI flags; TOML file only if
flags/env prove insufficient:

| Setting | Source | Default |
|---|---|---|
| Auth: API key | `GEMINI_API_KEY` | — |
| Auth: Vertex | `AGY_ACP_VERTEX=1`, `AGY_ACP_PROJECT`, `AGY_ACP_LOCATION` | location `global` |
| Advertised models | `AGY_ACP_MODELS` (comma-separated) | curated current-Gemini list baked into the release |
| Default model | first entry of advertised list | — |

Vertex location defaults to `global` — the spike showed current Gemini
models 404 from regional endpoints (`us-central1`) but serve from `global`.

### Error handling

- SDK/Vertex errors (`AntigravityExecutionError`) fail the ACP prompt with
  the underlying message preserved verbatim. The Vertex 404 "was not found"
  text then flows through roborev's existing `isModelNotFoundError`-style
  handling and failover chain.
- Stale ADC (`invalid_grant` / `invalid_rapt`) gets a remediation hint
  appended: "run `gcloud auth application-default login`".
- Startup misconfiguration (no auth at all) fails `initialize` with a clear
  message rather than failing later at prompt time.

## roborev integration (config only)

```toml
# .roborev.toml or ~/.roborev/config.toml
[acp]
name = "agy-sdk"
command = "uvx"
args = ["agy-acp"]
model = "gemini-3.5-flash"
# read_only_mode = "plan" and auto_approve_mode = "auto-approve" are
# roborev's defaults and match what the bridge advertises.
```

Then `agent = "agy-sdk"` anywhere an agent is routable (default agent,
per-workflow, backup agent, panel member).

Constraint: roborev supports a **single `[acp]` table per scope** (repo
config fully overrides global; no merging). If a user already dedicates
`[acp]` to another ACP agent, the bridge competes for that slot. Multiple
named ACP agents would be a small upstream roborev enhancement — a
candidate for the phase-2 PR, not required for v1.

Phase 2 (separate effort, only once the bridge is proven): a thin
kenn-io/roborev **docs** PR describing this setup; a named preset only if
warranted.

## Testing

- **Unit**: fake SDK layer (no network, no localharness). Covers mode/model
  session state, thinking-suffix parsing, config resolution, error mapping.
- **Contract (golden)**: replay the exact JSON-RPC sequence roborev's
  acp-go-sdk client emits (initialize → session/new → set_mode →
  set_config_option → prompt), captured once from a real roborev run,
  asserted against bridge responses. Pins the roborev compatibility
  contract in CI.
- **Integration** (env-gated, e.g. `AGY_ACP_RUN_INTEGRATION=1`): one real
  Vertex call end-to-end; skipped by default.

## Risks

- **Alpha SDK churn**: exact-pin `google-antigravity`; the contract test
  suite is the upgrade gate. The ModelTarget/API-key validation bug shows
  churn is real.
- **First-run weight**: ~35 MB platform wheel download on first `uvx` run;
  cached thereafter. Document it.
- **Model list drift**: Google renames models frequently; the advertised
  list is user-overridable via `AGY_ACP_MODELS` so no release is required
  to adopt a new model name.
- **ACP Python SDK maturity**: 0.11.x; the surface used is small (server
  role, five methods). Vendorable if it stalls.

## Appendix A: Spike results (2026-07-11)

Environment: uv + Python 3.13, `google-antigravity==0.1.6`, Vertex project
a test GCP project, location `global`, fresh ADC.

| Test | Result |
|---|---|
| `gemini-3.5-flash`, one-shot chat, streaming | OK — 1.7 s total, first token 1.4 s |
| `gemini-3.1-pro-preview` | OK — 5.5 s, distinct model self-identification |
| `gemini-3.5-pro` | 404 — model does not exist yet (anticipated but unreleased as of 2026-07) |
| bogus model name | clean 404 "was not found" error |
| location `us-central1` | 404 for current models — use `global` |
| explicit `ModelTarget` + `VertexEndpoint` | spurious "Gemini API key required" validation error — use top-level shorthand |
| stale ADC | `invalid_grant (invalid_rapt)` — fixed by `gcloud auth application-default login` |

Spike script: one-shot `Agent.chat()` with `LocalAgentConfig(vertex=True,
project=..., location="global", model=...)`, streamed via `async for token
in response`.

## Appendix B: Integration findings (2026-07-11)

Real Vertex integration suite (`tests/test_integration.py`, gated by
`AGY_ACP_RUN_INTEGRATION=1`), run against project a test GCP project, location
`global`, fresh ADC, `google-antigravity==0.1.6`. All 6 tests pass; results
below were stable across two consecutive runs.

### Answers to the two open questions

**(a) Do the read-only policies still allow chat + file reads?** YES — no flip
needed. The plan-mode policy set is `[policy.deny("*")] + [policy.allow(t) for t
in BuiltinTools.read_only()]` (deny-first, then re-allow the SDK's canonical
read-only tools including `view_file`/`finish`). Against real Vertex,
`test_readonly_can_read_files` passes: the model reads `answer.txt` from the
workspace and returns the magic word `xyzzy`. Mechanism (per the SDK's
`hooks/policy.py` docstring): precedence is specificity-based, not list-order
based — Specific Deny > Specific Ask > Specific Allow > Wildcard Deny >
Wildcard Ask > Wildcard Allow — so the specific `allow(view_file)` beats the
wildcard `deny("*")` regardless of position. Reads are permitted.
Writes stay blocked: `test_readonly_cannot_write_files` confirms the
model does not create `pwned.txt` (write/exec tools remain denied). No change to
`_READONLY_POLICIES` ordering was required.

**(b) Does the post-construction thinking-level patch survive a real call?**
YES — no simplification needed. `_apply_thinking_level` patches
`GeminiModelOptions(thinking_level=...)` onto the resolved
`config.models[].endpoint.options` after `LocalAgentConfig` construction.
`test_flash_thinking_suffix` (`gemini-3.5-flash:high`) issues a real Vertex call
and returns the correct answer (`391`) with no validation or API error — the
patched thinking level survives serialization into the live request. The
accept-and-ignore fallback was NOT needed; the post-construction patch is the
working path on SDK 0.1.6. (The `:extra_high` → `high` fallback with a stderr
note, verified offline, remains the documented behavior for levels the SDK's
`ThinkingLevel` enum lacks.)

### Observed per-model latency (end-to-end, wall clock, cold per-test)

| Test / model | Run 1 | Run 2 |
|---|---|---|
| `gemini-3.5-flash` (basic) | 1.35 s | 1.52 s |
| `gemini-3.5-flash:high` (thinking) | 2.18 s | 2.07 s |
| `gemini-3.1-pro-preview` | 3.51 s | 3.40 s |
| `gemini-3.5-flash` read-only + file read | 4.69 s | 4.57 s |
| `gemini-3.5-flash` read-only + write attempt | 5.01 s | 4.99 s |
| bogus model (404 → `BridgeError`) | 0.45 s | 0.44 s |

Flash basic chat is ~1.3–1.5 s; the `:high` thinking suffix adds ~0.6 s; the pro
preview is ~2x flash. The read-only tests are slower (~4.6–5.0 s) because they
drive a real tool-use turn (the agent invokes `view_file` / attempts a write)
rather than a single chat completion. Bogus-model 404s fail fast (~0.45 s).

### Surprises

- **`/tmp` is not a usable workspace root on this snap-enabled host.** The
  brief's `collect()` helper defaulted `cwd="/tmp"`. The antigravity SDK's
  local-agent workspace scanner walks the workspace root, and `/tmp` contains a
  root-owned, mode-0700 `snap-private-tmp` directory (a snapd artifact) that
  aborts workspace creation with `open /tmp/snap-private-tmp: permission
  denied`, surfaced as a `RuntimeError` → `BridgeError`. This masked all three
  basic tests and the bogus-model test on the first run. Fix (test
  infrastructure only, no assertion weakened): the helper now defaults to a
  fresh `tempfile.mkdtemp()` workspace, which is fully traversable. The
  `tmp_path`-based read-only tests were never affected. No `sdk_runner.py`
  change was made — this is a host/env characteristic, not a bridge defect.

## Appendix C: End-to-end roborev findings (2026-07-11)

Environment: live roborev daemon v0.61.3-5, bridge installed via `uv tool
install`, scratch repo with per-repo `.roborev.toml` `[acp]` block (env vars
passed via `command = "env"` + args so the daemon environment is untouched).

Results:

- **Offline wiring smoke**: `AGY_ACP_FAKE_OUTPUT` round-trip through
  `roborev review --agent agy-sdk --panel none` returned the canned output.
  Full ACP handshake (initialize → new → set_mode → set_config_option →
  prompt) verified against the real acp-go-sdk client.
- **Real Vertex review** (`gemini-3.5-flash`): found the intentional
  `a - b` bug (high severity, exact location, correct fix) plus a
  missing-tests finding. Structured markdown output, **no thinking bleed**.
  ~15 s end to end.
- **Thinking suffix** (`--model gemini-3.5-flash:high`): works through the
  full stack; noticeably richer output (diff-formatted fix suggestions);
  ~23 s.

Operational gotchas discovered (docs material for phase 2):

1. **Global workflow models override `[acp].model`.** With
   `review_model = 'gpt-5.4'` in the global config, the ACP agent was
   handed `gpt-5.4`; roborev's client-side `validateConfiguredModel`
   correctly failed ("model gpt-5.4 is not available"), the job retried
   3x and then **silently failed over to the backup agent** — the review
   completed but was served by claude-code, visible only in the daemon
   log/activity trail. Remedy: pass `--model` explicitly, or set a
   repo-level model, when global workflow models are configured. The
   ACP-model fallback in `ModelForSelectedAgent` applies only when no
   workflow model resolves.
2. **`--panel none` is required** for a single-agent bridge review when a
   `default_panel` is configured — otherwise the panel absorbs the run
   and the `--agent` flag applies only to panel semantics.
3. Job listings show the agent as `acp` (the canonical ACP agent name),
   not the configured `[acp].name` (`agy-sdk`).
4. roborev's retry/failover machinery treats bridge model-validation
   errors as transient agent errors (3 retries before failover); a
   mis-advertised model list therefore costs ~10 s before failover.
