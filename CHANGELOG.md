# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.15] - 2026-12-16

### Changed
- Pinned the `dspy` dependency to `>=3.5,<3.6` so fresh installs get DSPy 3.5, where `dspy.RLM` is a stable module.
- Updated the DSPy RLM adapter to the 3.5 constructor: `max_iters` replaces the removed `max_iterations` argument. `sub_lm` and `dspy.LM(...)` construction are unchanged and work without a LiteLLM install, because DSPy 3.5 uses the built-in lm15 engine by default.
- Raised the recorded latest-known and minimum-recommended DSPy versions in the version checker to 3.5.0, matching the pin.

### Added
- Optional DSPy RLM History passthrough: if `context["history"]` is a `dspy.History`, a JSON string, or a dict, it is passed into the RLM call. The returned history is serialized as `history_json` in episode metadata so a later run can reload it. History replays conversation evidence only; it does not restore live interpreter variables.

### Fixed
- Agent kernel interrupts that arrive while the Python worker is still starting up (slow process spawn, for example on a loaded machine) are no longer dropped. The interrupt is remembered and delivered once the cell starts, so an interrupt reliably stops runaway code without discarding the worker.

### Dependencies
- Refreshed `uv.lock` to the latest versions allowed by the declared dependencies, including `mcp` 2.3.0, `rich` 15.0.0, `click` 8.5.1, `httpx` 0.29.0 and `pydantic` 2.14.4. DSPy stays locked at 3.5.0, the latest DSPy release. The full test suite passes with the refreshed lock on Python 3.11, 3.12 and 3.13.

### Notes
- This is the first intended PyPI release since 0.1.13. It also includes the 0.1.14 GitHub Actions dependency bumps (`actions/checkout` 4 to 6, `actions/cache` 4 to 5, `astral-sh/setup-uv` 4 to 7, and `actions/upload-artifact` 4 to 7), which were tagged on GitHub but not published to PyPI.
- LiteLLM is optional in DSPy 3.5. Install `dspy[litellm]` only if you need the compatibility engine for a provider the native lm15 engine does not support.

## [0.1.14] - 2026-09-05

### Changed
- Bumped GitHub Actions dependencies used by CI, pre-commit, docs deploy, and release workflows: `actions/checkout` 4 to 6, `actions/cache` 4 to 5, `astral-sh/setup-uv` 4 to 7, and `actions/upload-artifact` 4 to 7.

## [0.1.13] - 2026-08-09

### Added
- Experimental concurrent child agents for the native coding workflow, including parent/child messaging, steering, follow-up work, waiting, cancellation, and deletion.
- Live terminal activity for the agent hierarchy and a replay command for the complete root-and-child trajectory.
- Durable child status, ancestry, model, sandbox, budget, result, usage, and mailbox records that remain available when a root session resumes.

### Security
- Child repository and command actions use the same configured sandbox, approval policy, limits, and audit trail as the root agent.

### Known limitations
- Background children do not continue running after the RLM Code process exits. Resumed sessions recover their hierarchy, completed results, supported Python checkpoints, and undelivered messages; daemon-backed execution and automatic crash recovery remain future work.

## [0.1.12] - 2026-08-09

### Added
- Experimental `rlm-code agent run` workflow for repository coding tasks.
- A persistent Python workspace that keeps variables and working context available between model turns.
- Repository search, file updates, command execution, and test runs under the selected sandbox and approval policy.
- Live terminal visibility for Python activity, repository and command actions, approvals, usage, and final results.
- Usage accounting, cancellation, and configurable turn and time limits.
- Saved root-agent sessions that can resume their conversation and supported Python state.

### Security
- Repository and command actions are checked by RLM Code's path, sandbox, approval, and audit controls.
- Docker or Apple Container is recommended for isolation. The `local` runtime is intended for development in trusted environments.

### Known limitations
- The experimental native agent currently runs as a single root agent.
- Concurrent child agents, parent/child communication, an agent-tree view, and replay or resume of a complete multi-agent hierarchy are not included in this release.

## [0.1.11] - 2026-07-20

### Added
- Opt-in `repo_evidence` and locally in-distribution (`lid`) Pure RLM harness profiles with focused decomposition guidance.
- Deterministic `mini`, `evidence`, `full`, and explicit repository context profiles through the public `RepositoryContextBuilder` API.
- Opaque, constant-shape root observations; structural root history; and automatic offloading of older history to versioned REPL variables.
- Root/submodel call attribution, bounded subcall trace previews with hashes, and harness trajectory similarity metrics.
- Benchmark metadata for explicit context, expected answers, task family, domain, split, and length buckets.
- API-key-free cross-domain harness proof with an 8× evaluation-length extrapolation.
- Maintained AI Engineer World's Fair 2026 live probe, prompts, and use-case notes under `examples/aie_world_fair_2026`.

### Changed
- Pure RLM caller-provided contexts are preserved rather than replaced by automatic runner discovery.
- Evidence context selection ranks matching files before applying file budgets.
- Incomplete `repo_evidence` and `lid` runs sanitize trajectories before root-model fallback synthesis.
- Release source distributions now include the `examples/` directory.
- Corrected the RLM paper link to arXiv:2512.24601.

### Fixed
- Pure RLM paradigm comparison now passes its supplied context through the runner and reports measured submodel calls.
- Configuration parsing now handles absent or mocked harness settings without changing compatibility defaults.

## [0.1.10] - 2026-06-28

### Fixed
- Accept new-format Google Gemini API keys (prefix `AQ.`) in addition to legacy `AIza` keys. Both the connector key validation (`models/llm_connector.py`) and the config key-format pattern (`validation/config_validator.py`) now recognize `AQ.` keys, so `/connect gemini ...` and CLI connections work with keys issued in Google's current format.

## [0.1.9] - 2026-06-26

### Added
- Pure RLM runner context initialization from explicit workspace file references in the task, with compact repository snapshot fallback.
- Context-load events for Pure RLM runs, including loaded file names and total context characters.
- Runner JSONL replay coverage for action code, observations, success state, token counts, and cumulative reward.

### Changed
- TUI trajectory and replay views now show Pure RLM signals including REPL code, stdout/stderr previews, `llm_query` counts, executed code blocks, finalization status, and REPL variables.
- Run visualization now includes richer Pure RLM previews for completed runs.

## [0.1.8] - 2026-05-01

### Added
- AHE-style layered trace evidence corpus export from `TraceStore`.
- New `trace_analysis` action `export_evidence_corpus` for writing `overview.md`, per-trace detail reports, `index.json`, and optional processed raw JSONL spans.
- Evidence corpus tests covering direct store export and environment action export.

## [0.1.7] - 2026-04-30

### Added
- HALO-style `trace_analysis` RLM environment for diagnosing agent harness failures from one-span-per-line JSONL traces.
- Trace sidecar indexing with dataset rollups for trace counts, span counts, error traces, services, models, agents, token totals, and sample trace ids.
- Bounded trace inspection actions: `get_dataset_overview`, `query_traces`, `count_traces`, `view_trace`, `search_trace`, and `view_spans`.
- Large-trace safeguards: per-attribute truncation, oversized trace summaries, and higher-cap selected-span reads.
- Tests for trace indexing, querying, searching, selected-span viewing, and trace environment actions.
- Trace analysis documentation under the Core Engine docs.

### Changed
- `/rlm` command help now advertises `env=trace_analysis` for run, chat, and doctor workflows.

## [0.1.6] - 2026-02-20

### Added
- Harness strategy selector with `tool_call` (default) and opt-in `codemode`.
- CodeMode execution flow in harness: MCP tool discovery (`search_tools`), typed tool surface prompt, single-program generation, guardrail validation, and MCP chain execution (`call_tool_chain`).
- Benchmark support for harness strategy comparison with CodeMode telemetry fields (`harness_strategy`, `codemode_chain_calls`, `codemode_search_calls`, `codemode_discovery_calls`, `codemode_guardrail_blocked`).
- New top-level CodeMode docs section with dedicated pages for quickstart, architecture, guardrails, and evaluation.
- Release documentation set for CodeMode:
  - quickstart and operator workflow
  - integration architecture and runtime controls
  - provider/bridge separation model (Cloudflare-based, UTCP, custom)
  - CodeMode sandbox responsibility and deployment matrix
  - guardrail policy and safety runbook
  - benchmark evaluation and promotion-gate criteria

### Changed
- `/harness run` supports `strategy=tool_call|codemode` and `mcp_server=<name>`.
- `/rlm bench` in `mode=harness` supports `strategy=tool_call|codemode`.
- Harness and benchmark command handling now auto-enables MCP when `strategy=codemode` is selected.

### Security
- Added explicit CodeMode guardrail policy documentation with blocked API classes and runtime limit defaults.
- Codemode path remains opt-in; default harness behavior remains strict baseline `strategy=tool_call`.

## [0.1.5] - 2026-02-15

Initial public release of **RLM Code**.

### Added
- Unified Textual TUI with tabs for **RLM**, **Files**, **Details**, **Shell**, and **Research**.
- Recursive execution engine with multiple patterns: **pure RLM**, **harness/code-agent**, and direct LLM flows.
- Research workflows: run tracking, trajectory capture, replay, benchmark presets, compare/report flows.
- Sandbox runtime layer (**Superbox**) with profile-driven runtime selection and fallback orchestration.
- Secure runtime options including Docker and Monty, plus pluggable runtime adapters.
- LLM integrations for cloud and local model routes, including BYOK workflows and ACP connectivity.
- Coding harness with optional MCP tool integration for local/BYOK development workflows.
- Framework adapter surface for RLM-style integrations (including DSPy-native and ADK-oriented paths).
- Observability integrations (MLflow, LangFuse, Logfire, LangSmith, OpenTelemetry) via sink architecture.
- Documentation site (MkDocs Material) with onboarding, CLI, TUI, sandbox, integrations, and benchmark guides.

### Changed
- Project identity standardized as **RLM Code** (legacy inherited naming removed from repository-facing surfaces).
- Packaging and project metadata prepared for open-source release.
- License updated to **Apache-2.0**.

### Security
- Safer sandbox-first runtime guidance in docs and configuration defaults.
- Unsafe local `exec` usage preserved only as an explicit, opt-in path for advanced development scenarios.

[0.1.5]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.5
[0.1.13]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.13
[0.1.12]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.12
[0.1.11]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.11
[0.1.10]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.10
[0.1.6]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.6
[0.1.9]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.9
[0.1.8]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.8
[0.1.7]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.7
[0.1.15]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.15
[0.1.14]: https://github.com/SuperagenticAI/rlm-code/releases/tag/v0.1.14
