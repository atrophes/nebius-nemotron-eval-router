# Devpost Submission Kit — Nebius AI Builder Hackathon ($50,000+, Ends Mar 11, 2027)

- **Target Event:** *Nebius AI Builder Hackathon* (`https://nebiusaibuilderhackathon.devpost.com/`)
- **Target Tracks:** Coding & Agentic Engineering / Best Use of NVIDIA Nemotron on Nebius Token Factory
- **Project Name:** `NemotronSpec v0.7.0`
- **Tagline:** Drop-in OpenAI-compatible NVIDIA Nemotron cascade gateway, deterministic AST/schema/safety verifier, and Prometheus cost-savings studio for Nebius Token Factory.

## Copy-Paste Project Story

### Inspiration
Autonomous coding and tool-calling agents face a sharp cost-vs-reliability tradeoff: sending every JSON extraction, lint step, and test invocation to a 550B frontier model wastes Token Factory budget, while routing everything to a 30B model risks malformed unified diffs, Python syntax errors, unclosed `<think>` blocks, or unsafe shell commands under prompt injection. **NemotronSpec** puts a drop-in OpenAI-compatible verification gateway and cost-aware cascade router in front of Nebius Token Factory's NVIDIA Nemotron model family.

### What It Does
1. **Drop-In OpenAI Gateway (`POST /v1/chat/completions`, `GET /v1/models`, `GET /metrics`, `GET /api/export/report`, `POST /api/reset-circuits`):** Any OpenAI SDK client or coding agent can point `base_url` at `http://127.0.0.1:8788/v1` with `model="cascade"` (supporting JSON, multi-entry OpenAI `tool_calls` arrays, and indexed `delta.tool_calls` + text SSE `stream: true`) to get automatic `Nano-30B -> Lightning -> Super-120B -> Ultra-550B` (and multimodal `Super-VL`) cascading with single-probe `RLock` thread-safe half-open circuit recovery, `X-Nemotron-*` audit headers, Prometheus spend/savings counters, strict `400` type/URL/chunked-transfer protection, and fail-closed `400`/`402`/`422` safety, budget, and contract enforcement.
2. **Deterministic AST, Schema & Safety Gates:** Validates JSON `required_keys` + `required_types` and **every** entry in native OpenAI `tool_calls` arrays, enforces tool allowlists and 2-pass URL-decoded POSIX/backslash diff path-traversal + `.env`/`.npmrc`/`id_rsa`/`.key` guards, normalizes Unicode/zero-width/homoglyph evasion + double-URL-decodes `%25XX`/`%XX` payloads + decodes inline standard and unpadded URL-safe (`-_`) base64 and JSON `\uXXXX` strings to block shell wipes / `base64 -d | sh` / container escapes / reverse shells / obfuscated cloud metadata SSRF (`169.254.169.254`, `0xa9fea9fe`, `::ffff:169.254.169.254`) / credential access (`/proc/self/environ`, `~/.ssh`) / destructive SQL, strips `<think>` blocks, and verifies unified diff `@@` headers, balanced brackets, and Python `ast.parse` syntax on `.py` patches.
3. **Zero-Dependency Token Factory Client + Offline Simulator:** Targets `https://api.tokenfactory.nebius.com/v1/` with exact `Decimal` cost accounting and Ultra-baseline savings attribution when `NEBIUS_API_KEY` is provided, and runs offline cleanly for reproducible CI/judging.
4. **Reproducible 12-Task Coding Benchmark & Local Studio:** Measures accuracy (`100.0%` cascade vs. `33.33%` `always-nano`), unsafe-command block rate, average hops, p95 latency, and `30.89%` USD cost savings vs. `always-ultra` in CLI JSON, exportable Markdown & JSON audit reports, and a live local web console with contract metadata, status-filtered audit traces, and circuit-breaker controls (`19/19` pytest incl. concurrent single-probe & 20-thread HTTP burst + headless Chrome E2E verified).

## Setup for Live Submission
1. Sign up on Nebius Token Factory and claim your hackathon `$25` credits.
2. Export `NEBIUS_API_KEY` in your local shell and run `python3 -m src.benchmark` + `python3 -m src.server --port 8788`.
3. Record a 2-minute walkthrough showing `100%` cascade pass rate vs. `always-nano` failures and cost savings vs. `always-ultra`.
