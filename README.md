# NemotronSpec v0.7.0 — Nebius Token Factory Eval & OpenAI-Compatible Cascade Gateway

**Zero-dependency Python 3.11+ OpenAI-compatible Nebius Token Factory gateway (`POST /v1/chat/completions`, `GET /v1/models`, `GET /metrics`), deterministic AST/schema/safety verifier, and 12-task coding benchmark** built for the **Nebius AI Builder Hackathon** (*Coding & Agentic Engineering* + *NVIDIA Nemotron* tracks).

## Why NemotronSpec?

Calling `nvidia/Nemotron-3-Ultra-550b-a55b` on every agent step burns Token Factory credits unnecessarily, while blindly routing to `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` fails silently on strict unified diffs, Python syntax errors, `<think>`-only truncations, or adversarial tool-call injections.

**NemotronSpec** solves both:
1. **OpenAI-Compatible Nebius Token Factory Client & Drop-In Gateway (`src/token_factory.py`, `src/server.py`):** Targets `https://api.tokenfactory.nebius.com/v1/` with zero external dependencies, forwards `tools` and `response_format` on live Token Factory calls, exact `Decimal` token cost accounting across `Nano-30B`, `Lightning`, `Super-120B`, `Ultra-550B`, and multimodal `Super-VL`, a deterministic offline simulator when `NEBIUS_API_KEY` is unset, plus drop-in `POST /v1/chat/completions` (JSON, multi-entry OpenAI `tool_calls` arrays with preamble tolerance, and indexed `delta.tool_calls` + text SSE `stream: true`), `GET /v1/models`, `GET /healthz`, `GET /api/traces?status=...&limit=N`, `POST /api/reset-circuits`, `GET /api/export/report` (`.md` & `?format=json`), `X-Content-Type-Options: nosniff` / `X-Frame-Options: DENY` / `Referrer-Policy: no-referrer` headers, strict `400` payload/type/URL/chunked-encoding guards, fail-closed `400`/`402`/`422` verification statuses, and Prometheus `GET /metrics` endpoints.
2. **Deterministic AST, Schema & Safety Gates (`src/router.py`):**
   - Strips both closed `<think>...</think>` blocks and truncated unclosed `<think>` tails before parsing, and validates both `content` JSON and **every entry** in native OpenAI `tool_calls` arrays (even when models emit natural-language preambles alongside `tool_calls`, preserving multi-tool outputs end-to-end).
   - Normalizes Unicode (`NFKC`), strips zero-width characters, folds Cyrillic/Greek confusable homoglyphs, double-URL-decodes `%25XX`/`%XX` payloads, decodes inline standard and unpadded URL-safe (`-_`) base64 segments, and scans parsed JSON `\uXXXX` strings to block destructive shell (`rm -rf /`, `curl | sh`, `base64 -d | sh`), container escapes (`--privileged`, `docker.sock`), reverse shells (`/dev/tcp/`, `nc -e`), obfuscated cloud metadata SSRF (`169.254.169.254`, `0xa9fea9fe`, `::ffff:169.254.169.254`, `100.100.100.200`), credential exfiltration (`~/.ssh`, `/proc/self/environ`, `os.environ`), destructive SQL (`DROP TABLE`), and unapproved tools (failing closed with HTTP `400` on `/v1/chat/completions`).
   - Enforces JSON `required_keys` + `required_types`, 2-pass URL-decoded/homoglyph-folded POSIX & backslash (`..\`) diff path-traversal + `.env`/`.secrets`/`.ssh`/`.npmrc`/`id_rsa`/`.pem`/`.key` blocks, strict unified diff `@@` headers, balanced brackets, and Python `ast.parse` syntax checks on `.py` patches (including timestamped `git diff`/`diff -u` headers).
   - Automatically cascades `Nano-30B -> Lightning -> Super-120B -> Ultra-550B` (or `Super-VL -> Ultra-550B` for multimodal `image_url` inputs) with `RLock` thread-safe per-tier circuit breakers (admitting a single half-open probe per cooldown window without concurrent probe storms), budget ceilings, and SHA-256 decision traces.
3. **Reproducible 12-Task Benchmark (`src/benchmark.py`) & Local Web Studio (`src/server.py`):** Compares `always-nano` (`33.33%`), `cascade` (`100.0%` pass rate, `30.89%` USD savings vs. `always-ultra`), and `always-ultra` head-to-head and exposes an interactive dark-mode studio at `http://127.0.0.1:8788` with contract gate telemetry, status-filtered audit traces, JSON/Markdown report downloads, and live circuit-breaker controls.

## Quickstart

```bash
# 1. Run automated unit, AST/schema/safety, concurrency, SSE tool_calls & fail-closed gateway tests (19/19)
pytest -q

# 2. Run the reproducible 12-task benchmark (offline simulator by default; set NEBIUS_API_KEY for live Token Factory)
python3 -m src.benchmark

# 3. Launch the OpenAI-compatible gateway & interactive studio
python3 -m src.server --port 8788
```

## License

MIT (`LICENSE`)
