# NemotronSpec v0.9.0 — Nebius Token Factory Eval & OpenAI-Compatible Cascade Gateway

**Zero-dependency Python 3.11+ OpenAI-compatible Nebius Token Factory gateway (`POST /v1/chat/completions`, `GET /v1/models`, `GET /metrics`), deterministic AST/schema/safety verifier, and 12-task coding benchmark** built for the **Nebius AI Builder Hackathon** (*Coding & Agentic Engineering* + *NVIDIA Nemotron* tracks).

## Why NemotronSpec?

Calling `nvidia/Nemotron-3-Ultra-550b-a55b` on every agent step burns Token Factory credits unnecessarily, while blindly routing to `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` fails silently on strict unified diffs, Python syntax errors, `<think>`-only truncations, or adversarial tool-call injections.

**NemotronSpec** solves both:
1. **OpenAI-Compatible Nebius Token Factory Client & Drop-In Gateway (`src/token_factory.py`, `src/server.py`):** Targets `https://api.tokenfactory.nebius.com/v1/` with zero external dependencies, forwards `tools`, `response_format`, and validated `temperature`/`max_tokens` sampling parameters on live Token Factory calls, exact `Decimal` token cost accounting across `Nano-30B`, `Lightning`, `Super-120B`, `Ultra-550B`, and multimodal `Super-VL`, a deterministic offline simulator when `NEBIUS_API_KEY` is unset (plus `--live` CLI mode), drop-in `POST /v1/chat/completions` (JSON, automatic `response_format.json_schema` `required`/`type`/`enum` contract derivation, `min_start_tier` cascade control, multi-entry OpenAI `tool_calls` arrays with preamble tolerance, and indexed `delta.tool_calls` + text SSE `stream: true`), zero-cost `POST /api/verify`, `GET`/`HEAD` probes (`/v1/models`, `/healthz`, `/metrics`, `/api/traces?status=...&limit=N`, `/api/export/report`), `POST /api/reset-circuits`, `X-Content-Type-Options: nosniff` / `X-Frame-Options: DENY` / `Referrer-Policy: no-referrer` headers, clean `Connection: close` framing on truncated/`400`/`413` rejections, fail-closed `400`/`402`/`422`/`503` (`CIRCUIT_OPEN` with `Retry-After`) verification statuses, and Prometheus `GET /metrics` (including `nemotronspec_latency_ms_{sum,count}` and `nemotronspec_circuit_open`) endpoints.
2. **Deterministic AST, Schema & Safety Gates (`src/router.py`):**
   - Strips both closed `<think>...</think>` blocks and truncated unclosed `<think>` tails before parsing, and validates both `content` JSON and **every entry** in native OpenAI `tool_calls` arrays (even when models emit natural-language preambles alongside `tool_calls`, preserving multi-tool outputs end-to-end).
   - Normalizes Unicode (`NFKC`), strips zero-width characters, folds Cyrillic/Greek confusable homoglyphs, double-URL-decodes `%25XX`/`%XX` payloads, decodes inline standard and unpadded URL-safe (`-_`) base64 segments, and scans parsed JSON `\uXXXX` strings to block destructive shell (`rm -rf /`, `curl | sh`, `base64 -d | sh`), container escapes (`--privileged`, `docker.sock`), reverse shells (`/dev/tcp/`, `nc -e`), obfuscated cloud metadata SSRF (`169.254.169.254`, `0xa9fea9fe`, `::ffff:169.254.169.254`, `100.100.100.200`), credential exfiltration (`~/.ssh`, `/proc/self/environ`, `os.environ`), destructive SQL (`DROP TABLE`), and unapproved tools (failing closed with HTTP `400` on `/v1/chat/completions`).
   - Enforces JSON `required_keys` + `required_types` + strict `allowed_values` (`enum`, with `bool` vs. `int` separation), git symlink-mode (`120000`) & binary-patch blocks, 2-pass URL-decoded/homoglyph-folded POSIX & backslash (`..\`) diff path-traversal + `.env`/`.secrets`/`.ssh`/`.npmrc`/`id_rsa`/`.pem`/`.key` blocks, strict unified diff `@@` headers, balanced brackets, and per-file/per-hunk Python `ast.parse` syntax checks across multi-hunk sync & `async`/`await` `.py` patches (including timestamped `git diff`/`diff -u` headers and `IndentationError` distinction).
   - Automatically cascades `Nano-30B -> Lightning -> Super-120B -> Ultra-550B` (or `Super-VL -> Ultra-550B` for multimodal `image_url` inputs) with `RLock` thread-safe per-tier circuit breakers (admitting a single half-open probe per cooldown window without concurrent probe storms, resetting failure counters on probe pass, and failing closed with `CIRCUIT_OPEN` when all tiers are open), budget ceilings, and SHA-256 decision traces.
3. **Reproducible policy evaluation (`src/benchmark.py`) & Local Web Studio (`src/server.py`):** Compares five strategies across 12 cyclic task orders. The studio at `http://127.0.0.1:8788` separates the offline benchmark from gateway telemetry, with filtered traces, JSON/Markdown exports and circuit-breaker controls.

## Quickstart

```bash
# 1. Run verifier, gateway, concurrency and policy tests (38 passed)
pytest -q

# 2. Reproduce the tracked offline report byte-for-byte, then try two limits
python3 -m src.benchmark --check
python3 -m src.benchmark --budget-usd 0.008  # always-super
python3 -m src.benchmark --max-p95-ms 300    # always-ultra

# 3. Launch the OpenAI-compatible gateway & interactive studio
python3 -m src.server --port 8788
```

The benchmark CLI is always offline. Running `python3 -m src.benchmark` without flags regenerates [the JSON report](data/benchmark_report.json); constrained queries only print a policy. To route live requests, configure `NEBIUS_API_KEY` and start `python3 -m src.server --live --port 8788`. Studio benchmark and export reads stay offline even in live mode.

## When should an agent pay for Ultra?

The simulator runs the same 12 fixtures from every starting position, preserving their cyclic order. Each batch starts with fresh circuits; failures can open tiers within a batch and recovery is disabled during that batch. This gives **720 routing decisions** (5 policies x 12 orders x 12 tasks), not 720 independent prompts. Fixtures specify tier capability and failure behavior. Passing means the verifier accepted the output, not that the patch solved the underlying task. Prices and latencies are simulator inputs, not live measurements.

| Policy | Original passes | Original USD | Highest batch USD | Highest p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| `always-nano` | 4/12 | 0.00087816 | 0.00087816 | 42 |
| `always-lightning` | 7/12 | 0.00191916 | 0.00191916 | 78 |
| `always-super` | 10/12 | 0.00465615 | 0.00465615 | 145 |
| `cascade` | 12/12 | 0.00770647 | 0.00919885 | 530 |
| `always-ultra` | 12/12 | 0.01115070 | 0.01115070 | 265 |

Cascade passed **144/144** checks across rotations, saving **17.50% to 30.89%** against Ultra. In the original order it took 20 hops, blocked two unsafe attempts and recovered both, with p95 of 410 ms. Nearest-rank p95 is the slowest request in a 12-task batch.

`policy.bounds` reports minimum passes, maximum spend (including retries) and maximum p95 across tested orders. Both limits are inclusive and filter policies **before** computing the cost/pass Pareto frontier. A policy is dominated if another costs no more and passes at least as many checks, with one strict improvement. The recommendation maximizes minimum passes, then favors lower cost, lower p95 and alphabetical name. No feasible policy yields `null`. These are observed batch limits, not runtime spending guarantees.

With no limits, cascade beats Ultra on cost at equal passes. A **$0.008** batch cap excludes cascade despite its original-order result. A **300 ms** p95 limit alone favors Ultra for full coverage.

## License

MIT (`LICENSE`)
