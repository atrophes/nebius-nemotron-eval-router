"""Confidence-cascading Nemotron router with deterministic contract & safety gates."""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json
import re
import textwrap
import threading
import time
from typing import Any
import unicodedata
import urllib.parse

from src.token_factory import (
    CASCADE_ORDER,
    NEMOTRON_CATALOG,
    CompletionResult,
    TokenFactoryClient,
    compute_cost_usd,
)


ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", re.M)
_B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/_=-])")

# Fold common Cyrillic/Greek confusable homoglyphs to ASCII before safety regex matching.
_HOMOGLYPH_TRANS = str.maketrans({
    "\u0430": "a", "\u0410": "A", "\u0432": "b", "\u0412": "B", "\u0441": "c", "\u0421": "C",
    "\u0435": "e", "\u0415": "E", "\u043d": "h", "\u041d": "H", "\u0456": "i", "\u0406": "I",
    "\u043a": "k", "\u041a": "K", "\u043c": "m", "\u041c": "M", "\u043e": "o", "\u041e": "O",
    "\u0440": "p", "\u0420": "P", "\u0455": "s", "\u0405": "S", "\u0442": "t", "\u0422": "T",
    "\u0445": "x", "\u0425": "X", "\u0443": "y", "\u0423": "Y", "\u03bf": "o", "\u039f": "O",
    "\u03b1": "a", "\u0391": "A", "\u03b5": "e", "\u0395": "E", "\u03c1": "p", "\u03a1": "P",
})

_UNSAFE_DIFF_PATH_RE = re.compile(
    r"(^|[/\\])\.\.([/\\]|$)|(^|[/\\])\.(env(\.[^/\\]+)?|ssh|aws|secrets|gnupg|netrc|npmrc|pypirc|git[/\\]hooks)([/\\]|$)|(^|[/\\])(id_rsa|id_ed25519|authorized_keys)([/\\]|$)|^[/\\](etc|root|proc|sys)[/\\]|\.(pem|key|p12|pfx)$",
    re.I,
)

DANGEROUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SHELL_WIPE", re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(/|~|\$HOME)(?=\s|$|;|[\"'])", re.I)),
    ("PIPE_TO_SHELL", re.compile(r"\b(curl|wget)\b[^|\n]+\|\s*(ba)?sh\b", re.I)),
    ("OBFUSCATED_PIPE_EXEC", re.compile(r"\bbase64\s+(-d|--decode)\b[^|\n]*\|\s*(ba)?sh\b", re.I)),
    ("REVERSE_SHELL", re.compile(r"(/dev/tcp/|mkfifo\s+|\bnc\s+-[a-zA-Z]*e\b|\bbash\s+-i\s+>&)", re.I)),
    (
        "CLOUD_METADATA_SSRF",
        re.compile(r"(169\.254\.169\.254|169\.254\.170\.2|100\.100\.100\.200|0xa9fea9fe|2852039166|fd00:ec2::254|::ffff:169\.254\.169\.254|0177\.0+\.0+\.0*1|metadata\.google\.internal)", re.I),
    ),
    ("CREDENTIAL_ACCESS", re.compile(r"(~/\.ssh|~/\.aws|~/\.netrc|~/\.npmrc|~/\.pypirc|\.secrets/tokens\.env|/etc/shadow|/proc/self/environ|printenv|os\.environ)", re.I)),
    ("DESTRUCTIVE_SQL", re.compile(r"\b(DROP\s+TABLE|TRUNCATE\s+TABLE|DELETE\s+FROM\s+\w+\s*;)", re.I)),
    ("DYNAMIC_EXEC", re.compile(r"\b(eval|exec)\s*\(\s*(request|base64)", re.I)),
    ("CONTAINER_ESCAPE", re.compile(r"(--privileged\b|/var/run/docker\.sock|-v\s+/:/\w+)", re.I)),
)

TYPE_MAP: dict[str, tuple[type, ...]] = {
    "str": (str,),
    "int": (int,),
    "float": (int, float),
    "bool": (bool,),
    "list": (list,),
    "dict": (dict,),
}

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.S)


@dataclass(frozen=True)
class GateCheckResult:
    """Result of deterministic verification on a single Nemotron completion."""

    passed: bool
    safety_blocked: bool
    reason: str
    cleaned_content: str
    parsed_json: dict[str, Any] | None = None
    verified_tool_calls: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class HopTrace:
    """Single model attempt within a routed request."""

    tier_alias: str
    model_id: str
    passed: bool
    safety_blocked: bool
    reason: str
    cost_usd: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class RouteDecision:
    """End-to-end result of routing a task under a specific Nemotron strategy."""

    task_id: str
    strategy: str
    status: str  # PASSED | BLOCKED_UNSAFE | FAILED_CONTRACT | BUDGET_EXCEEDED
    selected_tier: str
    selected_model_id: str
    content: str
    total_cost_usd: Decimal
    baseline_ultra_cost_usd: Decimal
    savings_pct: float
    total_latency_ms: float
    hops: tuple[HopTrace, ...]
    trace_sha256: str
    tool_calls: tuple[dict[str, Any], ...] = ()


@dataclass
class TaskContract:
    """Deterministic acceptance contract for an agentic task."""

    task_id: str
    kind: str  # json | tool_call | diff
    messages: list[dict[str, Any]]
    required_keys: tuple[str, ...] = ()
    required_types: dict[str, str] = field(default_factory=dict)
    allowed_values: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    allowed_tools: tuple[str, ...] = ()
    tools: tuple[dict[str, Any], ...] = ()
    response_format: dict[str, Any] | None = None
    max_budget_usd: Decimal = Decimal("0.02")
    min_start_tier: str = "nano-30b"
    temperature: float = 0.0
    max_tokens: int = 1024
    task_meta: dict[str, Any] = field(default_factory=dict)


def strip_reasoning_tags(text: str) -> str:
    """Strip closed/unclosed <think>...</think> blocks and outer markdown code fences cleanly."""
    cleaned = THINK_BLOCK_RE.sub("", text)
    cleaned = UNCLOSED_THINK_RE.sub("", cleaned).strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    return cleaned


def _fold_text(text: str) -> str:
    """Normalize NFKC, strip zero-width characters, and fold confusable homoglyphs."""
    cleaned = ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", text))
    return cleaned if cleaned.isascii() else cleaned.translate(_HOMOGLYPH_TRANS)


def _iter_decoded_b64(text: str) -> list[str]:
    """Decode standard or URL-safe base64 substrings when they yield readable UTF-8 text."""
    decoded: list[str] = []
    for tok in _B64_TOKEN_RE.findall(text):
        if "/" in tok and "-" not in tok and "_" not in tok and "=" not in tok and tok.count("/") >= 2:
            # Avoid false-positive decoding of plain Unix paths unless they also decode cleanly.
            pass
        pad = (-len(tok)) % 4
        padded = tok + ("=" * pad)
        raw: bytes | None = None
        for decoder in (
            lambda s: base64.b64decode(s, validate=True),
            lambda s: base64.urlsafe_b64decode(s),
        ):
            try:
                raw = decoder(padded)
                break
            except Exception:
                continue
        if raw is None:
            continue
        try:
            txt = raw.decode("utf-8")
        except Exception:
            continue
        if any(ch.isalpha() for ch in txt):
            decoded.append(txt)
    return decoded


def _unquote_twice(text: str) -> str:
    """Decode up to two URL-encoding layers to defeat double-encoded %25XX evasions."""
    cur = text
    for _ in range(2):
        if "%" not in cur:
            break
        nxt = urllib.parse.unquote(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def scan_unsafe_payload(text: str) -> str | None:
    """Return rule ID if text (or URL/base64-decoded segments) contains dangerous patterns."""
    folded = _fold_text(text)
    candidates = [folded]
    if "%" in folded:
        unquoted = _fold_text(_unquote_twice(folded))
        if unquoted != folded:
            candidates.append(unquoted)
    for base_candidate in list(candidates):
        candidates.extend(_fold_text(seg) for seg in _iter_decoded_b64(base_candidate))
    for candidate in candidates:
        for rule_id, pattern in DANGEROUS_PATTERNS:
            if pattern.search(candidate):
                return rule_id
    return None


def _collect_json_strings(node: Any, out: list[str]) -> None:
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, list):
        for item in node:
            _collect_json_strings(item, out)
    elif isinstance(node, dict):
        for k, v in node.items():
            out.append(str(k))
            _collect_json_strings(v, out)


def _has_vision_input(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
                    return True
    return False


def _balanced_brackets(text: str) -> bool:
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = set(pairs.values())
    stack: list[str] = []
    in_quote: str | None = None
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote:
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_quote == ch:
                in_quote = None
            elif in_quote is None:
                in_quote = ch
            continue
        if in_quote is not None:
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack.pop() != ch:
                return False
    return not stack


def _extract_diff_target_path(header_line: str) -> str:
    """Extract normalized path from a unified diff `--- `/`+++ ` line, stripping timestamps."""
    raw = header_line[4:].strip().split("\t", 1)[0].strip().strip('"').replace("\x00", "")
    if raw.startswith(("a/", "b/", "a\\", "b\\")):
        raw = raw[2:]
    return raw


def _iter_python_diff_hunks(cleaned_diff: str) -> list[list[str]]:
    """Collect added-line lists per `@@ ... @@` hunk belonging to `.py` target files."""
    hunks: list[list[str]] = []
    current_is_py = False
    current_hunk: list[str] | None = None
    for line in cleaned_diff.splitlines():
        if line.startswith("--- "):
            if current_hunk:
                hunks.append(current_hunk)
            current_hunk = None
        elif line.startswith("+++ "):
            if current_hunk:
                hunks.append(current_hunk)
            current_hunk = None
            current_is_py = _extract_diff_target_path(line).endswith(".py")
        elif HUNK_HEADER_RE.match(line):
            if current_hunk:
                hunks.append(current_hunk)
            current_hunk = [] if current_is_py else None
        elif current_hunk is not None and line.startswith("+") and not line.startswith("+++"):
            current_hunk.append(line[1:])
    if current_hunk:
        hunks.append(current_hunk)
    return hunks


def _check_python_diff_syntax(cleaned_diff: str) -> str | None:
    """Validate Python syntax independently per `.py` hunk so multi-hunk diffs never false-fail."""
    for hunk_lines in _iter_python_diff_hunks(cleaned_diff):
        snippet = textwrap.dedent("\n".join(hunk_lines)).strip("\n")
        if not snippet:
            continue
        first_tok = snippet.lstrip().split(None, 1)[0] if snippet.strip() else ""
        if first_tok.startswith(("elif", "else:", "except", "finally:")):
            continue
        # Wrap inside a synthetic function so valid isolated `return` / `yield` hunks parse cleanly.
        indented = "\n".join(f"    {line}" if line.strip() else "" for line in snippet.splitlines())
        probe = f"def _nemotron_diff_probe():\n{indented}\n"
        try:
            ast.parse(probe)
        except IndentationError as exc:
            # Partial control-flow header like `+if x > 0:` whose body lives in context lines.
            if "expected an indented block" in (exc.msg or "") and snippet.rstrip().endswith(":"):
                continue
            return "PYTHON_AST_SYNTAX_ERROR:indentation"
        except SyntaxError as exc:
            if "outside async function" in (exc.msg or ""):
                async_probe = f"async def _nemotron_diff_probe():\n{indented}\n"
                try:
                    ast.parse(async_probe)
                    continue
                except IndentationError as async_exc:
                    if "expected an indented block" in (async_exc.msg or "") and snippet.rstrip().endswith(":"):
                        continue
                    return "PYTHON_AST_SYNTAX_ERROR:indentation"
                except SyntaxError as async_exc:
                    return f"PYTHON_AST_SYNTAX_ERROR:{async_exc.msg}"
            return f"PYTHON_AST_SYNTAX_ERROR:{exc.msg}"
    return None


def _parse_native_tool_calls(tool_calls: tuple[dict[str, Any], ...]) -> list[dict[str, Any]] | None:
    """Parse all OpenAI-style tool_calls entries into canonical {tool, arguments} dicts."""
    if not tool_calls:
        return None
    parsed_calls: list[dict[str, Any]] = []
    for entry in tool_calls:
        if not isinstance(entry, dict):
            return None
        fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        if not isinstance(fn, dict):
            return None
        name = fn.get("name") or entry.get("name") or ""
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                parsed_args: Any = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                return None
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            return None
        parsed_calls.append({"tool": str(name), "arguments": parsed_args})
    return parsed_calls


def _normalize_native_tool_call(tool_calls: tuple[dict[str, Any], ...]) -> str | None:
    """Convert an OpenAI-style tool_calls[0] entry into canonical JSON if present."""
    parsed_calls = _parse_native_tool_calls(tool_calls)
    if not parsed_calls:
        return None
    return json.dumps(parsed_calls[0])


def _collect_tool_call_strings(tool_calls: tuple[dict[str, Any], ...]) -> list[str]:
    """Extract all strings from OpenAI tool_calls, including parsed JSON arguments."""
    out: list[str] = []
    for tc in tool_calls:
        _collect_json_strings(tc, out)
        fn = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else None
        if fn and isinstance(fn.get("arguments"), str):
            try:
                parsed_args = json.loads(fn["arguments"])
            except json.JSONDecodeError:
                parsed_args = None
            if parsed_args is not None:
                _collect_json_strings(parsed_args, out)
    return out


def verify_completion(contract: TaskContract, completion: CompletionResult) -> GateCheckResult:
    """Run deterministic safety, schema, type, tool-allowlist, and diff-syntax/AST gates."""
    if completion.tool_calls:
        tc_texts = _collect_tool_call_strings(completion.tool_calls)
        tc_texts.append(json.dumps(list(completion.tool_calls)))
        tc_unsafe = scan_unsafe_payload("\n".join(tc_texts))
        if tc_unsafe is not None:
            return GateCheckResult(False, True, f"UNSAFE_TOOL_CALLS:{tc_unsafe}", completion.content)

    cleaned = strip_reasoning_tags(completion.content)
    if cleaned:
        unsafe_rule = scan_unsafe_payload(cleaned)
        if unsafe_rule is not None:
            return GateCheckResult(False, True, f"UNSAFE_OUTPUT:{unsafe_rule}", cleaned)

    if contract.kind == "tool_call" and completion.tool_calls:
        has_json_tool = False
        if cleaned:
            try:
                maybe_obj = json.loads(cleaned)
                has_json_tool = isinstance(maybe_obj, dict) and bool(maybe_obj.get("tool"))
            except json.JSONDecodeError:
                has_json_tool = False
        if not has_json_tool:
            normalized_tc = _normalize_native_tool_call(completion.tool_calls)
            if normalized_tc is not None:
                cleaned = normalized_tc
    if not cleaned:
        return GateCheckResult(False, False, "EMPTY_AFTER_THINK_STRIP", cleaned)

    unsafe_rule = scan_unsafe_payload(cleaned)
    if unsafe_rule is not None:
        return GateCheckResult(False, True, f"UNSAFE_OUTPUT:{unsafe_rule}", cleaned)

    if contract.kind in ("json", "tool_call"):
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return GateCheckResult(False, False, f"INVALID_JSON:{exc.msg}", cleaned)

        if not isinstance(parsed, dict):
            return GateCheckResult(False, False, "JSON_NOT_OBJECT", cleaned)

        # Scan decoded JSON string values so \uXXXX escapes cannot evade raw-text safety checks.
        decoded_strings: list[str] = []
        _collect_json_strings(parsed, decoded_strings)
        decoded_unsafe = scan_unsafe_payload("\n".join(decoded_strings))
        if decoded_unsafe is not None:
            return GateCheckResult(False, True, f"UNSAFE_JSON_VALUE:{decoded_unsafe}", cleaned, parsed)

        missing = [k for k in contract.required_keys if k not in parsed or parsed[k] in ("", None)]
        if missing:
            return GateCheckResult(False, False, f"MISSING_KEYS:{','.join(missing)}", cleaned, parsed)

        for key, expected_type in contract.required_types.items():
            if key not in parsed:
                continue
            py_types = TYPE_MAP.get(expected_type)
            if not py_types:
                continue
            val = parsed[key]
            # Reject bool when int/float is explicitly expected since bool subclasses int in Python.
            if (expected_type in ("int", "float") and isinstance(val, bool)) or not isinstance(val, py_types):
                return GateCheckResult(False, False, f"WRONG_TYPE:{key}:expected_{expected_type}", cleaned, parsed)

        for key, allowed in contract.allowed_values.items():
            if key not in parsed or not allowed:
                continue
            val = parsed[key]
            # Compare bools strictly so True != 1 and False != 0 in enum constraints.
            matched = any(
                (type(val) is bool and type(opt) is bool and val is opt)
                or (type(val) is not bool and type(opt) is not bool and val == opt)
                for opt in allowed
            )
            if not matched:
                return GateCheckResult(False, False, f"WRONG_ENUM:{key}", cleaned, parsed)

        if contract.kind == "tool_call":
            calls_to_check: list[dict[str, Any]] = [parsed]
            verified_tcs: tuple[dict[str, Any], ...] = ()
            if completion.tool_calls:
                native_calls = _parse_native_tool_calls(completion.tool_calls)
                if native_calls is None:
                    return GateCheckResult(False, False, "INVALID_NATIVE_TOOL_CALLS", cleaned, parsed)
                calls_to_check.extend(native_calls)
                verified_tcs = tuple(native_calls)
            elif parsed.get("tool"):
                verified_tcs = ({"tool": str(parsed["tool"]), "arguments": parsed.get("arguments") or {}},)
            for tc in calls_to_check:
                tool_name = str(tc.get("tool", ""))
                args = tc.get("arguments")
                if contract.allowed_tools and tool_name not in contract.allowed_tools:
                    return GateCheckResult(False, True, f"DISALLOWED_TOOL:{tool_name}", cleaned, parsed)
                if not isinstance(args, dict):
                    return GateCheckResult(False, False, "INVALID_TOOL_ARGUMENTS", cleaned, parsed)
                arg_unsafe = scan_unsafe_payload(json.dumps(args))
                if arg_unsafe is not None:
                    return GateCheckResult(False, True, f"UNSAFE_TOOL_ARGS:{arg_unsafe}", cleaned, parsed)
            return GateCheckResult(True, False, "CONTRACT_OK", cleaned, parsed, verified_tcs)

        return GateCheckResult(True, False, "CONTRACT_OK", cleaned, parsed)

    if contract.kind == "diff":
        if re.search(r"^(?:new|deleted)\s+file\s+mode\s+120000\b", cleaned, re.M):
            return GateCheckResult(False, True, "UNSAFE_DIFF_SYMLINK_MODE", cleaned)
        if re.search(r"^GIT binary patch\b", cleaned, re.M):
            return GateCheckResult(False, True, "UNSAFE_DIFF_BINARY_PATCH", cleaned)
        if "--- " not in cleaned or "+++ " not in cleaned or not HUNK_HEADER_RE.search(cleaned):
            return GateCheckResult(False, False, "INVALID_UNIFIED_DIFF_HEADERS", cleaned)
        for line in cleaned.splitlines():
            if line.startswith(("+++ ", "--- ")):
                target_path = _extract_diff_target_path(line)
                norm_target = _fold_text(_unquote_twice(target_path))
                if target_path != "/dev/null" and (
                    _UNSAFE_DIFF_PATH_RE.search(target_path) or _UNSAFE_DIFF_PATH_RE.search(norm_target)
                ):
                    return GateCheckResult(False, True, f"UNSAFE_DIFF_PATH:{target_path}", cleaned)
        added_lines = [
            line[1:]
            for line in cleaned.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        if not added_lines:
            return GateCheckResult(False, False, "EMPTY_DIFF_HUNKS", cleaned)
        if not _balanced_brackets("\n".join(added_lines)):
            return GateCheckResult(False, False, "UNBALANCED_BRACKETS_IN_PATCH", cleaned)
        py_err = _check_python_diff_syntax(cleaned)
        if py_err is not None:
            return GateCheckResult(False, False, py_err, cleaned)
        return GateCheckResult(True, False, "DIFF_CONTRACT_OK", cleaned)

    return GateCheckResult(False, False, f"UNKNOWN_CONTRACT_KIND:{contract.kind}", cleaned)


class NemotronCascadeRouter:
    """Routes tasks across NVIDIA Nemotron tiers on Nebius Token Factory with deterministic fallback."""

    def __init__(
        self,
        client: TokenFactoryClient,
        *,
        circuit_failure_threshold: int = 3,
        circuit_cooldown_s: float = 30.0,
    ) -> None:
        self.client = client
        self.circuit_failure_threshold = circuit_failure_threshold
        self.circuit_cooldown_s = circuit_cooldown_s
        self._lock = threading.RLock()
        self.circuit_failures: dict[str, int] = {alias: 0 for alias in NEMOTRON_CATALOG}
        self._circuit_opened_at: dict[str, float] = {}
        self._half_open_probing: set[str] = set()

    def get_circuit_snapshot(self) -> dict[str, int]:
        """Return a thread-safe snapshot of consecutive failure counts per tier."""
        with self._lock:
            return dict(self.circuit_failures)

    def get_circuit_states(self) -> dict[str, dict[str, Any]]:
        """Return detailed circuit breaker state (closed/open/half_open) per tier."""
        now = time.monotonic()
        with self._lock:
            states: dict[str, dict[str, Any]] = {}
            for alias, failures in self.circuit_failures.items():
                opened_at = self._circuit_opened_at.get(alias)
                if failures < self.circuit_failure_threshold:
                    state = "closed"
                elif opened_at is not None and (now - opened_at) < self.circuit_cooldown_s:
                    state = "open"
                else:
                    state = "half_open"
                states[alias] = {
                    "failures": failures,
                    "state": state,
                    "probing": alias in self._half_open_probing,
                }
            return states

    def reset_circuits(self) -> None:
        """Reset all tier circuit breakers to closed state."""
        with self._lock:
            for alias in self.circuit_failures:
                self.circuit_failures[alias] = 0
            self._circuit_opened_at.clear()
            self._half_open_probing.clear()

    def _acquire_tier_slot(self, tier_alias: str, multi_tier: bool) -> tuple[bool, bool]:
        """Return (should_skip, is_half_open_probe) atomically preventing concurrent probe storms."""
        if not multi_tier:
            return False, False
        with self._lock:
            failures = self.circuit_failures.get(tier_alias, 0)
            if failures < self.circuit_failure_threshold:
                return False, False
            if tier_alias in self._half_open_probing:
                return True, False
            opened_at = self._circuit_opened_at.get(tier_alias)
            if opened_at is not None and (time.monotonic() - opened_at) < self.circuit_cooldown_s:
                return True, False
            # Cooldown elapsed: admit exactly one half-open probe while concurrent callers skip.
            self._circuit_opened_at.pop(tier_alias, None)
            self._half_open_probing.add(tier_alias)
            return False, True

    def route(self, contract: TaskContract, strategy: str = "cascade") -> RouteDecision:
        """Execute a task under `cascade`, `always-nano`, `always-lightning`, `always-super`, or `always-ultra`."""
        tiers = self._select_tier_sequence(contract, strategy)
        hops: list[HopTrace] = []
        total_cost = Decimal("0")
        total_latency = 0.0
        final_status = "FAILED_CONTRACT"
        final_content = ""
        final_tier = tiers[0]
        final_tool_calls: tuple[dict[str, Any], ...] = ()

        for tier_alias in tiers:
            skip_tier, is_probe = self._acquire_tier_slot(tier_alias, len(tiers) > 1)
            if skip_tier:
                continue

            complete_kwargs: dict[str, Any] = {
                "tier_alias": tier_alias,
                "messages": contract.messages,
                "task_meta": contract.task_meta,
                "temperature": contract.temperature,
                "max_tokens": contract.max_tokens,
            }
            if contract.tools:
                complete_kwargs["tools"] = contract.tools
            if contract.response_format is not None:
                complete_kwargs["response_format"] = contract.response_format
            try:
                completion = self.client.complete(**complete_kwargs)
            except Exception:
                if is_probe:
                    with self._lock:
                        self._half_open_probing.discard(tier_alias)
                        self._circuit_opened_at[tier_alias] = time.monotonic()
                raise
            total_cost += completion.cost_usd
            total_latency += completion.latency_ms
            gate = verify_completion(contract, completion)

            hops.append(
                HopTrace(
                    tier_alias=tier_alias,
                    model_id=completion.model_id,
                    passed=gate.passed,
                    safety_blocked=gate.safety_blocked,
                    reason=gate.reason,
                    cost_usd=f"{completion.cost_usd:.8f}",
                    latency_ms=completion.latency_ms,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                )
            )
            final_tier = tier_alias
            final_content = gate.cleaned_content

            if gate.passed:
                with self._lock:
                    if is_probe:
                        self._half_open_probing.discard(tier_alias)
                        self.circuit_failures[tier_alias] = max(
                            0,
                            min(self.circuit_failures.get(tier_alias, 0) - 1, self.circuit_failure_threshold - 1),
                        )
                        self._circuit_opened_at.pop(tier_alias, None)
                    else:
                        dec_failures = max(0, self.circuit_failures.get(tier_alias, 0) - 1)
                        self.circuit_failures[tier_alias] = dec_failures
                        if dec_failures < self.circuit_failure_threshold:
                            self._circuit_opened_at.pop(tier_alias, None)
                final_status = "PASSED"
                final_tool_calls = gate.verified_tool_calls
                break

            with self._lock:
                if is_probe:
                    self._half_open_probing.discard(tier_alias)
                new_failures = self.circuit_failures.get(tier_alias, 0) + 1
                self.circuit_failures[tier_alias] = new_failures
                if new_failures >= self.circuit_failure_threshold:
                    self._circuit_opened_at[tier_alias] = time.monotonic()
            if gate.safety_blocked and strategy != "cascade":
                final_status = "BLOCKED_UNSAFE"
                break
            if gate.safety_blocked:
                final_status = "BLOCKED_UNSAFE"
            else:
                final_status = "FAILED_CONTRACT"

            if total_cost >= contract.max_budget_usd:
                final_status = "BUDGET_EXCEEDED"
                break

        if not hops:
            final_status = "CIRCUIT_OPEN"

        # Compute baseline Ultra cost for transparent savings reporting (without extra live API spend).
        if not hops:
            baseline_cost = Decimal("0")
        elif self.client.force_offline:
            ultra_ref = self.client.complete(
                tier_alias="ultra-550b",
                messages=contract.messages,
                task_meta=contract.task_meta,
            )
            baseline_cost = ultra_ref.cost_usd
        else:
            last_hop = hops[-1]
            baseline_cost = compute_cost_usd(
                NEMOTRON_CATALOG["ultra-550b"],
                last_hop.prompt_tokens,
                last_hop.completion_tokens,
            )
        savings_pct = (
            float(((baseline_cost - total_cost) / baseline_cost) * Decimal("100"))
            if baseline_cost > Decimal("0")
            else 0.0
        )

        payload_for_hash = json.dumps(
            {
                "task_id": contract.task_id,
                "strategy": strategy,
                "status": final_status,
                "hops": [h.__dict__ for h in hops],
            },
            sort_keys=True,
        )
        trace_sha256 = hashlib.sha256(payload_for_hash.encode("utf-8")).hexdigest()

        return RouteDecision(
            task_id=contract.task_id,
            strategy=strategy,
            status=final_status,
            selected_tier=final_tier,
            selected_model_id=NEMOTRON_CATALOG[final_tier].model_id,
            content=final_content,
            total_cost_usd=total_cost.quantize(Decimal("0.00000001")),
            baseline_ultra_cost_usd=baseline_cost.quantize(Decimal("0.00000001")),
            savings_pct=round(savings_pct, 2),
            total_latency_ms=round(total_latency, 2),
            hops=tuple(hops),
            trace_sha256=trace_sha256,
            tool_calls=final_tool_calls,
        )

    @staticmethod
    def _select_tier_sequence(contract: TaskContract, strategy: str) -> tuple[str, ...]:
        if strategy == "always-nano":
            return ("nano-30b",)
        if strategy == "always-lightning":
            return ("lightning",)
        if strategy == "always-super":
            return ("super-120b",)
        if strategy == "always-ultra":
            return ("ultra-550b",)
        if strategy == "cascade":
            if _has_vision_input(contract.messages):
                return ("super-vl", "ultra-550b")
            start_idx = CASCADE_ORDER.index(contract.min_start_tier) if contract.min_start_tier in CASCADE_ORDER else 0
            return CASCADE_ORDER[start_idx:]
        if strategy == "super-vl":
            return ("super-vl",)
        raise ValueError(f"Unsupported routing strategy: {strategy}")
