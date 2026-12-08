#!/usr/bin/env python3
"""
Subagent Concurrency Stress-Test & Capacity Estimator for Qwen4-35B-A3B-FP8 on vLLM / LiteLLM.

Zero external pip dependencies: runs on standard Windows & Linux Python 3.10+ using only the
Python standard library (asyncio, concurrent.futures, http.client, json, ssl, urllib.parse).

Workflow:
  Step A: Verify GET /models and validate structured Qwen4 tool-call JSON (--tool-call-parser qwen4).
  Step B: Run a warmup request to populate vLLM's prefix cache (--enable-prefix-caching), then sweep
          configured concurrency levels (default: 1, 10, 32, 64) using streaming SSE with usage stats.
  Step C: Compute a 5B-15B total tokens/day scaling & monthly cost estimator from peak measured
          aggregate output tok/s on a single RTX PRO 6000 card.

Example:
  python benchmark_subagents.py --base-url http://127.0.0.1:8000/v1 --api-key sk-your-key
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import http.client
import json
import math
import os
import socket
import ssl
import statistics
import sys
import time
from typing import Any, Iterator
import urllib.parse


# Pricing & workload constants for Step C (RTX PRO 6000 96GB on Packet.ai)
HOURLY_RATE_USD = 0.76
HOURS_PER_MONTH_8H = 176  # 8 hours/day * 22 workdays/month
MONTHLY_COST_8H_USD = HOURLY_RATE_USD * HOURS_PER_MONTH_8H  # $133.76/card/mo
MONTHLY_COST_FLAT_24X7_USD = 399.00
SECONDS_PER_8H_DAY = 8 * 3600  # 28,800 s
SECONDS_PER_24H_DAY = 24 * 3600  # 86,400 s
TARGET_DAILY_TOTAL_TOKENS = (5_000_000_000, 10_000_000_000, 15_000_000_000)


@dataclass
class EndpointConfig:
    base_url: str
    scheme: str
    host: str
    port: int
    base_path: str
    api_key: str
    timeout: float
    insecure: bool


@dataclass
class RequestResult:
    request_id: int
    ok: bool
    http_status: int | None = None
    error: str | None = None
    ttft_s: float | None = None
    total_s: float = 0.0
    decode_s: float | None = None
    decode_tok_s: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int = 0
    cached_prompt_tokens: int | None = None
    used_usage_stats: bool = False
    finish_reason: str | None = None


@dataclass
class ConcurrencySummary:
    concurrency: int
    total_requests: int
    ok_count: int
    error_count: int
    wall_time_s: float
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    decode_median_tok_s: float | None
    agg_output_tok_s: float
    total_output_tokens: int
    avg_prompt_tokens: float | None
    avg_cached_tokens: float | None
    cache_hit_pct: float | None
    errors: dict[str, int] = field(default_factory=dict)


def configure_stdio() -> None:
    """Ensure Windows consoles never crash on Unicode characters."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def parse_endpoint(base_url: str, api_key: str, timeout: float, insecure: bool) -> EndpointConfig:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "http://" + cleaned
    parts = urllib.parse.urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {scheme!r}")
    if not parts.hostname:
        raise ValueError(f"Invalid --base-url (missing hostname): {base_url!r}")
    port = parts.port or (443 if scheme == "https" else 80)
    base_path = parts.path.rstrip("/")
    return EndpointConfig(
        base_url=cleaned,
        scheme=scheme,
        host=parts.hostname,
        port=port,
        base_path=base_path,
        api_key=api_key,
        timeout=timeout,
        insecure=insecure,
    )


def make_connection(cfg: EndpointConfig) -> http.client.HTTPConnection:
    if cfg.scheme == "https":
        context = (
            ssl._create_unverified_context()
            if cfg.insecure
            else ssl.create_default_context()
        )
        return http.client.HTTPSConnection(
            cfg.host,
            cfg.port,
            timeout=cfg.timeout,
            context=context,
        )
    return http.client.HTTPConnection(cfg.host, cfg.port, timeout=cfg.timeout)


def build_headers(cfg: EndpointConfig, accept_sse: bool = False) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if accept_sse else "application/json",
        "Connection": "close",
        "User-Agent": "packet-qwen4-benchmark/1.0",
    }
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    return headers


def http_json_request(
    cfg: EndpointConfig,
    method: str,
    rel_path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any] | None, str]:
    """Perform a synchronous JSON HTTP/HTTPS request using stdlib http.client."""
    full_path = f"{cfg.base_path}{rel_path}"
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = build_headers(cfg, accept_sse=False)
    conn = make_connection(cfg)
    try:
        conn.request(method, full_path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        parsed: dict[str, Any] | None = None
        if raw.strip():
            try:
                loaded = json.loads(raw)
                if isinstance(loaded, dict):
                    parsed = loaded
            except json.JSONDecodeError:
                parsed = None
        return resp.status, parsed, raw
    finally:
        conn.close()


def iter_sse_lines(resp: http.client.HTTPResponse) -> Iterator[str]:
    """
    Yield decoded SSE lines immediately as chunks arrive without waiting for large buffers
    or falling back to byte-by-byte read(1) on chunked transfer encoding.
    """
    buf = bytearray()
    read_chunk = getattr(resp, "read1", None) or resp.read
    while True:
        chunk = read_chunk(4096)
        if not chunk:
            break
        buf.extend(chunk)
        while True:
            nl_idx = buf.find(b"\n")
            if nl_idx == -1:
                break
            raw_line = bytes(buf[:nl_idx])
            del buf[: nl_idx + 1]
            yield raw_line.decode("utf-8", errors="replace").rstrip("\r")
    if buf:
        yield bytes(buf).decode("utf-8", errors="replace").rstrip("\r")


def extract_cached_tokens(usage: dict[str, Any]) -> int | None:
    """Extract cached prompt token count across OpenAI, vLLM, and LiteLLM response shapes."""
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached = details.get("cached_tokens")
        if isinstance(cached, int):
            return cached
    for key in ("cached_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens"):
        val = usage.get(key)
        if isinstance(val, int):
            return val
    return None


def build_shared_prefix(target_chars: int) -> str:
    """
    Generate a realistic, deterministic multi-module codebase & engineering context of
    approximately `target_chars` characters so vLLM prefix caching is exercised identically
    across warmup and every concurrent subagent worker.
    """
    if target_chars <= 0:
        return (
            "You are a senior software engineering subagent. Provide concise, production-ready "
            "code and technical analysis without unnecessary filler."
        )

    header = (
        "You are an autonomous coding subagent operating on the `acme-commerce-platform` monorepo.\n"
        "Follow all architectural invariants below strictly:\n"
        "1. Python 3.12 services use strict type annotations, dataclasses/Pydantic v2, and structured JSON logging.\n"
        "2. All external I/O must enforce explicit connect/read timeouts, bounded exponential backoff with jitter,\n"
        "   and idempotency keys on mutating calls.\n"
        "3. SQL queries must be parameterized; never interpolate user input into SQL or shell commands.\n"
        "4. Maintain backwards-compatible REST/JSON schemas unless a versioned `/v2` route is specified.\n"
        "5. Keep unit tests deterministic with injected clocks and in-memory fakes.\n\n"
        "=== SHARED REPOSITORY INDEX & MODULE CONTRACTS ===\n"
    )
    parts = [header]
    total_len = len(header)
    module_idx = 1

    domains = (
        ("auth", "JWT validation, key rotation, RBAC policy evaluation, session revocation"),
        ("billing", "Invoice ledger, idempotent Stripe webhooks, proration, tax calculation"),
        ("orders", "Order state machine, inventory reservation saga, fulfillment dispatch"),
        ("search", "Hybrid lexical/vector catalog indexing, query rewrite, facet aggregation"),
        ("telemetry", "OpenTelemetry spans, Prometheus RED metrics, anomaly alert routing"),
        ("workers", "Async task queue, dead-letter replay, tenant rate-limit token buckets"),
    )

    while total_len < target_chars:
        domain, responsibility = domains[(module_idx - 1) % len(domains)]
        block = (
            f"\n[Module {module_idx:03d}] services/{domain}/module_{module_idx:03d}.py\n"
            f"Responsibility: {responsibility}\n"
            f"Public API: `execute_{domain}_{module_idx:03d}(ctx: RequestContext, payload: CommandV1) -> ResultV1`\n"
            f"Invariants:\n"
            f"  - Validates tenant_id, correlation_id, and schema_version == 1 before side effects.\n"
            f"  - Emits metric `{domain}.module_{module_idx:03d}.latency_ms` and structured audit log.\n"
            f"  - Retries transient 429/502/503 errors up to 3 attempts (base=150ms, cap=2000ms, full jitter).\n"
            f"  - Enforces per-tenant concurrency quota via Redis Lua script `acquire_slot_{domain}`.\n"
            f"  - Error codes: E_{domain.upper()}_{module_idx:03d}_INVALID, E_{domain.upper()}_{module_idx:03d}_TIMEOUT, "
            f"E_{domain.upper()}_{module_idx:03d}_CONFLICT.\n"
        )
        parts.append(block)
        total_len += len(block)
        module_idx += 1

    full_text = "".join(parts)
    if len(full_text) > target_chars:
        full_text = full_text[:target_chars]
    return full_text


SUBAGENT_TASKS = (
    "Refactor `services/auth/module_001.py` to add bounded JWKS cache refresh with single-flight locking. Output concise Python code and 3 edge-case unit tests.",
    "Write a thread-safe token-bucket rate limiter helper for `services/workers/module_006.py` with injected monotonic clock and unit tests.",
    "Audit `services/billing/module_002.py` webhook handler for duplicate delivery race conditions and provide an idempotent PostgreSQL UPSERT patch.",
    "Implement a deterministic exponential backoff with full jitter utility for `services/orders/module_003.py` and explain retryable vs non-retryable HTTP codes.",
    "Design a structured OpenTelemetry span decorator for `services/telemetry/module_005.py` that records error codes without leaking PII or auth headers.",
    "Optimize facet aggregation in `services/search/module_004.py` to avoid O(N^2) merges under high-cardinality category filters; provide Python implementation.",
    "Write a migration checklist and dual-write adapter for evolving `CommandV1` to `CommandV2` in `services/orders/module_009.py` with zero downtime.",
    "Implement a circuit breaker state machine (CLOSED/OPEN/HALF_OPEN) for downstream calls in `services/billing/module_008.py` with clear transition invariants.",
)


def build_user_prompt(worker_id: int, concurrency: int) -> str:
    task = SUBAGENT_TASKS[worker_id % len(SUBAGENT_TASKS)]
    return (
        f"[Subagent Run c={concurrency} worker={worker_id + 1:02d}] "
        f"{task} Keep your response dense, actionable, and self-contained."
    )


def stream_chat_completion(
    cfg: EndpointConfig,
    model: str,
    shared_prefix: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    request_id: int,
) -> RequestResult:
    """Execute one streaming SSE chat completion request and record timing/token stats."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": shared_prefix},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = build_headers(cfg, accept_sse=True)
    full_path = f"{cfg.base_path}/chat/completions"

    req_t0 = time.perf_counter()
    first_token_t: float | None = None
    non_empty_chunks = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    finish_reason: str | None = None

    conn = make_connection(cfg)
    try:
        conn.request("POST", full_path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            err_body = resp.read(1024).decode("utf-8", errors="replace").strip()
            total_s = time.perf_counter() - req_t0
            snippet = " ".join(err_body.split())[:220]
            return RequestResult(
                request_id=request_id,
                ok=False,
                http_status=status,
                error=f"HTTP {status}: {snippet or resp.reason}",
                total_s=total_s,
            )

        for line in iter_sse_lines(resp):
            stripped = line.strip()
            if not stripped or stripped.startswith(":"):
                continue
            if not stripped.startswith("data:"):
                continue
            data_str = stripped[5:].strip()
            if not data_str:
                continue
            if data_str == "[DONE]":
                break

            try:
                event = json.loads(data_str)
            except json.JSONDecodeError as exc:
                total_s = time.perf_counter() - req_t0
                return RequestResult(
                    request_id=request_id,
                    ok=False,
                    http_status=status,
                    error=f"Invalid SSE JSON chunk: {exc}",
                    total_s=total_s,
                )

            if not isinstance(event, dict):
                continue

            if "error" in event and event["error"]:
                total_s = time.perf_counter() - req_t0
                err_obj = event["error"]
                err_msg = (
                    err_obj.get("message", str(err_obj))
                    if isinstance(err_obj, dict)
                    else str(err_obj)
                )
                return RequestResult(
                    request_id=request_id,
                    ok=False,
                    http_status=status,
                    error=f"Stream error: {err_msg[:220]}",
                    total_s=total_s,
                )

            usage = event.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
                extracted_cached = extract_cached_tokens(usage)
                if extracted_cached is not None:
                    cached_tokens = extracted_cached

            choices = event.get("choices")
            if isinstance(choices, list) and choices:
                choice0 = choices[0]
                if isinstance(choice0, dict):
                    if choice0.get("finish_reason"):
                        finish_reason = str(choice0["finish_reason"])
                    delta = choice0.get("delta")
                    if isinstance(delta, dict):
                        has_token = bool(
                            delta.get("content")
                            or delta.get("reasoning_content")
                            or delta.get("reasoning")
                            or delta.get("tool_calls")
                        )
                        if has_token:
                            if first_token_t is None:
                                first_token_t = time.perf_counter()
                            non_empty_chunks += 1

        req_t1 = time.perf_counter()
        total_s = req_t1 - req_t0
        used_usage = completion_tokens is not None and completion_tokens > 0
        output_tokens = completion_tokens if used_usage else non_empty_chunks

        ttft_s: float | None = None
        decode_s: float | None = None
        decode_tok_s: float | None = None
        if first_token_t is not None:
            ttft_s = first_token_t - req_t0
            decode_s = max(req_t1 - first_token_t, 0.0)
            if output_tokens > 1 and decode_s > 0:
                decode_tok_s = (output_tokens - 1) / decode_s
            elif output_tokens >= 1 and total_s > 0:
                decode_tok_s = output_tokens / total_s

        if output_tokens == 0:
            return RequestResult(
                request_id=request_id,
                ok=False,
                http_status=status,
                error="Empty completion (0 output tokens received)",
                ttft_s=ttft_s,
                total_s=total_s,
                prompt_tokens=prompt_tokens,
                cached_prompt_tokens=cached_tokens,
                finish_reason=finish_reason,
            )

        return RequestResult(
            request_id=request_id,
            ok=True,
            http_status=status,
            ttft_s=ttft_s,
            total_s=total_s,
            decode_s=decode_s,
            decode_tok_s=decode_tok_s,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            cached_prompt_tokens=cached_tokens,
            used_usage_stats=used_usage,
            finish_reason=finish_reason,
        )
    except (socket.timeout, TimeoutError):
        return RequestResult(
            request_id=request_id,
            ok=False,
            error=f"Timeout after {cfg.timeout:.1f}s",
            total_s=time.perf_counter() - req_t0,
        )
    except (http.client.HTTPException, OSError, ssl.SSLError) as exc:
        return RequestResult(
            request_id=request_id,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            total_s=time.perf_counter() - req_t0,
        )
    finally:
        conn.close()


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile (0 <= p <= 100) without external deps."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[int(k)]
    frac = k - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def step_a_verify_models(cfg: EndpointConfig, expected_model: str) -> tuple[bool, list[str]]:
    print("\n" + "=" * 78)
    print("STEP A.1: VERIFY /models ENDPOINT")
    print("=" * 78)
    t0 = time.perf_counter()
    try:
        status, data, raw = http_json_request(cfg, "GET", "/models")
    except (http.client.HTTPException, OSError, ssl.SSLError) as exc:
        print(f"[FAIL] Could not reach {cfg.base_url}/models -> {type(exc).__name__}: {exc}")
        return False, []

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if status != 200 or not isinstance(data, dict):
        snippet = " ".join(raw.split())[:240]
        print(f"[FAIL] GET /models returned HTTP {status} in {elapsed_ms:.0f}ms: {snippet}")
        return False, []

    models_raw = data.get("data")
    model_ids: list[str] = []
    if isinstance(models_raw, list):
        for item in models_raw:
            if isinstance(item, dict) and item.get("id"):
                model_ids.append(str(item["id"]))

    print(f"[PASS] GET /models HTTP 200 ({elapsed_ms:.0f}ms) | Models exposed: {len(model_ids)}")
    for mid in model_ids[:10]:
        marker = "  <-- target" if mid == expected_model else ""
        print(f"       - {mid}{marker}")
    if len(model_ids) > 10:
        print(f"       ... and {len(model_ids) - 10} more")

    if model_ids and expected_model not in model_ids:
        print(
            f"[WARN] Requested --model {expected_model!r} was not listed in /models. "
            f"If querying LiteLLM, pass --model qwen4-35b (or check served model name)."
        )
    return True, model_ids


def step_a_tool_call_test(cfg: EndpointConfig, model: str) -> bool:
    print("\n" + "=" * 78)
    print("STEP A.2: QWEN4 TOOL-CALL JSON VALIDATION (--tool-call-parser qwen4)")
    print("=" * 78)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_codebase",
                "description": (
                    "Search source files in the repository by regex pattern, directory path, "
                    "and optional file glob filter."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Regex or literal symbol name to search for.",
                        },
                        "path": {
                            "type": "string",
                            "description": "Relative directory path to search within.",
                        },
                        "file_glob": {
                            "type": "string",
                            "description": "File glob filter such as '*.py' or '*.ts'.",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of matches to return.",
                        },
                    },
                    "required": ["query", "path"],
                },
            },
        }
    ]

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a coding assistant with tools. When asked to inspect code, "
                    "invoke the appropriate tool immediately instead of guessing."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Use search_codebase to locate `verify_jwt_token` inside `services/auth` "
                    "for `*.py` files, limiting results to 20 matches."
                ),
            },
        ],
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": False,
    }

    t0 = time.perf_counter()
    try:
        status, data, raw = http_json_request(cfg, "POST", "/chat/completions", payload)
    except (http.client.HTTPException, OSError, ssl.SSLError) as exc:
        print(f"[FAIL] Tool-call test network error: {type(exc).__name__}: {exc}")
        return False

    elapsed_s = time.perf_counter() - t0
    if status != 200 or not isinstance(data, dict):
        snippet = " ".join(raw.split())[:280]
        print(f"[FAIL] Tool-call request returned HTTP {status} ({elapsed_s:.2f}s): {snippet}")
        print(
            "       Hint: Verify vLLM was started with --enable-auto-tool-choice "
            "--tool-call-parser qwen4"
        )
        return False

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        print(f"[FAIL] No choices returned in tool-call response ({elapsed_s:.2f}s).")
        return False

    choice0 = choices[0]
    message = choice0.get("message") or {}
    finish_reason = choice0.get("finish_reason")
    content = message.get("content") or ""
    tool_calls = message.get("tool_calls") or []

    if "<tool_call>" in content or "</tool_call>" in content:
        print(
            "[FAIL] Raw <tool_call> markup leaked into message.content instead of structured "
            "`tool_calls`!"
        )
        print(f"       content snippet: {content[:240]!r}")
        print(
            "       Hint: Check vLLM --enable-auto-tool-choice and --tool-call-parser qwen4 "
            "(or vLLM version support)."
        )
        return False

    if not isinstance(tool_calls, list) or not tool_calls:
        print(
            f"[FAIL] Model did not emit structured `tool_calls` (finish_reason={finish_reason!r}, "
            f"latency={elapsed_s:.2f}s)."
        )
        if content:
            print(f"       content snippet: {content[:240]!r}")
        return False

    tc0 = tool_calls[0]
    fn = tc0.get("function") if isinstance(tc0, dict) else None
    fn_name = fn.get("name") if isinstance(fn, dict) else None
    raw_args = fn.get("arguments") if isinstance(fn, dict) else None

    if fn_name != "search_codebase":
        print(f"[FAIL] Unexpected tool name: {fn_name!r} (expected 'search_codebase').")
        return False

    if isinstance(raw_args, dict):
        parsed_args = raw_args
    elif isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            print(f"[FAIL] Malformed JSON in tool_calls[0].function.arguments: {exc}")
            print(f"       raw arguments: {raw_args!r}")
            return False
    else:
        print(f"[FAIL] Missing or invalid arguments field: {raw_args!r}")
        return False

    if not isinstance(parsed_args, dict):
        print(f"[FAIL] Parsed tool arguments is not a JSON object: {parsed_args!r}")
        return False

    missing_required = [k for k in ("query", "path") if k not in parsed_args]
    if missing_required:
        print(
            f"[WARN] Valid JSON tool call emitted, but missing required schema keys: "
            f"{missing_required}"
        )
        print(f"       parsed arguments: {json.dumps(parsed_args)}")
        return True

    print(
        f"[PASS] Clean structured tool call parsed in {elapsed_s:.2f}s "
        f"(finish_reason={finish_reason!r})"
    )
    print(f"       function : {fn_name}")
    print(f"       arguments: {json.dumps(parsed_args)}")
    return True


async def run_concurrency_level(
    cfg: EndpointConfig,
    model: str,
    shared_prefix: str,
    concurrency: int,
    max_tokens: int,
    temperature: float,
) -> ConcurrencySummary:
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        batch_t0 = time.perf_counter()
        tasks = [
            loop.run_in_executor(
                executor,
                stream_chat_completion,
                cfg,
                model,
                shared_prefix,
                build_user_prompt(idx, concurrency),
                max_tokens,
                temperature,
                idx,
            )
            for idx in range(concurrency)
        ]
        results: list[RequestResult] = await asyncio.gather(*tasks)
        wall_time_s = max(time.perf_counter() - batch_t0, 1e-6)

    ok_results = [r for r in results if r.ok]
    err_results = [r for r in results if not r.ok]

    ttfts = [r.ttft_s for r in ok_results if r.ttft_s is not None]
    decodes = [r.decode_tok_s for r in ok_results if r.decode_tok_s is not None]
    prompts = [r.prompt_tokens for r in ok_results if r.prompt_tokens is not None]
    cached = [r.cached_prompt_tokens for r in ok_results if r.cached_prompt_tokens is not None]

    total_output_tokens = sum(r.output_tokens for r in ok_results)
    agg_output_tok_s = total_output_tokens / wall_time_s if ok_results else 0.0

    avg_prompt = statistics.mean(prompts) if prompts else None
    avg_cached = statistics.mean(cached) if cached else None
    cache_hit_pct = (
        (avg_cached / avg_prompt) * 100.0
        if (avg_cached is not None and avg_prompt and avg_prompt > 0)
        else None
    )

    error_counts: dict[str, int] = {}
    for err in err_results:
        msg = err.error or "Unknown error"
        error_counts[msg] = error_counts.get(msg, 0) + 1

    return ConcurrencySummary(
        concurrency=concurrency,
        total_requests=concurrency,
        ok_count=len(ok_results),
        error_count=len(err_results),
        wall_time_s=wall_time_s,
        ttft_p50_s=percentile(ttfts, 50.0),
        ttft_p95_s=percentile(ttfts, 95.0),
        decode_median_tok_s=statistics.median(decodes) if decodes else None,
        agg_output_tok_s=agg_output_tok_s,
        total_output_tokens=total_output_tokens,
        avg_prompt_tokens=avg_prompt,
        avg_cached_tokens=avg_cached,
        cache_hit_pct=cache_hit_pct,
        errors=error_counts,
    )


def fmt_opt(val: float | None, fmt: str, fallback: str = "N/A") -> str:
    return format(val, fmt) if val is not None else fallback


def fmt_tokens_human(num: float) -> str:
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    if num >= 1e6:
        return f"{num / 1e6:.1f}M"
    if num >= 1e3:
        return f"{num / 1e3:.1f}K"
    return f"{num:.0f}"


def print_benchmark_table(summaries: list[ConcurrencySummary]) -> None:
    print("\n" + "=" * 104)
    print("STEP B: CONCURRENCY SWEEP RESULTS")
    print("=" * 104)
    header = (
        f"{'Conc':>4} | {'OK/Err':>7} | {'Wall(s)':>7} | {'TTFT p50':>8} | {'TTFT p95':>8} | "
        f"{'Med Dec':>10} | {'Agg Out':>11} | {'Cached Prompt':>18}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        ok_err = f"{s.ok_count}/{s.error_count}"
        ttft50 = fmt_opt(s.ttft_p50_s, ".2f") + "s" if s.ttft_p50_s is not None else "N/A"
        ttft95 = fmt_opt(s.ttft_p95_s, ".2f") + "s" if s.ttft_p95_s is not None else "N/A"
        med_dec = (
            f"{s.decode_median_tok_s:.1f} t/s" if s.decode_median_tok_s is not None else "N/A"
        )
        agg_out = f"{s.agg_output_tok_s:.1f} t/s"
        if s.avg_cached_tokens is not None and s.cache_hit_pct is not None:
            cached_str = f"{s.avg_cached_tokens:.0f} ({s.cache_hit_pct:.0f}%)"
        elif s.avg_cached_tokens is not None:
            cached_str = f"{s.avg_cached_tokens:.0f} tok"
        else:
            cached_str = "not reported"
        print(
            f"{s.concurrency:>4} | {ok_err:>7} | {s.wall_time_s:>7.2f} | {ttft50:>8} | {ttft95:>8} | "
            f"{med_dec:>10} | {agg_out:>11} | {cached_str:>18}"
        )

    any_errors = [s for s in summaries if s.errors]
    if any_errors:
        print("\nError Breakdown:")
        for s in any_errors:
            for msg, count in s.errors.items():
                print(f"  [c={s.concurrency}] x{count}: {msg}")


def print_scaling_estimator(summaries: list[ConcurrencySummary]) -> None:
    print("\n" + "=" * 96)
    print("STEP C: 5B-15B TOKENS/DAY SCALING & COST ESTIMATOR (SINGLE RTX PRO 6000 BASELINE)")
    print("=" * 96)

    valid = [s for s in summaries if s.ok_count > 0 and s.agg_output_tok_s > 0]
    if not valid:
        print("[SKIP] No successful streaming runs produced output tokens; cannot estimate scaling.")
        return

    peak = max(valid, key=lambda s: s.agg_output_tok_s)
    peak_tps = peak.agg_output_tok_s

    card_out_8h = peak_tps * SECONDS_PER_8H_DAY
    card_out_24h = peak_tps * SECONDS_PER_24H_DAY

    print(
        f"Peak measured aggregate output : {peak_tps:,.1f} tok/s "
        f"(achieved at concurrency={peak.concurrency}, TTFT p95={fmt_opt(peak.ttft_p95_s, '.2f')}s)"
    )
    print(
        f"1-card output capacity         : {fmt_tokens_human(card_out_8h)}/day (8h workday) | "
        f"{fmt_tokens_human(card_out_24h)}/day (24/7)"
    )
    print(
        f"1-card total-token equiv @ 10% : {fmt_tokens_human(card_out_8h / 0.10)}/day (8h)       | "
        f"{fmt_tokens_human(card_out_24h / 0.10)}/day (24/7)"
    )
    print(
        f"1-card total-token equiv @  5% : {fmt_tokens_human(card_out_8h / 0.05)}/day (8h)       | "
        f"{fmt_tokens_human(card_out_24h / 0.05)}/day (24/7)"
    )
    print(
        f"Pricing assumptions            : On-Demand 8h/day = ${HOURLY_RATE_USD:.2f}/hr x "
        f"{HOURS_PER_MONTH_8H}h = ${MONTHLY_COST_8H_USD:.2f}/card/mo | "
        f"Flat 24/7 = ${MONTHLY_COST_FLAT_24X7_USD:.0f}/card/mo"
    )

    print("\nPrimary Estimate (Assuming 10% Output Ratio = 90% Input/Cached + 10% Generated Output):")
    header = (
        f"{'Daily Total':>11} | {'Daily Output':>12} | "
        f"{'8h/day Cards & $/mo':>24} | {'24/7 Flat Cards & $/mo':>24} | {'Lower Cost':>10}"
    )
    print(header)
    print("-" * len(header))
    for total_daily in TARGET_DAILY_TOTAL_TOKENS:
        out_daily = total_daily * 0.10
        cards_8h = max(1, math.ceil(out_daily / card_out_8h))
        cost_8h = cards_8h * MONTHLY_COST_8H_USD
        cards_24h = max(1, math.ceil(out_daily / card_out_24h))
        cost_24h = cards_24h * MONTHLY_COST_FLAT_24X7_USD
        winner = "8h/day" if cost_8h <= cost_24h else "24/7 flat"
        print(
            f"{fmt_tokens_human(total_daily):>11} | {fmt_tokens_human(out_daily):>12} | "
            f"{cards_8h:>3}x  (${cost_8h:>9,.2f}/mo) | "
            f"{cards_24h:>3}x  (${cost_24h:>9,.2f}/mo) | {winner:>10}"
        )

    print(
        "\nNote - Heavy Prefix-Cached Coding Agents (5% Output Ratio = 95% Input/Cached + 5% Output):"
    )
    for total_daily in TARGET_DAILY_TOTAL_TOKENS:
        out_daily_5 = total_daily * 0.05
        cards_8h_5 = max(1, math.ceil(out_daily_5 / card_out_8h))
        cost_8h_5 = cards_8h_5 * MONTHLY_COST_8H_USD
        cards_24h_5 = max(1, math.ceil(out_daily_5 / card_out_24h))
        cost_24h_5 = cards_24h_5 * MONTHLY_COST_FLAT_24X7_USD
        print(
            f"  {fmt_tokens_human(total_daily):>6} total ({fmt_tokens_human(out_daily_5):>6} out) -> "
            f"8h/day: {cards_8h_5:>2} card(s) (${cost_8h_5:>9,.2f}/mo) | "
            f"24/7 flat: {cards_24h_5:>2} card(s) (${cost_24h_5:>9,.2f}/mo)"
        )

    print(
        "\nOperational Note: Scale out using independent 1-GPU replicas behind litellm_config.yaml "
        "(NOT TP=2). Real team traffic is bursty (~60-75% sustained utilization vs synthetic peak), "
        "so budget +1 headroom replica or enable LiteLLM cloud failover for peak spikes."
    )


def parse_concurrencies(raw: str) -> list[int]:
    levels: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        val = int(token)
        if val <= 0:
            raise argparse.ArgumentTypeError(f"Concurrency must be positive, got {val}")
        levels.append(val)
    if not levels:
        raise argparse.ArgumentTypeError("At least one concurrency level is required.")
    return levels


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-dependency Qwen4-35B-A3B-FP8 subagent concurrency stress-test & "
            "5B-15B tokens/day scaling estimator."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("PACKET_GPU1_URL") or "http://127.0.0.1:8000/v1",
        help="OpenAI-compatible API base URL (vLLM or LiteLLM proxy).",
    )
    parser.add_argument(
        "--api-key",
        default=(
            os.environ.get("PACKET_GPU1_API_KEY")
            or os.environ.get("LITELLM_MASTER_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        ),
        help="Bearer API key (falls back to PACKET_GPU1_API_KEY / LITELLM_MASTER_KEY / OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen4-35B-A3B-FP8",
        help="Model ID to query (use 'qwen4-35b' when targeting litellm_config.yaml).",
    )
    parser.add_argument(
        "--concurrencies",
        type=parse_concurrencies,
        default=parse_concurrencies("1,10,32,64"),
        help="Comma-separated parallel concurrency levels to sweep.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum output tokens generated per subagent request.",
    )
    parser.add_argument(
        "--prefix-chars",
        type=int,
        default=16000,
        help="Shared system/repo prompt length in characters (~4K tokens at 16000 chars).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature for concurrency benchmark requests.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-request HTTP/socket timeout in seconds.",
    )
    parser.add_argument(
        "--skip-tool-test",
        action="store_true",
        help="Skip the Qwen4 structured tool-call JSON validation check.",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS certificate verification (only for self-signed dev proxies).",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional file path to save structured benchmark results as JSON.",
    )
    return parser


async def async_main(args: argparse.Namespace) -> int:
    cfg = parse_endpoint(args.base_url, args.api_key, args.timeout, args.insecure)

    print("Packet.ai Qwen4-35B-A3B-FP8 Subagent Concurrency Stress-Test")
    print(f"Target URL     : {cfg.base_url}")
    print(f"Model          : {args.model}")
    print(f"Concurrencies  : {args.concurrencies}")
    print(f"Max Tokens     : {args.max_tokens}")
    print(f"Shared Prefix  : {args.prefix_chars:,} chars (~{args.prefix_chars // 4:,} tokens)")

    # Step A.1: /models check
    models_ok, model_ids = step_a_verify_models(cfg, args.model)
    if not models_ok:
        return 1

    # Step A.2: Qwen4 tool-call JSON validation
    tool_test_ok: bool | None = None
    if args.skip_tool_test:
        print("\n[INFO] Skipping Qwen4 tool-call JSON validation (--skip-tool-test).")
    else:
        tool_test_ok = step_a_tool_call_test(cfg, args.model)

    # Step B: Warmup to populate shared prefix cache
    shared_prefix = build_shared_prefix(args.prefix_chars)
    print("\n" + "=" * 78)
    print("STEP B.0: PREFIX CACHE WARMUP")
    print("=" * 78)
    warmup = stream_chat_completion(
        cfg=cfg,
        model=args.model,
        shared_prefix=shared_prefix,
        user_prompt="Summarize the 5 architectural invariants in two short bullet points.",
        max_tokens=min(64, max(16, args.max_tokens)),
        temperature=0.0,
        request_id=-1,
    )
    if warmup.ok:
        print(
            f"[PASS] Warmup completed in {warmup.total_s:.2f}s | "
            f"TTFT={fmt_opt(warmup.ttft_s, '.2f')}s | "
            f"prompt_tokens={warmup.prompt_tokens if warmup.prompt_tokens is not None else 'N/A'} | "
            f"output_tokens={warmup.output_tokens} | "
            f"cached={warmup.cached_prompt_tokens if warmup.cached_prompt_tokens is not None else 'N/A'}"
        )
    else:
        print(f"[WARN] Warmup failed: {warmup.error} (continuing to concurrency sweep)")

    # Step B: Parallel concurrency sweep
    summaries: list[ConcurrencySummary] = []
    for idx, conc in enumerate(args.concurrencies):
        print(
            f"\n[RUN ] Launching {conc} parallel streaming subagent request(s) "
            f"(max_tokens={args.max_tokens})..."
        )
        summary = await run_concurrency_level(
            cfg=cfg,
            model=args.model,
            shared_prefix=shared_prefix,
            concurrency=conc,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        summaries.append(summary)
        print(
            f"[DONE] c={conc}: ok={summary.ok_count}/{summary.total_requests} | "
            f"wall={summary.wall_time_s:.2f}s | "
            f"TTFT p50={fmt_opt(summary.ttft_p50_s, '.2f')}s p95={fmt_opt(summary.ttft_p95_s, '.2f')}s | "
            f"med decode={fmt_opt(summary.decode_median_tok_s, '.1f')} tok/s | "
            f"agg out={summary.agg_output_tok_s:.1f} tok/s"
        )
        if idx < len(args.concurrencies) - 1:
            await asyncio.sleep(0.5)

    print_benchmark_table(summaries)
    print_scaling_estimator(summaries)

    if args.json_out:
        report = {
            "base_url": cfg.base_url,
            "model": args.model,
            "models_exposed": model_ids,
            "tool_test_ok": tool_test_ok,
            "prefix_chars": args.prefix_chars,
            "max_tokens": args.max_tokens,
            "warmup": asdict(warmup),
            "summaries": [asdict(s) for s in summaries],
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\n[INFO] Saved JSON benchmark report to: {args.json_out}")

    all_failed = all(s.ok_count == 0 for s in summaries)
    if all_failed:
        return 2
    if tool_test_ok is False:
        return 3
    return 0


def main() -> int:
    configure_stdio()
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive.")
    if args.prefix_chars < 0:
        parser.error("--prefix-chars must be >= 0.")
    try:
        return asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("\n[ABORT] Benchmark interrupted by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
