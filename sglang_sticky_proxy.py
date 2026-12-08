#!/usr/bin/env python3
"""Zero-dependency, ultra-low-latency Sticky Prefix-Cache Affinity Reverse Proxy.

Designed to sit in front of DP>=2 SGLang workers (e.g. 127.0.0.1:30001 and
127.0.0.1:30002) and preserve RadixAttention KV prefix cache locality across
multi-turn LLM sessions while forwarding exact raw HTTP/JSON/SSE bytes
untouched with zero SSE buffering.

Pure Python 3.10+ standard library only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import re
import signal
import socket
import sys
import threading
import time
from typing import Any, Iterable
from urllib.parse import urlsplit

LOG = logging.getLogger("sglang_sticky_proxy")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 30000
DEFAULT_BACKENDS = "http://127.0.0.1:30001,http://127.0.0.1:30002"
DEFAULT_OVERLOAD_DELTA = 8
DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_READ_TIMEOUT = 600.0
DEFAULT_HEALTH_INTERVAL = 5.0
DEFAULT_HEALTH_TIMEOUT = 15.0
DEFAULT_HEALTH_FAIL_THRESHOLD = 3
DEFAULT_HEALTH_PATH = "/health"
DEFAULT_KEEPALIVE_TIMEOUT = 60.0
DEFAULT_MAX_BODY_BYTES = 128 * 1024 * 1024  # 128 MiB
STREAM_CHUNK_SIZE = 8192
MAX_JSON_PARSE_BYTES = 16 * 1024 * 1024  # 16 MiB cap for full JSON parse

# RFC 9110 / RFC 9112 hop-by-hop headers (lowercase).
HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "proxy-connection",
    }
)

# API endpoints whose POST JSON bodies carry prefix-affinity context.
AFFINITY_PATH_SUFFIXES: tuple[str, ...] = (
    "/v1/messages",
    "/v1/chat/completions",
    "/v1/responses",
)

# Fast fallback regex for >16 MiB bodies to locate metadata.user_id without full JSON parse.
_FAST_USER_ID_RE = re.compile(
    rb'"metadata"\s*:\s*\{[^{}]{0,4096}"user_id"\s*:\s*"([^"\\]{1,512})"'
)


class _BadRequestError(Exception):
    """Malformed client HTTP request framing."""


class _PayloadTooLargeError(Exception):
    """Client request body exceeds configured maximum size."""


class NoDelayHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection with TCP_NODELAY enabled immediately upon connect."""

    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            try:
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


class NoDelayHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection with TCP_NODELAY enabled immediately upon connect."""

    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            try:
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


@dataclass
class BackendState:
    """Mutable runtime health, load, and observability counters for one backend."""

    url: str
    scheme: str
    host: str
    port: int
    host_header: str
    base_path: str
    healthy: bool = True
    in_flight: int = 0
    total_requests: int = 0
    affinity_hits: int = 0
    overload_overflows: int = 0
    failover_retries: int = 0
    retries_429: int = 0
    fail_open_requests: int = 0
    errors: int = 0
    ttfb_total_ms: float = 0.0
    ttfb_count: int = 0
    consecutive_failures: int = 0
    last_error: str | None = None
    last_failure_kind: str | None = None  # "connect", "timeout", "http_5xx", "http_4xx"
    last_health_check_ts: float | None = None
    last_success_ts: float | None = None  # time.monotonic() of last proxied HTTP < 500 (excl. 429)
    health_probes_skipped: int = 0

    @property
    def avg_ttfb_ms(self) -> float:
        if self.ttfb_count <= 0:
            return 0.0
        return round(self.ttfb_total_ms / self.ttfb_count, 2)

    def make_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return NoDelayHTTPSConnection(self.host, self.port, timeout=timeout)
        return NoDelayHTTPConnection(self.host, self.port, timeout=timeout)

    def snapshot(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "healthy": self.healthy,
            "in_flight": self.in_flight,
            "total_requests": self.total_requests,
            "affinity_hits": self.affinity_hits,
            "overload_overflows": self.overload_overflows,
            "failover_retries": self.failover_retries,
            "retries_429": self.retries_429,
            "fail_open_requests": self.fail_open_requests,
            "errors": self.errors,
            "avg_ttfb_ms": self.avg_ttfb_ms,
            "consecutive_failures": self.consecutive_failures,
            "last_error": self.last_error,
            "last_failure_kind": self.last_failure_kind,
            "last_health_check_ts": self.last_health_check_ts,
            "last_success_ts": self.last_success_ts,
            "health_probes_skipped": self.health_probes_skipped,
        }


@dataclass(frozen=True)
class RouteSelection:
    """Result of selecting a backend for a request attempt."""

    backend: BackendState
    reason: str  # "affinity", "overflow", "failover", "least_loaded", "fail_open"


def parse_backend_url(raw_url: str) -> BackendState:
    """Parse and validate a backend URL into a BackendState."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("Empty backend URL")
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported backend scheme in {raw_url!r}; expected http or https")
    if not parsed.hostname:
        raise ValueError(f"Missing hostname in backend URL {raw_url!r}")
    default_port = 443 if scheme == "https" else 80
    port = parsed.port if parsed.port is not None else default_port
    host = parsed.hostname
    host_for_header = f"[{host}]" if ":" in host else host
    host_header = (
        host_for_header if port == default_port else f"{host_for_header}:{port}"
    )
    base_path = parsed.path.rstrip("/")
    canonical_url = f"{scheme}://{host_header}{base_path}"
    return BackendState(
        url=canonical_url,
        scheme=scheme,
        host=host,
        port=port,
        host_header=host_header,
        base_path=base_path,
    )


def _strip_transient_cache_fields(obj: Any, depth: int = 0) -> Any:
    """Strip ephemeral cache_control markers when canonicalizing prefix snippets."""
    if depth > 6:
        return obj
    if isinstance(obj, dict):
        if "cache_control" not in obj:
            return {
                k: _strip_transient_cache_fields(v, depth + 1)
                for k, v in obj.items()
            }
        return {
            k: _strip_transient_cache_fields(v, depth + 1)
            for k, v in obj.items()
            if k != "cache_control"
        }
    if isinstance(obj, list):
        return [_strip_transient_cache_fields(item, depth + 1) for item in obj]
    return obj


def _canonical_slice(value: Any, max_chars: int) -> str:
    """Serialize any JSON value deterministically and truncate to max_chars."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value[:max_chars]
    cleaned = _strip_transient_cache_fields(value)
    serialized = json.dumps(
        cleaned, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return serialized[:max_chars]


def _extract_tool_names(tools: Any) -> str:
    """Extract ordered tool names from Anthropic, OpenAI Chat, or Responses tool specs."""
    if not isinstance(tools, list) or not tools:
        return ""
    names: list[str] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            func = item.get("function")
            if isinstance(func, dict):
                name = func.get("name")
        if not isinstance(name, str) or not name:
            name = item.get("type")
        if isinstance(name, str) and name:
            names.append(name)
    return ",".join(names)[:2048]


def is_affinity_path(request_target: str) -> bool:
    """Return True if the path (without query string) is an LLM inference endpoint."""
    path = urlsplit(request_target).path.rstrip("/")
    return any(path == suffix or path.endswith(suffix) for suffix in AFFINITY_PATH_SUFFIXES)


def extract_affinity_key(request_target: str, raw_body: bytes) -> str | None:
    """Extract a stable RadixAttention prefix-affinity key from a POST JSON body.

    Never mutates raw_body. Returns None when no affinity key can be derived.
    """
    if not raw_body or not is_affinity_path(request_target):
        return None

    stripped_prefix = raw_body.lstrip()
    if not stripped_prefix.startswith(b"{"):
        return None

    # Protect VPS memory on massive >16 MiB multipart/base64 JSON payloads.
    if len(raw_body) > MAX_JSON_PARSE_BYTES:
        head = raw_body[:65536]
        tail = raw_body[-65536:]
        for window in (head, tail):
            match = _FAST_USER_ID_RE.search(window)
            if match:
                uid = match.group(1).decode("utf-8", errors="ignore").strip()
                if uid:
                    return f"user_id:{uid}"
        digest = hashlib.blake2b(head[:8192], digest_size=16).hexdigest()
        return f"large_prefix:{digest}"

    try:
        payload = json.loads(raw_body)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, MemoryError):
        return None

    if not isinstance(payload, dict):
        return None

    # Priority 1: Explicit session/user affinity via metadata.user_id (Claude Code / Anthropic).
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        user_id = metadata.get("user_id")
        if isinstance(user_id, str):
            uid = user_id.strip()
            if uid:
                return f"user_id:{uid}"

    # Priority 1b: Explicit OpenAI prompt_cache_key if provided.
    prompt_cache_key = payload.get("prompt_cache_key")
    if isinstance(prompt_cache_key, str):
        pck = prompt_cache_key.strip()
        if pck:
            return f"cache_key:{pck}"

    path = urlsplit(request_target).path.rstrip("/")
    tools_part = _extract_tool_names(payload.get("tools"))

    # Priority 2a: OpenAI /v1/responses (instructions + first item of input + tools).
    is_responses = path.endswith("/v1/responses") or (
        "messages" not in payload and ("instructions" in payload or "input" in payload)
    )
    if is_responses:
        instructions_part = _canonical_slice(payload.get("instructions"), 4096)
        raw_input = payload.get("input")
        if isinstance(raw_input, list):
            first_input_part = _canonical_slice(raw_input[0], 2048) if raw_input else ""
        else:
            first_input_part = _canonical_slice(raw_input, 2048)
        if instructions_part or first_input_part or tools_part:
            return f"responses:{instructions_part}\x1f{first_input_part}\x1f{tools_part}"
        return None

    # Priority 2b: /v1/messages & /v1/chat/completions canonical prefix fingerprint.
    system_part = _canonical_slice(payload.get("system"), 4096)
    first_msg_part = ""
    second_msg_part = ""

    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        first_msg = messages[0]
        if isinstance(first_msg, dict) and first_msg.get("role") in ("system", "developer"):
            # OpenAI Chat format places the system prompt in messages[0] and the
            # session-differentiating first user prompt in messages[1].
            msg0_system = _canonical_slice(first_msg, 4096)
            system_part = (
                f"{system_part}\x1e{msg0_system}"[:4096] if system_part else msg0_system
            )
            if len(messages) >= 2:
                second_msg_part = _canonical_slice(messages[1], 2048)
        else:
            first_msg_part = _canonical_slice(first_msg, 2048)

    if system_part or first_msg_part or second_msg_part or tools_part:
        return (
            f"prefix:{system_part}\x1f{first_msg_part}\x1f{second_msg_part}\x1f{tools_part}"
        )
    return None


def rendezvous_rank(affinity_key: str, backends: Iterable[BackendState]) -> list[BackendState]:
    """Order backends by descending blake2b Highest Random Weight (rendezvous hashing)."""
    key_bytes = affinity_key.encode("utf-8", errors="replace")

    def _weight(backend: BackendState) -> tuple[int, str]:
        h = hashlib.blake2b(digest_size=8)
        h.update(key_bytes)
        h.update(b"\x00")
        h.update(backend.url.encode("utf-8"))
        return (int.from_bytes(h.digest(), "big"), backend.url)

    return sorted(backends, key=_weight, reverse=True)


class BackendPool:
    """Thread-safe pool managing rendezvous affinity, load overflow, failover, and health."""

    def __init__(
        self,
        backend_urls: list[str],
        overload_delta: int = DEFAULT_OVERLOAD_DELTA,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        health_interval: float = DEFAULT_HEALTH_INTERVAL,
        health_timeout: float = DEFAULT_HEALTH_TIMEOUT,
        health_fail_threshold: int = DEFAULT_HEALTH_FAIL_THRESHOLD,
        health_path: str = DEFAULT_HEALTH_PATH,
        api_key_file: str | None = None,
    ) -> None:
        if not backend_urls:
            raise ValueError("At least one backend URL is required")
        if overload_delta < 1:
            raise ValueError("overload_delta must be >= 1")
        if connect_timeout <= 0:
            raise ValueError("connect_timeout must be > 0")
        if health_interval <= 0:
            raise ValueError("health_interval must be > 0")
        if health_timeout <= 0:
            raise ValueError("health_timeout must be > 0")
        if health_fail_threshold < 1:
            raise ValueError("health_fail_threshold must be >= 1")

        self.backends: list[BackendState] = [parse_backend_url(u) for u in backend_urls]
        # Deduplicate preserving order.
        seen: set[str] = set()
        deduped: list[BackendState] = []
        for b in self.backends:
            if b.url not in seen:
                seen.add(b.url)
                deduped.append(b)
        self.backends = deduped

        self.overload_delta = overload_delta
        self.connect_timeout = connect_timeout
        self.health_interval = health_interval
        self.health_timeout = health_timeout
        self.health_fail_threshold = health_fail_threshold
        self.health_path = health_path if health_path.startswith("/") else f"/{health_path}"
        self.api_key_file = api_key_file
        self.started_at = time.monotonic()

        self._lock = threading.Lock()
        self._rr_cursor = 0
        self._stop_event = threading.Event()
        self._health_thread: threading.Thread | None = None
        self._cached_api_key: str | None = None
        self._cached_api_key_mtime: float | None = None

    def _load_api_key(self) -> str | None:
        if not self.api_key_file:
            return None
        try:
            st = os.stat(self.api_key_file)
            if self._cached_api_key_mtime != st.st_mtime:
                with open(self.api_key_file, "r", encoding="utf-8") as fh:
                    key = fh.read().strip()
                self._cached_api_key = key or None
                self._cached_api_key_mtime = st.st_mtime
            return self._cached_api_key
        except OSError as exc:
            LOG.warning("Unable to read api-key-file %s: %s", self.api_key_file, exc)
            return self._cached_api_key

    def select_backend(
        self,
        affinity_key: str | None,
        excluded: set[str] | None = None,
        is_retry: bool = False,
    ) -> RouteSelection | None:
        """Atomically select a healthy backend and increment its in_flight & route counters."""
        excluded = excluded or set()
        with self._lock:
            healthy = [
                b for b in self.backends if b.healthy and b.url not in excluded
            ]
            if not healthy:
                # Fail-open safety guard: if 0 backends are healthy overall, check whether
                # any non-excluded backend failed ONLY due to "timeout" (TCP reachable, GPU
                # busy under heavy prefill queue) rather than returning a synthetic 503.
                if any(b.healthy for b in self.backends):
                    return None
                timeout_only = [
                    b
                    for b in self.backends
                    if (not b.healthy)
                    and b.last_failure_kind == "timeout"
                    and b.url not in excluded
                ]
                if not timeout_only:
                    return None

                if affinity_key is not None:
                    ranked_timeout = rendezvous_rank(affinity_key, timeout_only)
                    chosen = min(ranked_timeout, key=lambda b: b.in_flight)
                else:
                    n = len(timeout_only)
                    start = self._rr_cursor % n
                    rotated = timeout_only[start:] + timeout_only[:start]
                    chosen = min(rotated, key=lambda b: b.in_flight)
                    self._rr_cursor = (self._rr_cursor + 1) % max(len(self.backends), 1)

                chosen.in_flight += 1
                chosen.total_requests += 1
                chosen.fail_open_requests += 1
                if is_retry:
                    chosen.failover_retries += 1
                LOG.warning(
                    "Fail-open: 0 healthy backends, forwarding to timeout-only backend %s (in_flight=%d)",
                    chosen.url,
                    chosen.in_flight,
                )
                return RouteSelection(backend=chosen, reason="fail_open")

            min_in_flight = min(b.in_flight for b in healthy)
            chosen: BackendState
            reason: str

            if affinity_key is not None:
                global_ranked = rendezvous_rank(affinity_key, self.backends)
                global_preferred = global_ranked[0]
                healthy_ranked = [
                    b for b in global_ranked if b.healthy and b.url not in excluded
                ]
                top_healthy = healthy_ranked[0]

                if top_healthy.in_flight >= min_in_flight + self.overload_delta:
                    # Overflow to least-loaded healthy backend (HRW order breaks ties).
                    chosen = min(
                        healthy_ranked,
                        key=lambda b: b.in_flight,
                    )
                    reason = "failover" if is_retry else "overflow"
                else:
                    chosen = top_healthy
                    if is_retry:
                        reason = "failover"
                    elif chosen.url == global_preferred.url:
                        reason = "affinity"
                    else:
                        reason = "failover"
            else:
                # Stateless requests (e.g. GET /v1/models): least-loaded with round-robin tie-break.
                n = len(healthy)
                start = self._rr_cursor % n
                rotated = healthy[start:] + healthy[:start]
                chosen = min(rotated, key=lambda b: b.in_flight)
                self._rr_cursor = (self._rr_cursor + 1) % max(len(self.backends), 1)
                reason = "failover" if is_retry else "least_loaded"

            chosen.in_flight += 1
            chosen.total_requests += 1
            if is_retry:
                chosen.failover_retries += 1
            elif reason == "affinity":
                chosen.affinity_hits += 1
            elif reason == "overflow":
                chosen.overload_overflows += 1

            return RouteSelection(backend=chosen, reason=reason)

    def has_healthy_alternate(self, excluded: set[str] | None = None) -> bool:
        """Return True if at least one healthy backend not in excluded exists."""
        excluded = excluded or set()
        with self._lock:
            return any(b.healthy and b.url not in excluded for b in self.backends)

    def select_least_loaded(
        self,
        excluded: set[str] | None = None,
        is_retry: bool = False,
    ) -> RouteSelection | None:
        """Atomically select the healthy non-excluded backend with strictly minimum in_flight.

        Ties on minimum in_flight are broken cleanly via round-robin rotation.
        """
        excluded = excluded or set()
        with self._lock:
            healthy = [
                b for b in self.backends if b.healthy and b.url not in excluded
            ]
            if not healthy:
                return None

            n = len(healthy)
            start = self._rr_cursor % n
            rotated = healthy[start:] + healthy[:start]
            chosen = min(rotated, key=lambda b: b.in_flight)
            self._rr_cursor += 1

            chosen.in_flight += 1
            chosen.total_requests += 1
            if is_retry:
                chosen.failover_retries += 1
            return RouteSelection(
                backend=chosen,
                reason="failover" if is_retry else "least_loaded",
            )

    def release_backend(self, backend: BackendState) -> None:
        """Decrement in_flight count when a request finishes or aborts."""
        with self._lock:
            if backend.in_flight > 0:
                backend.in_flight -= 1

    def record_ttfb(self, backend: BackendState, ttfb_ms: float) -> None:
        with self._lock:
            backend.ttfb_total_ms += ttfb_ms
            backend.ttfb_count += 1

    def record_proxy_success(self, backend: BackendState) -> None:
        """Record a proxied non-429 HTTP < 500 response header and restore/confirm backend health."""
        now_mono = time.monotonic()
        with self._lock:
            was_unhealthy = not backend.healthy
            backend.last_success_ts = now_mono
            backend.consecutive_failures = 0
            backend.healthy = True
            backend.last_error = None
            backend.last_failure_kind = None
            if was_unhealthy:
                LOG.info(
                    "Backend RECOVERED healthy via live HTTP response: %s",
                    backend.url,
                )

    def record_429_retry(
        self,
        backend: BackendState,
        rollback_reason: str | None = None,
    ) -> int:
        """Record an HTTP 429 retry without tripping health or refreshing last_success_ts."""
        with self._lock:
            backend.retries_429 += 1
            if rollback_reason == "affinity" and backend.affinity_hits > 0:
                backend.affinity_hits -= 1
            elif rollback_reason == "overflow" and backend.overload_overflows > 0:
                backend.overload_overflows -= 1
            return backend.in_flight

    def record_transport_failure(
        self,
        backend: BackendState,
        error_text: str,
        failure_kind: str = "connect",
        trip_circuit: bool = True,
        rollback_reason: str | None = None,
    ) -> None:
        """Record a transport/connection error and trip circuit breaker if requested."""
        with self._lock:
            backend.errors += 1
            backend.consecutive_failures += 1
            backend.last_error = error_text
            backend.last_failure_kind = failure_kind
            if failure_kind == "connect":
                backend.last_success_ts = None
            if rollback_reason == "affinity" and backend.affinity_hits > 0:
                backend.affinity_hits -= 1
            elif rollback_reason == "overflow" and backend.overload_overflows > 0:
                backend.overload_overflows -= 1
            should_trip = trip_circuit or (
                backend.consecutive_failures >= self.health_fail_threshold
            )
            if should_trip and backend.healthy:
                backend.healthy = False
                LOG.warning(
                    "Circuit breaker OPEN for %s (kind=%s, consecutive=%d/%d) after error: %s",
                    backend.url,
                    failure_kind,
                    backend.consecutive_failures,
                    self.health_fail_threshold,
                    error_text,
                )

    def _probe_single_backend(self, backend: BackendState) -> None:
        """Run one active health check against a backend."""
        probe_start_mono = time.monotonic()
        with self._lock:
            last_ok = backend.last_success_ts
            if (
                backend.healthy
                and last_ok is not None
                and (probe_start_mono - last_ok) < (self.health_interval * 2.0)
            ):
                backend.last_health_check_ts = time.time()
                backend.consecutive_failures = 0
                backend.last_error = None
                backend.last_failure_kind = None
                backend.health_probes_skipped += 1
                return

        api_key = self._load_api_key()
        headers: dict[str, str] = {"Connection": "close"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        paths_to_try = [self.health_path]
        # When default /health returns 401/403/404, transparently fall back to
        # /v1/models (with or without an API key file configured).
        if self.health_path == "/health":
            paths_to_try.append("/v1/models")

        connect_failed = False
        succeeded = False
        err_msg: str | None = None
        failure_kind: str | None = None

        for idx, probe_path in enumerate(paths_to_try):
            conn: http.client.HTTPConnection | None = None
            try:
                conn = backend.make_connection(timeout=self.connect_timeout)
                try:
                    conn.connect()
                except OSError as exc:
                    connect_failed = True
                    failure_kind = "connect"
                    err_msg = f"connect failed ({type(exc).__name__}: {exc})"
                    break

                # Use dedicated --health-timeout for reading the health probe response.
                if conn.sock is not None:
                    conn.sock.settimeout(self.health_timeout)

                target = f"{backend.base_path}{probe_path}"
                conn.request("GET", target, headers=headers)
                resp = conn.getresponse()
                # Drain small probe body cleanly.
                resp.read(4096)
                if resp.status == 200:
                    succeeded = True
                    err_msg = None
                    failure_kind = None
                    break
                err_msg = f"HTTP {resp.status} on {probe_path}"
                failure_kind = (
                    "http_5xx" if resp.status >= 500 else f"http_{resp.status // 100}xx"
                )
                if idx + 1 < len(paths_to_try) and resp.status in (401, 403, 404):
                    continue
                break
            except TimeoutError as exc:
                failure_kind = "timeout"
                err_msg = (
                    f"health probe read timeout after {self.health_timeout:.2f}s ({exc})"
                )
                break
            except (
                ConnectionRefusedError,
                ConnectionResetError,
                ConnectionAbortedError,
                BrokenPipeError,
                http.client.RemoteDisconnected,
                OSError,
            ) as exc:
                connect_failed = True
                failure_kind = "connect"
                err_msg = f"probe transport error ({type(exc).__name__}: {exc})"
                break
            except http.client.HTTPException as exc:
                failure_kind = "http_5xx"
                err_msg = f"probe HTTP error ({type(exc).__name__}: {exc})"
                break
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

        now = time.time()
        with self._lock:
            backend.last_health_check_ts = now
            if succeeded:
                was_unhealthy = not backend.healthy
                backend.consecutive_failures = 0
                backend.healthy = True
                backend.last_error = None
                backend.last_failure_kind = None
                if was_unhealthy:
                    LOG.info("Backend RECOVERED healthy: %s", backend.url)
            else:
                # If a live proxied request succeeded while this slow health probe was waiting,
                # do not penalize the backend for a slow /health read timeout.
                if (
                    failure_kind == "timeout"
                    and backend.last_success_ts is not None
                    and backend.last_success_ts >= probe_start_mono
                ):
                    LOG.debug(
                        "Ignoring slow health probe timeout for %s; live traffic succeeded during probe",
                        backend.url,
                    )
                    return

                backend.consecutive_failures += 1
                backend.last_error = err_msg
                backend.last_failure_kind = failure_kind
                if connect_failed:
                    backend.last_success_ts = None
                if connect_failed or backend.consecutive_failures >= self.health_fail_threshold:
                    if backend.healthy:
                        LOG.warning(
                            "Backend marked UNHEALTHY (%s, kind=%s): %s",
                            "TCP connect failure"
                            if connect_failed
                            else f"{backend.consecutive_failures}/{self.health_fail_threshold} consecutive probe failures",
                            failure_kind,
                            backend.url,
                        )
                    backend.healthy = False

    def run_health_check_once(self) -> None:
        """Probe all configured backends concurrently."""
        if len(self.backends) == 1:
            self._probe_single_backend(self.backends[0])
            return
        max_workers = min(len(self.backends), 16)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(self._probe_single_backend, backend)
                for backend in self.backends
            ]
            for fut in futures:
                try:
                    fut.result()
                except Exception as exc:  # pragma: no cover - defensive guard
                    LOG.debug("Health probe worker error: %s", exc)

    def start_health_checks(self) -> None:
        """Start background daemon thread running periodic active health checks."""
        if self._health_thread is not None and self._health_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                self.run_health_check_once()
                if self._stop_event.wait(self.health_interval):
                    break

        self._health_thread = threading.Thread(
            target=_loop, name="sglang-health-monitor", daemon=True
        )
        self._health_thread.start()

    def stop_health_checks(self) -> None:
        self._stop_event.set()
        if self._health_thread is not None and self._health_thread.is_alive():
            self._health_thread.join(timeout=2.0)

    def healthz_payload(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            total = len(self.backends)
            healthy = sum(1 for b in self.backends if b.healthy)
            fail_open = sum(
                1
                for b in self.backends
                if (not b.healthy) and b.last_failure_kind == "timeout"
            )
        if healthy > 0:
            status_code = 200
            status_text = "ok"
        elif fail_open > 0:
            status_code = 200
            status_text = "degraded"
        else:
            status_code = 503
            status_text = "unhealthy"
        return (
            status_code,
            {
                "status": status_text,
                "healthy_backends": healthy,
                "fail_open_backends": fail_open,
                "total_backends": total,
            },
        )

    def stats_payload(self) -> dict[str, Any]:
        with self._lock:
            backends_map = {b.url: b.snapshot() for b in self.backends}
            healthy_count = sum(1 for b in self.backends if b.healthy)
            fail_open_count = sum(
                1
                for b in self.backends
                if (not b.healthy) and b.last_failure_kind == "timeout"
            )
            totals = {
                "in_flight": sum(b.in_flight for b in self.backends),
                "total_requests": sum(b.total_requests for b in self.backends),
                "affinity_hits": sum(b.affinity_hits for b in self.backends),
                "overload_overflows": sum(b.overload_overflows for b in self.backends),
                "failover_retries": sum(b.failover_retries for b in self.backends),
                "retries_429": sum(b.retries_429 for b in self.backends),
                "fail_open_requests": sum(b.fail_open_requests for b in self.backends),
                "errors": sum(b.errors for b in self.backends),
            }
        return {
            "uptime_seconds": round(time.monotonic() - self.started_at, 2),
            "healthy_backends": healthy_count,
            "fail_open_backends": fail_open_count,
            "total_backends": len(backends_map),
            "overload_delta": self.overload_delta,
            "health_timeout": self.health_timeout,
            "health_fail_threshold": self.health_fail_threshold,
            "totals": totals,
            "backends": backends_map,
        }


def _collect_hop_by_hop_names(headers: Iterable[tuple[str, str]]) -> set[str]:
    """Collect standard hop-by-hop headers plus any headers named in Connection."""
    names = set(HOP_BY_HOP_HEADERS)
    for k, v in headers:
        if k.lower() == "connection":
            for token in v.split(","):
                tok = token.strip().lower()
                if tok:
                    names.add(tok)
    return names


def _read_exact(rfile: Any, length: int) -> bytes:
    """Read exactly length bytes from rfile, raising _BadRequestError on early EOF."""
    if length == 0:
        return b""
    buf = bytearray(length)
    view = memoryview(buf)
    offset = 0
    while offset < length:
        chunk = rfile.read(min(1048576, length - offset))
        if not chunk:
            raise _BadRequestError(
                f"Unexpected EOF reading request body ({offset}/{length} bytes)"
            )
        end = offset + len(chunk)
        view[offset:end] = chunk
        offset = end
    return bytes(buf)


def _read_chunked_body(rfile: Any, max_bytes: int) -> bytes:
    """Decode an HTTP/1.1 Transfer-Encoding: chunked request body up to max_bytes."""
    chunks: list[bytes] = []
    total = 0
    while True:
        size_line = rfile.readline(65536)
        if not size_line:
            raise _BadRequestError("Unexpected EOF reading chunk size line")
        if not size_line.endswith(b"\n"):
            raise _BadRequestError("Chunk size line too long")
        size_token = size_line.strip().split(b";", 1)[0].strip()
        try:
            chunk_size = int(size_token, 16)
        except ValueError as exc:
            raise _BadRequestError(f"Invalid chunk size: {size_token!r}") from exc
        if chunk_size < 0:
            raise _BadRequestError("Negative chunk size")
        if chunk_size == 0:
            # Consume optional trailer headers up to terminating empty line.
            for _ in range(128):
                trailer = rfile.readline(65536)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        total += chunk_size
        if total > max_bytes:
            raise _PayloadTooLargeError(
                f"Chunked request body exceeds {max_bytes} bytes"
            )
        chunks.append(_read_exact(rfile, chunk_size))
        crlf = rfile.readline(4)
        if crlf not in (b"\r\n", b"\n"):
            raise _BadRequestError("Malformed chunk terminator")
    return b"".join(chunks)


def _response_has_no_body(method: str, status: int) -> bool:
    return method.upper() == "HEAD" or (100 <= status < 200) or status in (204, 304)


class StickyProxyServer(ThreadingHTTPServer):
    """High-concurrency ThreadingHTTPServer with sticky backend pool configuration."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 512

    def __init__(
        self,
        server_address: tuple[str, int],
        pool: BackendPool,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        keepalive_timeout: float = DEFAULT_KEEPALIVE_TIMEOUT,
    ) -> None:
        self.pool = pool
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.max_body_bytes = max_body_bytes
        self.keepalive_timeout = keepalive_timeout
        super().__init__(server_address, StickyProxyHandler)

    def server_close(self) -> None:
        self.pool.stop_health_checks()
        super().server_close()


class StickyProxyHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 streaming reverse proxy handler with zero SSE buffering."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    server: StickyProxyServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        LOG.debug("%s - %s", self.address_string(), format % args)

    def log_error(self, format: str, *args: Any) -> None:
        LOG.debug("Handler error %s - %s", self.address_string(), format % args)

    def handle_expect_100(self) -> bool:
        raw_cl = self.headers.get("Content-Length")
        if raw_cl is not None:
            try:
                if int(raw_cl) > self.server.max_body_bytes:
                    self._send_local_json(
                        413,
                        {
                            "error": {
                                "type": "payload_too_large",
                                "message": f"Request body exceeds {self.server.max_body_bytes} bytes",
                            }
                        },
                        close_conn=True,
                    )
                    return False
            except ValueError:
                pass
        return super().handle_expect_100()

    def handle_one_request(self) -> None:
        try:
            self.connection.settimeout(self.server.keepalive_timeout)
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            self.close_connection = True
        except OSError:
            self.close_connection = True

    def do_GET(self) -> None:
        self._dispatch_request()

    def do_POST(self) -> None:
        self._dispatch_request()

    def do_PUT(self) -> None:
        self._dispatch_request()

    def do_PATCH(self) -> None:
        self._dispatch_request()

    def do_DELETE(self) -> None:
        self._dispatch_request()

    def do_HEAD(self) -> None:
        self._dispatch_request()

    def do_OPTIONS(self) -> None:
        self._dispatch_request()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("do_"):
            return self._dispatch_request
        raise AttributeError(name)

    def _send_local_json(
        self,
        status: int,
        payload: dict[str, Any],
        head_only: bool = False,
        close_conn: bool = False,
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        reason = HTTPStatus(status).phrase if status in HTTPStatus._value2member_map_ else "OK"
        if close_conn:
            self.close_connection = True
        conn_hdr = "close" if self.close_connection else "keep-alive"
        header_block = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Cache-Control: no-store\r\n"
            f"Connection: {conn_hdr}\r\n"
            f"\r\n"
        ).encode("latin-1")
        try:
            if head_only:
                self.wfile.write(header_block)
            else:
                self.wfile.write(header_block + body)
            self.wfile.flush()
        except OSError:
            self.close_connection = True

    def _read_request_body(self) -> tuple[bytes, bool]:
        """Read client request body supporting Transfer-Encoding: chunked and Content-Length.

        Returns (body_bytes, had_body_framing).
        """
        te_values = self.headers.get_all("Transfer-Encoding") or []
        is_chunked = any("chunked" in v.lower() for v in te_values)
        if is_chunked:
            return _read_chunked_body(self.rfile, self.server.max_body_bytes), True

        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None:
            return b"", False

        try:
            content_length = int(raw_cl.strip())
        except ValueError as exc:
            raise _BadRequestError(f"Invalid Content-Length: {raw_cl!r}") from exc
        if content_length < 0:
            raise _BadRequestError("Negative Content-Length")
        if content_length > self.server.max_body_bytes:
            raise _PayloadTooLargeError(
                f"Content-Length {content_length} exceeds {self.server.max_body_bytes} bytes"
            )
        return _read_exact(self.rfile, content_length), True

    def _dispatch_request(self) -> None:
        # Elevate socket timeout for active request reading & long-lived SSE streaming.
        try:
            self.connection.settimeout(self.server.read_timeout)
        except OSError:
            self.close_connection = True
            return

        method = self.command.upper()
        parsed_path = urlsplit(self.path).path

        # Local observability endpoints handled directly by the proxy.
        if method in ("GET", "HEAD"):
            if parsed_path == "/healthz":
                code, payload = self.server.pool.healthz_payload()
                self._send_local_json(code, payload, head_only=(method == "HEAD"))
                return
            if parsed_path == "/proxy-stats":
                self._send_local_json(
                    200, self.server.pool.stats_payload(), head_only=(method == "HEAD")
                )
                return

        try:
            body, had_body_framing = self._read_request_body()
        except _PayloadTooLargeError as exc:
            self._send_local_json(
                413,
                {"error": {"type": "payload_too_large", "message": str(exc)}},
                close_conn=True,
            )
            return
        except _BadRequestError as exc:
            self._send_local_json(
                400,
                {"error": {"type": "invalid_request_error", "message": str(exc)}},
                close_conn=True,
            )
            return
        except TimeoutError:
            self._send_local_json(
                408,
                {"error": {"type": "request_timeout", "message": "Timed out reading request body"}},
                close_conn=True,
            )
            return

        affinity_key = extract_affinity_key(self.path, body) if method == "POST" else None
        self._proxy_with_failover(method, body, had_body_framing, affinity_key)

    def _build_upstream_headers(
        self, backend: BackendState, body: bytes, had_body_framing: bool, method: str
    ) -> list[tuple[str, str]]:
        raw_headers = self.headers.items()
        hop_by_hop = _collect_hop_by_hop_names(raw_headers)
        skip_names = hop_by_hop | {"host", "expect", "content-length"}

        out: list[tuple[str, str]] = [("Host", backend.host_header)]
        for key, value in raw_headers:
            if key.lower() in skip_names:
                continue
            out.append((key, value))

        if body or had_body_framing or method in ("POST", "PUT", "PATCH"):
            out.append(("Content-Length", str(len(body))))
        out.append(("Connection", "close"))
        return out

    def _proxy_with_failover(
        self,
        method: str,
        body: bytes,
        had_body_framing: bool,
        affinity_key: str | None,
    ) -> None:
        pool = self.server.pool
        excluded: set[str] = set()
        last_error: str | None = None
        last_was_read_timeout = False
        last_was_429 = False
        force_least_loaded = False

        # Up to 2 attempts: primary selection + 1 transparent pre-response failover retry.
        for attempt in range(2):
            if force_least_loaded:
                selection = pool.select_least_loaded(
                    excluded=excluded,
                    is_retry=(attempt > 0),
                )
            else:
                selection = pool.select_backend(
                    affinity_key=affinity_key,
                    excluded=excluded,
                    is_retry=(attempt > 0),
                )
            if selection is None:
                break

            backend = selection.backend
            excluded.add(backend.url)
            conn: http.client.HTTPConnection | None = None
            headers_sent_to_client = False
            attempt_start = time.monotonic()

            try:
                conn = backend.make_connection(timeout=self.server.connect_timeout)
                try:
                    conn.connect()
                except (OSError, TimeoutError) as exc:
                    err_str = f"connect failed ({type(exc).__name__}: {exc})"
                    last_error = err_str
                    pool.record_transport_failure(
                        backend,
                        err_str,
                        failure_kind="connect",
                        trip_circuit=True,
                        rollback_reason=selection.reason,
                    )
                    continue

                # Switch upstream socket timeout from connect_timeout to long read_timeout.
                if conn.sock is not None:
                    conn.sock.settimeout(self.server.read_timeout)

                target_path = f"{backend.base_path}{self.path}"
                conn.putrequest(
                    method,
                    target_path,
                    skip_host=True,
                    skip_accept_encoding=True,
                )
                for h_name, h_val in self._build_upstream_headers(
                    backend, body, had_body_framing, method
                ):
                    conn.putheader(h_name, h_val)
                conn.endheaders()
                if body:
                    conn.send(body)

                resp = conn.getresponse()
                if (
                    resp.status == 429
                    and attempt == 0
                    and pool.has_healthy_alternate(excluded)
                ):
                    # 1-hop least-loaded retry on HTTP 429 before sending headers to client.
                    # Do NOT call record_proxy_success() and do NOT trip circuit breaker.
                    if not _response_has_no_body(method, resp.status):
                        try:
                            if conn.sock is not None:
                                conn.sock.settimeout(min(self.server.connect_timeout, 2.0))
                            resp.read(65536)
                        except (OSError, TimeoutError, http.client.HTTPException):
                            pass
                    try:
                        resp.close()
                    except (OSError, http.client.HTTPException):
                        pass
                    try:
                        conn.close()
                    except (OSError, http.client.HTTPException):
                        pass
                    conn = None
                    in_flight_now = pool.record_429_retry(
                        backend, rollback_reason=selection.reason
                    )
                    force_least_loaded = True
                    last_was_429 = True
                    LOG.warning(
                        "HTTP 429 on %s (in_flight=%d); retrying once on least-loaded alternate",
                        backend.url,
                        in_flight_now,
                    )
                    continue

                ttfb_ms = (time.monotonic() - attempt_start) * 1000.0
                pool.record_ttfb(backend, ttfb_ms)
                if resp.status < 500 and resp.status != 429:
                    pool.record_proxy_success(backend)

                # Once response headers are sent to the client, we must NOT retry.
                headers_sent_to_client = True
                self._stream_response_to_client(method, resp)
                return

            except TimeoutError as exc:
                err_str = f"upstream read timeout ({exc})"
                last_error = err_str
                last_was_read_timeout = True
                pool.record_transport_failure(
                    backend,
                    err_str,
                    failure_kind="timeout",
                    trip_circuit=False,
                    rollback_reason=None if headers_sent_to_client else selection.reason,
                )
                if headers_sent_to_client:
                    self.close_connection = True
                    return
                # Do not silently double a full read_timeout wait.
                break

            except (OSError, http.client.HTTPException) as exc:
                err_str = f"{type(exc).__name__}: {exc}"
                last_error = err_str
                if headers_sent_to_client:
                    # Mid-stream upstream drop or client disconnect.
                    LOG.debug("Stream interrupted for %s: %s", backend.url, err_str)
                    self.close_connection = True
                    return
                is_tcp_transport_err = isinstance(
                    exc,
                    (
                        ConnectionRefusedError,
                        ConnectionResetError,
                        ConnectionAbortedError,
                        BrokenPipeError,
                        http.client.RemoteDisconnected,
                        OSError,
                    ),
                )
                pool.record_transport_failure(
                    backend,
                    err_str,
                    failure_kind="connect" if is_tcp_transport_err else "http_5xx",
                    trip_circuit=is_tcp_transport_err,
                    rollback_reason=selection.reason,
                )
                LOG.warning(
                    "Pre-response failure on %s (%s); attempting failover",
                    backend.url,
                    err_str,
                )
                continue

            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
                pool.release_backend(backend)

        if last_was_read_timeout:
            self._send_local_json(
                504,
                {
                    "error": {
                        "type": "gateway_timeout",
                        "message": f"Upstream backend timed out: {last_error}",
                    }
                },
                head_only=(method == "HEAD"),
            )
            return

        if last_was_429 and last_error is None:
            self._send_local_json(
                429,
                {
                    "error": {
                        "type": "rate_limit_error",
                        "message": "Upstream backend returned HTTP 429 and no healthy alternate was available",
                    }
                },
                head_only=(method == "HEAD"),
            )
            return

        if not excluded:
            self._send_local_json(
                503,
                {
                    "error": {
                        "type": "service_unavailable",
                        "message": "No healthy upstream backends available",
                    }
                },
                head_only=(method == "HEAD"),
            )
            return

        self._send_local_json(
            502,
            {
                "error": {
                    "type": "bad_gateway",
                    "message": f"Upstream backend failed: {last_error or 'connection error'}",
                }
            },
            head_only=(method == "HEAD"),
        )

    def _stream_response_to_client(
        self, method: str, resp: http.client.HTTPResponse
    ) -> None:
        """Forward upstream status, headers, and body/SSE chunks with zero buffering."""
        raw_resp_headers = resp.headers.items()
        hop_by_hop = _collect_hop_by_hop_names(raw_resp_headers)
        no_body = _response_has_no_body(method, resp.status)

        upstream_chunked = resp.chunked
        upstream_cl = resp.headers.get("Content-Length") if not upstream_chunked else None

        # Decide downstream framing without buffering any response bytes.
        client_is_http11 = self.request_version >= "HTTP/1.1"
        use_chunked_output = False
        fixed_length: int | None = None

        if not no_body:
            if upstream_cl is not None:
                try:
                    fixed_length = int(upstream_cl.strip())
                except ValueError:
                    fixed_length = None
            if fixed_length is None:
                if client_is_http11:
                    use_chunked_output = True
                else:
                    # HTTP/1.0 does not support Transfer-Encoding: chunked.
                    self.close_connection = True

        reason = resp.reason or ""
        header_lines: list[str] = [f"HTTP/1.1 {resp.status} {reason}"]
        for key, value in raw_resp_headers:
            low = key.lower()
            if low in hop_by_hop:
                continue
            if low == "content-length" and use_chunked_output:
                continue
            header_lines.append(f"{key}: {value}")

        if use_chunked_output:
            header_lines.append("Transfer-Encoding: chunked")

        conn_hdr = "close" if self.close_connection else "keep-alive"
        header_lines.append(f"Connection: {conn_hdr}")
        header_blob = ("\r\n".join(header_lines) + "\r\n\r\n").encode("latin-1")

        # Write response status + headers immediately.
        self.wfile.write(header_blob)
        self.wfile.flush()

        if no_body:
            return

        streamed_bytes = 0
        try:
            while True:
                chunk = resp.read1(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                streamed_bytes += len(chunk)
                if use_chunked_output:
                    frame = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                    self.wfile.write(frame)
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()

            if use_chunked_output:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            elif fixed_length is not None and streamed_bytes != fixed_length:
                # Upstream closed early before Content-Length bytes; drop client socket
                # so the client observes truncation instead of hanging on keep-alive.
                self.close_connection = True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Client disconnected mid-stream (e.g. user aborted SSE generation).
            self.close_connection = True
        except http.client.IncompleteRead:
            # Upstream truncated chunked stream; close client socket to signal EOF error.
            self.close_connection = True


def build_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    backends: list[str] | None = None,
    overload_delta: int = DEFAULT_OVERLOAD_DELTA,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    read_timeout: float = DEFAULT_READ_TIMEOUT,
    health_interval: float = DEFAULT_HEALTH_INTERVAL,
    health_timeout: float = DEFAULT_HEALTH_TIMEOUT,
    health_fail_threshold: int = DEFAULT_HEALTH_FAIL_THRESHOLD,
    health_path: str = DEFAULT_HEALTH_PATH,
    api_key_file: str | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    keepalive_timeout: float = DEFAULT_KEEPALIVE_TIMEOUT,
    start_health_monitor: bool = True,
) -> StickyProxyServer:
    """Create and optionally start health monitoring for a StickyProxyServer."""
    backend_list = backends if backends is not None else [
        u.strip() for u in DEFAULT_BACKENDS.split(",") if u.strip()
    ]
    pool = BackendPool(
        backend_urls=backend_list,
        overload_delta=overload_delta,
        connect_timeout=connect_timeout,
        health_interval=health_interval,
        health_timeout=health_timeout,
        health_fail_threshold=health_fail_threshold,
        health_path=health_path,
        api_key_file=api_key_file,
    )
    server = StickyProxyServer(
        (host, port),
        pool=pool,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        max_body_bytes=max_body_bytes,
        keepalive_timeout=keepalive_timeout,
    )
    if start_health_monitor:
        pool.start_health_checks()
    return server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-dependency Sticky Prefix-Cache Affinity Reverse Proxy for DP>=2 SGLang workers"
        )
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Listen address (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Listen port (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--backends",
        default=DEFAULT_BACKENDS,
        help=f"Comma-separated upstream backend URLs (default: {DEFAULT_BACKENDS})",
    )
    parser.add_argument(
        "--api-key-file",
        default=None,
        help="Optional file containing Bearer API key for active health probes",
    )
    parser.add_argument(
        "--overload-delta",
        type=int,
        default=DEFAULT_OVERLOAD_DELTA,
        help=f"Overflow when preferred in_flight >= min_in_flight + delta (default: {DEFAULT_OVERLOAD_DELTA})",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=DEFAULT_CONNECT_TIMEOUT,
        help=f"Upstream TCP connect timeout in seconds (default: {DEFAULT_CONNECT_TIMEOUT})",
    )
    parser.add_argument(
        "--read-timeout",
        type=float,
        default=DEFAULT_READ_TIMEOUT,
        help=f"Upstream/client streaming read timeout in seconds (default: {DEFAULT_READ_TIMEOUT})",
    )
    parser.add_argument(
        "--health-interval",
        type=float,
        default=DEFAULT_HEALTH_INTERVAL,
        help=f"Background active health check interval in seconds (default: {DEFAULT_HEALTH_INTERVAL})",
    )
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=DEFAULT_HEALTH_TIMEOUT,
        help=f"Health probe HTTP response read timeout in seconds (default: {DEFAULT_HEALTH_TIMEOUT})",
    )
    parser.add_argument(
        "--health-fail-threshold",
        type=int,
        default=DEFAULT_HEALTH_FAIL_THRESHOLD,
        help=(
            "Consecutive non-connect health probe failures before marking unhealthy "
            f"(default: {DEFAULT_HEALTH_FAIL_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--health-path",
        default=DEFAULT_HEALTH_PATH,
        help=f"Health probe path on backends (default: {DEFAULT_HEALTH_PATH})",
    )
    parser.add_argument(
        "--max-body-bytes",
        type=int,
        default=DEFAULT_MAX_BODY_BYTES,
        help=f"Maximum request body size in bytes (default: {DEFAULT_MAX_BODY_BYTES})",
    )
    parser.add_argument(
        "--keepalive-timeout",
        type=float,
        default=DEFAULT_KEEPALIVE_TIMEOUT,
        help=f"Idle HTTP/1.1 client keep-alive timeout in seconds (default: {DEFAULT_KEEPALIVE_TIMEOUT})",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    backend_urls = [u.strip() for u in args.backends.split(",") if u.strip()]
    if not backend_urls:
        LOG.error("--backends must contain at least one valid backend URL")
        return 2
    if not (0 <= args.port <= 65535):
        LOG.error("--port must be between 0 and 65535")
        return 2
    if args.overload_delta < 1:
        LOG.error("--overload-delta must be >= 1")
        return 2
    if (
        args.connect_timeout <= 0
        or args.read_timeout <= 0
        or args.health_interval <= 0
        or args.health_timeout <= 0
    ):
        LOG.error(
            "--connect-timeout, --read-timeout, --health-interval, and --health-timeout must be > 0"
        )
        return 2
    if args.health_fail_threshold < 1:
        LOG.error("--health-fail-threshold must be >= 1")
        return 2

    server = build_server(
        host=args.host,
        port=args.port,
        backends=backend_urls,
        overload_delta=args.overload_delta,
        connect_timeout=args.connect_timeout,
        read_timeout=args.read_timeout,
        health_interval=args.health_interval,
        health_timeout=args.health_timeout,
        health_fail_threshold=args.health_fail_threshold,
        health_path=args.health_path,
        api_key_file=args.api_key_file,
        max_body_bytes=args.max_body_bytes,
        keepalive_timeout=args.keepalive_timeout,
        start_health_monitor=True,
    )

    shutdown_started = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        LOG.info("Received signal %s; shutting down sticky proxy...", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    bound_host, bound_port = server.server_address[:2]
    LOG.info(
        "Sticky proxy listening on %s:%s -> backends=%s (overload_delta=%d, connect_timeout=%.1fs, read_timeout=%.1fs, health_interval=%.1fs, health_timeout=%.1fs, health_fail_threshold=%d)",
        bound_host,
        bound_port,
        [b.url for b in server.pool.backends],
        args.overload_delta,
        args.connect_timeout,
        args.read_timeout,
        args.health_interval,
        args.health_timeout,
        args.health_fail_threshold,
    )

    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        LOG.info("Sticky proxy stopped cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
