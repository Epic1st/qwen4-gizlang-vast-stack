#!/usr/bin/env python3
"""24/7 Continuous TPS, Latency & Auto-Optimization Monitor.

Collects 4-layer live telemetry for a multi-GPU SGLang + sticky-proxy + new-api
inference stack, classifies real-time bottlenecks, emits actionable tuning
recommendations, persists atomic JSON snapshots and rolling JSONL history,
serves a zero-dependency live HTTP status API, and optionally triggers
cooldown-protected automated tunnel recovery.

Pure Python 3.10+ standard library only.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import http.client
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import urllib.parse

LOG = logging.getLogger("tps_latency_monitor")

# ---------------------------------------------------------------------------
# Default configuration (loopback-only addresses, zero secrets)
# ---------------------------------------------------------------------------
DEFAULT_INTERVAL = 30.0
DEFAULT_PROXY_URL = "http://127.0.0.1:30000"
DEFAULT_SGLANG_URLS = "http://127.0.0.1:30011,http://127.0.0.1:30012"
DEFAULT_PROBE_PATH = "/metrics"
_PROBE_FALLBACK_STATUS_CODES: frozenset[int] = frozenset({401, 403, 404})
_PROBE_FALLBACK_PATHS: tuple[str, ...] = ("/health", "/v1/models")
DEFAULT_PROBE_TIMEOUT = 5.0
DEFAULT_RTT_WARN_MS = 2000.0
DEFAULT_STATE_FILE = "/opt/tps-monitor/metrics_latest.json"
DEFAULT_HISTORY_FILE = "/opt/tps-monitor/history.jsonl"
DEFAULT_MAX_HISTORY_LINES = 5000
DEFAULT_STATUS_HOST = "127.0.0.1"
DEFAULT_STATUS_PORT = 30090
DEFAULT_ACTION_COOLDOWN_SEC = 300.0
DEFAULT_ACTION_TIMEOUT_SEC = 30.0
DEFAULT_LOG_LEVEL = "INFO"

# Bottleneck classifier thresholds
FAST_TTFT_P95_MS = 5000.0
FAST_DECODE_TPS_MIN = 100.0
SATURATION_TTFT_P95_MS = 15000.0
SATURATION_QUEUE_MIN = 4
SATURATION_FAST_RTT_MS = 1000.0
TUNNEL_LOW_QUEUE_MAX = 3
CACHE_THRASH_HIT_RATE_MAX = 0.40
CACHE_THRASH_MIN_REQS_5M = 10
MIN_DECODE_WINDOW_MS = 500.0
GPU_IMBALANCE_DELTA_MIN = 8
GPU_IMBALANCE_SUSTAIN_CYCLES = 2
SCALE_4GPU_QUEUE_THRESHOLD = 8
SCALE_4GPU_KV_USAGE_THRESHOLD = 0.85
SCALE_4GPU_TTFT_P95_MS = 20000.0

MAX_RECENT_ALERTS = 50
STATUS_ALERTS_LIMIT = 10
MAX_ACTION_OUTPUT_CHARS = 500

# Prometheus exposition text line parser (handles quoted braces/escapes in labels).
_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)"
    r'(?:\{((?:[^"\\}]|"(?:\\.|[^"\\])*")*)\})?\s+'
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)"
    r"(?:\s+\d+)?$"
)

# SGLang metrics: summed vs averaged when multiple series/ranks appear on one node.
_SGLANG_SUM_METRICS: frozenset[str] = frozenset(
    {
        "sglang:num_running_reqs",
        "sglang:num_queue_reqs",
        "sglang:gen_throughput",
        "sglang:num_retracted_reqs",
        "sglang:num_retracted_reqs_total",
        "sglang:generation_tokens_total",
        "sglang:prompt_tokens_total",
        "sglang:cached_tokens_total",
    }
)
_SGLANG_AVG_METRICS: frozenset[str] = frozenset(
    {
        "sglang:token_usage",
        "sglang:cache_hit_rate",
        "sglang:spec_accept_length",
    }
)
_SGLANG_TRACKED_METRICS: frozenset[str] = _SGLANG_SUM_METRICS | _SGLANG_AVG_METRICS


# ---------------------------------------------------------------------------
# Low-latency HTTP connections
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def format_utc_iso(ts: float) -> str:
    """Format Unix timestamp as UTC ISO-8601 string."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_float(value: Any) -> float | None:
    """Convert value to a finite float or return None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def safe_int(value: Any, default: int = 0) -> int:
    """Convert value to int with safe fallback."""
    fval = safe_float(value)
    if fval is None:
        return default
    return int(round(fval))


def round_opt(value: float | None, digits: int = 2) -> float | None:
    """Round an optional float value."""
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Compute linear-interpolated (R-7) percentile in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return float(ordered[0])
    clamped = max(0.0, min(100.0, float(pct)))
    rank = (clamped / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = min(n - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def parse_url_list(raw: str) -> list[str]:
    """Split and deduplicate a comma-separated list of URLs."""
    seen: set[str] = set()
    urls: list[str] = []
    for part in raw.split(","):
        cleaned = normalize_base_url(part)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def normalize_base_url(raw_url: str) -> str:
    """Normalize a base HTTP/HTTPS URL without trailing slash."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid HTTP/HTTPS URL: {raw_url!r}")
    default_port = 443 if scheme == "https" else 80
    port = parsed.port if parsed.port is not None else default_port
    host = parsed.hostname
    host_fmt = f"[{host}]" if ":" in host else host
    netloc = host_fmt if port == default_port else f"{host_fmt}:{port}"
    path = parsed.path.rstrip("/")
    return f"{scheme}://{netloc}{path}"


def read_api_key_file(path_str: str) -> str | None:
    """Read an optional Bearer API key from disk without logging its contents."""
    cleaned = path_str.strip()
    if not cleaned:
        return None
    raw = Path(cleaned).expanduser().read_text(encoding="utf-8").strip()
    if not raw:
        return None
    first_line = raw.splitlines()[0].strip()
    if first_line.lower().startswith("bearer "):
        first_line = first_line[7:].strip()
    return first_line or None


def build_readonly_sqlite_uri(db_spec: str) -> str:
    """Build a SQLite URI strictly enforcing mode=ro."""
    spec = db_spec.strip()
    if spec.startswith("file:"):
        parsed = urllib.parse.urlsplit(spec)
        params = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
        params["mode"] = "ro"
        return urllib.parse.urlunsplit(
            (
                parsed.scheme,
                parsed.netloc,
                parsed.path,
                urllib.parse.urlencode(params),
                parsed.fragment,
            )
        )
    resolved = Path(spec).expanduser().resolve()
    return f"{resolved.as_uri()}?mode=ro"


def atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 LF text to target via sibling temp file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(content)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _http_get(
    url: str,
    timeout: float,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, float, float]:
    """Perform an HTTP GET and return (status, body, ttfb_ms, total_rtt_ms)."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = parsed.hostname
    if not host:
        raise ValueError(f"Missing hostname in URL: {url!r}")
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"

    conn: http.client.HTTPConnection
    if scheme == "https":
        conn = NoDelayHTTPSConnection(host, port, timeout=timeout)
    else:
        conn = NoDelayHTTPConnection(host, port, timeout=timeout)

    req_headers = {
        "User-Agent": "tps-latency-monitor/1.0",
        "Connection": "close",
    }
    if headers:
        req_headers.update(headers)

    t0 = time.perf_counter()
    try:
        conn.request("GET", target, headers=req_headers)
        resp = conn.getresponse()
        ttfb_ms = (time.perf_counter() - t0) * 1000.0
        body = resp.read()
        total_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status, body, ttfb_ms, total_ms
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Layer 1: Read-Only new-api / one-api SQLite Telemetry
# ---------------------------------------------------------------------------
def _parse_other_dict(other_raw: Any) -> dict[str, Any] | None:
    """Safely parse logs.other JSON payload into a dict."""
    if other_raw is None:
        return None
    if isinstance(other_raw, dict):
        return other_raw
    if not isinstance(other_raw, str):
        return None
    text = other_raw.strip()
    if not text or not text.startswith("{"):
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_frt_ms(other_raw: Any) -> float | None:
    """Safely extract numeric frt (First Response Time in ms) from logs.other JSON."""
    parsed = _parse_other_dict(other_raw)
    if parsed is None:
        return None
    val = safe_float(parsed.get("frt"))
    return val if (val is not None and val > 0.0) else None


def _parse_elapsed_ms(other_raw: Any) -> float | None:
    """Safely extract total elapsed_ms from logs.other.admin_info.request_policy[-1]."""
    parsed = _parse_other_dict(other_raw)
    if parsed is None:
        return None
    admin_info = parsed.get("admin_info")
    if not isinstance(admin_info, dict):
        return None
    request_policy = admin_info.get("request_policy")
    if not isinstance(request_policy, list) or not request_policy:
        return None
    last_entry = request_policy[-1]
    if not isinstance(last_entry, dict):
        return None
    val = safe_float(last_entry.get("elapsed_ms"))
    return val if (val is not None and val > 0.0) else None


def _parse_other_timing_ms(other_raw: Any) -> tuple[float | None, float | None]:
    """Extract (frt_ms, elapsed_ms) from logs.other JSON in a single parse pass."""
    parsed = _parse_other_dict(other_raw)
    if parsed is None:
        return None, None
    frt_val = safe_float(parsed.get("frt"))
    frt_ms = frt_val if (frt_val is not None and frt_val > 0.0) else None
    elapsed_ms = _parse_elapsed_ms(parsed)
    return frt_ms, elapsed_ms


def _summarize_window_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one rolling window of new-api log rows."""
    req_count = 0
    err_count = 0
    ttft_vals: list[float] = []
    decode_tps_vals: list[float] = []
    excluded_short_decode = 0
    e2e_tps_vals: list[float] = []
    prompt_vals: list[float] = []
    completion_total = 0
    prompt_total = 0
    distinct_tokens: set[str] = set()
    distinct_users: set[str] = set()

    per_channel_raw: dict[str, dict[str, Any]] = {}

    for row in rows:
        row_type = row["type"]
        if row_type not in (2, 5):
            continue

        ch_id = row.get("channel_id")
        ch_key = str(ch_id) if ch_id is not None else "unknown"
        ch_name = row.get("channel_name") or ""
        ch_bucket = per_channel_raw.get(ch_key)
        if ch_bucket is None:
            ch_bucket = {
                "channel_id": ch_id,
                "channel_name": ch_name,
                "request_count": 0,
                "error_count": 0,
                "ttft_vals": [],
                "decode_tps_vals": [],
                "excluded_short_decode": 0,
                "e2e_tps_vals": [],
                "prompt_vals": [],
                "completion_tokens_total": 0,
            }
            per_channel_raw[ch_key] = ch_bucket
        elif not ch_bucket["channel_name"] and ch_name:
            ch_bucket["channel_name"] = ch_name

        # Distinct active users and tokens across requests/errors.
        user_id = row.get("user_id")
        username = row.get("username")
        if user_id is not None and str(user_id).strip() not in ("", "0"):
            distinct_users.add(f"id:{user_id}")
        elif isinstance(username, str) and username.strip():
            distinct_users.add(f"name:{username.strip()}")

        token_id = row.get("token_id")
        token_name = row.get("token_name")
        if token_id is not None and str(token_id).strip() not in ("", "0"):
            distinct_tokens.add(f"id:{token_id}")
        elif isinstance(token_name, str) and token_name.strip():
            distinct_tokens.add(f"name:{token_name.strip()}")

        if row_type == 5:
            err_count += 1
            ch_bucket["error_count"] += 1
            continue

        # type == 2 (completion)
        req_count += 1
        ch_bucket["request_count"] += 1

        ptok = safe_float(row.get("prompt_tokens"))
        if ptok is not None and ptok >= 0.0:
            prompt_vals.append(ptok)
            prompt_total += int(round(ptok))
            ch_bucket["prompt_vals"].append(ptok)

        ctok = safe_float(row.get("completion_tokens"))
        if ctok is not None and ctok > 0.0:
            completion_total += int(round(ctok))
            ch_bucket["completion_tokens_total"] += int(round(ctok))

        frt_ms, elapsed_ms = _parse_other_timing_ms(row.get("other"))
        if frt_ms is not None:
            ttft_vals.append(frt_ms)
            ch_bucket["ttft_vals"].append(frt_ms)

        use_time = safe_float(row.get("use_time"))
        # Prefer sub-second elapsed_ms from other.admin_info.request_policy[-1]
        # over integer-second use_time when available.
        total_ms: float | None = None
        if elapsed_ms is not None and elapsed_ms > 0.0:
            total_ms = elapsed_ms
        elif use_time is not None and use_time > 0.0:
            total_ms = use_time * 1000.0

        is_stream_raw = row.get("is_stream")
        # Treat missing/NULL is_stream as eligible when frt is present;
        # explicitly non-streaming (0/False) rows have frt == full response time.
        stream_eligible = is_stream_raw is None or bool(is_stream_raw)

        if ctok is not None and ctok > 0.0 and total_ms is not None and total_ms > 0.0:
            e2e_tps = ctok / max(0.05, total_ms / 1000.0)
            e2e_tps_vals.append(e2e_tps)
            ch_bucket["e2e_tps_vals"].append(e2e_tps)

            if stream_eligible and frt_ms is not None:
                # Exclude buffered < 500 ms decode windows (e.g. EOF tool-call bursts)
                # so sub-half-second flushes do not skew decode_tps p90/mean upward.
                decode_window_ms = total_ms - frt_ms
                if decode_window_ms >= MIN_DECODE_WINDOW_MS:
                    decode_tps = ctok / (decode_window_ms / 1000.0)
                    decode_tps_vals.append(decode_tps)
                    ch_bucket["decode_tps_vals"].append(decode_tps)
                else:
                    excluded_short_decode += 1
                    ch_bucket["excluded_short_decode"] += 1

    total_events = req_count + err_count
    error_rate_pct = (
        round((err_count / total_events) * 100.0, 2) if total_events > 0 else 0.0
    )

    per_channel: dict[str, dict[str, Any]] = {}
    for ch_key, b in sorted(per_channel_raw.items()):
        ch_total = b["request_count"] + b["error_count"]
        per_channel[ch_key] = {
            "channel_id": b["channel_id"],
            "channel_name": b["channel_name"],
            "request_count": b["request_count"],
            "error_count": b["error_count"],
            "error_rate_pct": (
                round((b["error_count"] / ch_total) * 100.0, 2)
                if ch_total > 0
                else 0.0
            ),
            "ttft_ms_p50": round_opt(percentile(b["ttft_vals"], 50)),
            "ttft_ms_p95": round_opt(percentile(b["ttft_vals"], 95)),
            "decode_tps_p50": round_opt(percentile(b["decode_tps_vals"], 50)),
            "decode_tps_mean": (
                round(sum(b["decode_tps_vals"]) / len(b["decode_tps_vals"]), 2)
                if b["decode_tps_vals"]
                else None
            ),
            "e2e_tps_p50": round_opt(percentile(b["e2e_tps_vals"], 50)),
            "prompt_tokens_p50": round_opt(percentile(b["prompt_vals"], 50)),
            "completion_tokens_total": b["completion_tokens_total"],
        }

    return {
        "request_count": req_count,
        "error_count": err_count,
        "total_events": total_events,
        "error_rate_pct": error_rate_pct,
        "ttft_ms": {
            "count": len(ttft_vals),
            "p50": round_opt(percentile(ttft_vals, 50)),
            "p95": round_opt(percentile(ttft_vals, 95)),
            "max": round_opt(max(ttft_vals)) if ttft_vals else None,
            "mean": (
                round(sum(ttft_vals) / len(ttft_vals), 2) if ttft_vals else None
            ),
        },
        "decode_tps": {
            "count": len(decode_tps_vals),
            "excluded_short_count": excluded_short_decode,
            "p50": round_opt(percentile(decode_tps_vals, 50)),
            "p90": round_opt(percentile(decode_tps_vals, 90)),
            "mean": (
                round(sum(decode_tps_vals) / len(decode_tps_vals), 2)
                if decode_tps_vals
                else None
            ),
        },
        "e2e_tps": {
            "count": len(e2e_tps_vals),
            "p50": round_opt(percentile(e2e_tps_vals, 50)),
            "p90": round_opt(percentile(e2e_tps_vals, 90)),
            "mean": (
                round(sum(e2e_tps_vals) / len(e2e_tps_vals), 2)
                if e2e_tps_vals
                else None
            ),
        },
        "prompt_tokens": {
            "count": len(prompt_vals),
            "p50": round_opt(percentile(prompt_vals, 50)),
            "p95": round_opt(percentile(prompt_vals, 95)),
            "max": round_opt(max(prompt_vals)) if prompt_vals else None,
            "mean": (
                round(sum(prompt_vals) / len(prompt_vals), 2)
                if prompt_vals
                else None
            ),
            "total": prompt_total,
        },
        "completion_tokens_total": completion_total,
        "active_distinct_tokens": len(distinct_tokens),
        "active_distinct_users": len(distinct_users),
        "per_channel": per_channel,
    }


def collect_newapi_metrics(db_spec: str, now_ts: float) -> dict[str, Any]:
    """Collect rolling 5m and 15m metrics from one-api.db in strict mode=ro."""
    spec = db_spec.strip()
    if not spec:
        return {
            "enabled": False,
            "available": False,
            "error": None,
            "query_ms": None,
            "window_5m": _summarize_window_rows([]),
            "window_15m": _summarize_window_rows([]),
        }

    t0 = time.perf_counter()
    uri = build_readonly_sqlite_uri(spec)
    ts_5m = now_ts - 300.0
    ts_15m = now_ts - 900.0

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 2000")

        col_info = conn.execute("PRAGMA table_info(logs)").fetchall()
        existing_cols = {str(r[1]).lower() for r in col_info}
        if not existing_cols:
            raise sqlite3.OperationalError("Table 'logs' not found in database")

        desired_cols = (
            "created_at",
            "type",
            "prompt_tokens",
            "completion_tokens",
            "use_time",
            "is_stream",
            "other",
            "channel_id",
            "channel_name",
            "token_id",
            "token_name",
            "user_id",
            "username",
        )
        select_exprs = [
            col if col in existing_cols else f"NULL AS {col}"
            for col in desired_cols
        ]
        sql = (
            f"SELECT {', '.join(select_exprs)} "
            "FROM logs "
            "WHERE type IN (2, 5) AND created_at >= ?"
        )
        cursor = conn.execute(sql, (int(math.floor(ts_15m)),))
        rows_15m: list[dict[str, Any]] = []
        rows_5m: list[dict[str, Any]] = []
        for raw_row in cursor.fetchall():
            rec = dict(zip(desired_cols, raw_row))
            created = safe_float(rec.get("created_at"))
            if created is None or created < ts_15m:
                continue
            rows_15m.append(rec)
            if created >= ts_5m:
                rows_5m.append(rec)

        query_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "enabled": True,
            "available": True,
            "error": None,
            "query_ms": query_ms,
            "window_5m": _summarize_window_rows(rows_5m),
            "window_15m": _summarize_window_rows(rows_15m),
        }
    except (sqlite3.Error, OSError, ValueError) as exc:
        query_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "enabled": True,
            "available": False,
            "error": f"newapi-db: {exc}",
            "query_ms": query_ms,
            "window_5m": _summarize_window_rows([]),
            "window_15m": _summarize_window_rows([]),
        }
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Layer 2: Sticky Proxy /proxy-stats Collector
# ---------------------------------------------------------------------------
def _counter_delta(curr: int, prev: int | None) -> int:
    """Compute monotonic counter delta handling process restarts safely."""
    if prev is None:
        return 0
    if curr >= prev:
        return curr - prev
    return curr


def collect_proxy_stats(
    proxy_url: str,
    timeout: float,
    prev_totals: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, int] | None]:
    """Poll Sticky Proxy GET /proxy-stats and compute rates & deltas."""
    cleaned = proxy_url.strip()
    if not cleaned:
        return (
            {
                "enabled": False,
                "available": False,
                "url": "",
                "error": None,
                "probe_rtt_ms": None,
            },
            prev_totals,
        )

    try:
        base = normalize_base_url(cleaned)
    except ValueError as exc:
        return (
            {
                "enabled": True,
                "available": False,
                "url": cleaned,
                "error": str(exc),
                "probe_rtt_ms": None,
            },
            prev_totals,
        )

    stats_url = base if base.endswith("/proxy-stats") else f"{base}/proxy-stats"
    try:
        status, body, _ttfb_ms, total_ms = _http_get(
            stats_url, timeout=timeout, headers={"Accept": "application/json"}
        )
        if status != 200:
            return (
                {
                    "enabled": True,
                    "available": False,
                    "url": stats_url,
                    "http_status": status,
                    "error": f"proxy returned HTTP {status}",
                    "probe_rtt_ms": round(total_ms, 2),
                },
                prev_totals,
            )
        payload = json.loads(body.decode("utf-8", errors="replace"))
        if not isinstance(payload, dict):
            raise ValueError("proxy-stats JSON payload is not an object")
    except (OSError, http.client.HTTPException, json.JSONDecodeError, ValueError) as exc:
        return (
            {
                "enabled": True,
                "available": False,
                "url": stats_url,
                "error": f"proxy-stats: {exc}",
                "probe_rtt_ms": None,
            },
            prev_totals,
        )

    raw_backends = payload.get("backends")
    backends_normalized: dict[str, dict[str, Any]] = {}
    if isinstance(raw_backends, dict):
        for key, item in raw_backends.items():
            if isinstance(item, dict):
                b_url = str(item.get("url") or key)
                backends_normalized[b_url] = item
    elif isinstance(raw_backends, list):
        for idx, item in enumerate(raw_backends):
            if isinstance(item, dict):
                b_url = str(item.get("url") or f"backend-{idx}")
                backends_normalized[b_url] = item

    totals_raw = payload.get("totals")
    if not isinstance(totals_raw, dict):
        totals_raw = {}

    in_flight_per_backend: dict[str, int] = {}
    backends_summary: dict[str, dict[str, Any]] = {}
    weighted_ttfb_sum = 0.0
    weighted_ttfb_weight = 0
    unweighted_ttfb_vals: list[float] = []

    for b_url, b in backends_normalized.items():
        b_inflight = safe_int(b.get("in_flight"), 0)
        b_reqs = safe_int(b.get("total_requests"), 0)
        b_ttfb = safe_float(b.get("avg_ttfb_ms"))
        in_flight_per_backend[b_url] = b_inflight
        if b_ttfb is not None and b_ttfb > 0.0:
            unweighted_ttfb_vals.append(b_ttfb)
            if b_reqs > 0:
                weighted_ttfb_sum += b_ttfb * b_reqs
                weighted_ttfb_weight += b_reqs
        backends_summary[b_url] = {
            "healthy": bool(b.get("healthy", True)),
            "in_flight": b_inflight,
            "total_requests": b_reqs,
            "affinity_hits": safe_int(b.get("affinity_hits"), 0),
            "overload_overflows": safe_int(b.get("overload_overflows"), 0),
            "failover_retries": safe_int(b.get("failover_retries"), 0),
            "fail_open_requests": safe_int(b.get("fail_open_requests"), 0),
            "errors": safe_int(b.get("errors"), 0),
            "avg_ttfb_ms": round_opt(b_ttfb) if b_ttfb is not None else 0.0,
            "consecutive_failures": safe_int(b.get("consecutive_failures"), 0),
            "last_failure_kind": b.get("last_failure_kind"),
            "last_error": b.get("last_error"),
        }

    total_backends = safe_int(
        payload.get("total_backends"), len(backends_summary)
    )
    healthy_backends = safe_int(
        payload.get("healthy_backends"),
        sum(1 for b in backends_summary.values() if b["healthy"]),
    )
    fail_open_backends = safe_int(payload.get("fail_open_backends"), 0)
    overload_delta = safe_int(payload.get("overload_delta"), 8)

    total_requests = safe_int(
        totals_raw.get("total_requests", payload.get("total_requests")),
        sum(b["total_requests"] for b in backends_summary.values()),
    )
    affinity_hits = safe_int(
        totals_raw.get("affinity_hits", payload.get("affinity_hits")),
        sum(b["affinity_hits"] for b in backends_summary.values()),
    )
    overload_overflows = safe_int(
        totals_raw.get("overload_overflows", payload.get("overload_overflows")),
        sum(b["overload_overflows"] for b in backends_summary.values()),
    )
    failover_retries = safe_int(
        totals_raw.get("failover_retries", payload.get("failover_retries")),
        sum(b["failover_retries"] for b in backends_summary.values()),
    )
    fail_open_requests = safe_int(
        totals_raw.get("fail_open_requests", payload.get("fail_open_requests")),
        sum(b["fail_open_requests"] for b in backends_summary.values()),
    )
    errors = safe_int(
        totals_raw.get("errors", payload.get("errors")),
        sum(b["errors"] for b in backends_summary.values()),
    )
    in_flight_total = safe_int(
        totals_raw.get("in_flight", payload.get("in_flight")),
        sum(in_flight_per_backend.values()),
    )

    affinity_hit_rate_pct: float | None = (
        round((affinity_hits / total_requests) * 100.0, 2)
        if total_requests > 0
        else None
    )

    top_ttfb = safe_float(payload.get("avg_ttfb_ms"))
    if top_ttfb is not None:
        avg_ttfb_ms = round(top_ttfb, 2)
    elif weighted_ttfb_weight > 0:
        avg_ttfb_ms = round(weighted_ttfb_sum / weighted_ttfb_weight, 2)
    elif unweighted_ttfb_vals:
        avg_ttfb_ms = round(
            sum(unweighted_ttfb_vals) / len(unweighted_ttfb_vals), 2
        )
    else:
        avg_ttfb_ms = 0.0

    curr_totals = {
        "total_requests": total_requests,
        "affinity_hits": affinity_hits,
        "overload_overflows": overload_overflows,
        "failover_retries": failover_retries,
        "fail_open_requests": fail_open_requests,
        "errors": errors,
    }
    deltas = {
        k: _counter_delta(v, prev_totals.get(k) if prev_totals else None)
        for k, v in curr_totals.items()
    }
    delta_affinity_hit_rate_pct: float | None = (
        round((deltas["affinity_hits"] / deltas["total_requests"]) * 100.0, 2)
        if deltas["total_requests"] > 0
        else None
    )

    in_flight_vals = list(in_flight_per_backend.values())
    in_flight_spread = (
        (max(in_flight_vals) - min(in_flight_vals))
        if len(in_flight_vals) >= 2
        else 0
    )

    result = {
        "enabled": True,
        "available": True,
        "url": stats_url,
        "error": None,
        "probe_rtt_ms": round(total_ms, 2),
        "uptime_seconds": round_opt(safe_float(payload.get("uptime_seconds"))),
        "healthy_backends": healthy_backends,
        "fail_open_backends": fail_open_backends,
        "total_backends": total_backends,
        "overload_delta": overload_delta,
        "in_flight_total": in_flight_total,
        "in_flight_per_backend": in_flight_per_backend,
        "in_flight_spread": in_flight_spread,
        "total_requests": total_requests,
        "affinity_hits": affinity_hits,
        "affinity_hit_rate_pct": affinity_hit_rate_pct,
        "delta_affinity_hit_rate_pct": delta_affinity_hit_rate_pct,
        "overload_overflows": overload_overflows,
        "failover_retries": failover_retries,
        "fail_open_requests": fail_open_requests,
        "errors": errors,
        "avg_ttfb_ms": avg_ttfb_ms,
        "deltas": deltas,
        "backends": backends_summary,
    }
    return result, curr_totals


# ---------------------------------------------------------------------------
# Layer 3 & Layer 4: SGLang Prometheus /metrics + Tunnel / Socket Health
# ---------------------------------------------------------------------------
def parse_sglang_prometheus(text: str) -> dict[str, float]:
    """Parse target SGLang Prometheus metrics from exposition text."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        metric_name = match.group(1)
        if metric_name not in _SGLANG_TRACKED_METRICS:
            continue
        val = safe_float(match.group(3))
        if val is None or val < 0.0:
            continue
        sums[metric_name] = sums.get(metric_name, 0.0) + val
        counts[metric_name] = counts.get(metric_name, 0) + 1

    parsed: dict[str, float] = {}
    for name, total in sums.items():
        if name in _SGLANG_AVG_METRICS and counts.get(name, 0) > 0:
            parsed[name] = total / counts[name]
        else:
            parsed[name] = total
    return parsed


def _tcp_probe(host: str, port: int, timeout: float) -> tuple[bool, float | None, bool, str | None]:
    """Measure TCP connect RTT in ms. Returns (ok, rtt_ms, timed_out, error)."""
    t0 = time.perf_counter()
    sock: socket.socket | None = None
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        return True, rtt_ms, False, None
    except (TimeoutError, socket.timeout) as exc:
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        return False, rtt_ms, True, f"tcp timeout: {exc}"
    except OSError as exc:
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        return False, rtt_ms, False, f"tcp error: {exc}"
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


def _normalize_probe_path(path: str) -> str:
    """Normalize an HTTP probe path to always start with '/'."""
    cleaned = (path or "").strip()
    if not cleaned:
        return DEFAULT_PROBE_PATH
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned}"
    return cleaned


def _probe_single_sglang_backend(
    base_url: str,
    timeout: float,
    rtt_warn_ms: float,
    api_key: str | None,
    prev_state: dict[str, Any] | None,
    now_ts: float,
    probe_path: str = DEFAULT_PROBE_PATH,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Probe one inference backend for Layer 3 metrics and Layer 4 socket/HTTP health."""
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    scheme = parsed.scheme.lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)

    norm_probe_path = _normalize_probe_path(probe_path)
    root_url = base_url.rstrip("/")
    if root_url.endswith(norm_probe_path) and norm_probe_path != "/":
        root_url = root_url[: -len(norm_probe_path)].rstrip("/")
    elif root_url.endswith("/metrics"):
        root_url = root_url[: -len("/metrics")].rstrip("/")

    paths_to_try: list[str] = [norm_probe_path]
    for fb_path in _PROBE_FALLBACK_PATHS:
        if fb_path not in paths_to_try:
            paths_to_try.append(fb_path)

    probe_path_used = norm_probe_path
    metrics_url = f"{root_url}{norm_probe_path}"

    tcp_ok, tcp_rtt_ms, tcp_timed_out, tcp_err = _tcp_probe(host, port, timeout)

    http_ok = False
    http_status: int | None = None
    http_ttfb_ms: float | None = None
    http_rtt_ms: float | None = None
    http_timed_out = False
    http_err: str | None = None
    raw_metrics: dict[str, float] = {}

    if tcp_ok:
        for idx, cand_path in enumerate(paths_to_try):
            cand_url = f"{root_url}{cand_path}"
            probe_path_used = cand_path
            metrics_url = cand_url
            accept_hdr = (
                "text/plain"
                if cand_path == "/metrics" or cand_path.endswith("/metrics")
                else "application/json, text/plain;q=0.9, */*;q=0.8"
            )
            req_headers = {"Accept": accept_hdr}
            if api_key:
                req_headers["Authorization"] = f"Bearer {api_key}"
            t0 = time.perf_counter()
            try:
                status, body, ttfb_ms, total_ms = _http_get(
                    cand_url, timeout=timeout, headers=req_headers
                )
                http_status = status
                http_ttfb_ms = ttfb_ms
                http_rtt_ms = total_ms
                if status == 200:
                    http_ok = True
                    http_err = None
                    http_timed_out = False
                    if cand_path == "/metrics" or cand_path.endswith("/metrics"):
                        raw_metrics = parse_sglang_prometheus(
                            body.decode("utf-8", errors="replace")
                        )
                    break
                http_err = f"HTTP {status} from {cand_path}"
                if status == 504:
                    http_timed_out = True
                if status in _PROBE_FALLBACK_STATUS_CODES and (idx + 1) < len(paths_to_try):
                    continue
                break
            except (TimeoutError, socket.timeout) as exc:
                http_rtt_ms = (time.perf_counter() - t0) * 1000.0
                http_timed_out = True
                http_err = f"http timeout on {cand_path}: {exc}"
                break
            except (OSError, http.client.HTTPException) as exc:
                http_rtt_ms = (time.perf_counter() - t0) * 1000.0
                http_err = f"http error on {cand_path}: {exc}"
                break
    else:
        http_err = tcp_err

    timed_out = tcp_timed_out or http_timed_out
    probe_rtt_ms = http_rtt_ms if http_rtt_ms is not None else tcp_rtt_ms
    probe_ok = tcp_ok and http_ok

    if probe_ok:
        if probe_rtt_ms is not None and probe_rtt_ms > rtt_warn_ms:
            tunnel_status = "slow"
        else:
            tunnel_status = "ok"
    elif timed_out:
        tunnel_status = "timeout"
    elif tcp_ok and http_status is not None:
        tunnel_status = "http_error"
    else:
        tunnel_status = "unreachable"

    degraded = (not probe_ok) or (
        probe_rtt_ms is not None and probe_rtt_ms > rtt_warn_ms
    )

    # Compute gauge + counter-delta fallbacks for SGLang metrics.
    dt = None
    if prev_state is not None:
        prev_ts = safe_float(prev_state.get("ts"))
        if prev_ts is not None and now_ts > prev_ts:
            dt = now_ts - prev_ts

    prev_raw: dict[str, float] = (
        prev_state.get("raw", {}) if isinstance(prev_state, dict) else {}
    )

    num_running = (
        int(round(raw_metrics["sglang:num_running_reqs"]))
        if "sglang:num_running_reqs" in raw_metrics
        else None
    )
    num_queue = (
        int(round(raw_metrics["sglang:num_queue_reqs"]))
        if "sglang:num_queue_reqs" in raw_metrics
        else None
    )
    token_usage = round_opt(raw_metrics.get("sglang:token_usage"), 4)
    spec_accept_len = round_opt(raw_metrics.get("sglang:spec_accept_length"), 3)

    # Cache hit rate: prefer Prometheus counter deltas
    # (sglang:cached_tokens_total / sglang:prompt_tokens_total) whenever both
    # counters are present and incrementing, since UnifiedRadixCache's
    # sglang:cache_hit_rate gauge intermittently resets to 0.0 during decode ticks.
    # Fall back to the gauge ONLY if gauge > 0 or if counters aren't exposed.
    has_cache_counters = (
        "sglang:cached_tokens_total" in raw_metrics
        and "sglang:prompt_tokens_total" in raw_metrics
    )
    gauge_cache_hit_rate = round_opt(raw_metrics.get("sglang:cache_hit_rate"), 4)
    cache_hit_rate: float | None = None
    cache_hit_rate_source: str | None = None

    if (
        has_cache_counters
        and "sglang:cached_tokens_total" in prev_raw
        and "sglang:prompt_tokens_total" in prev_raw
    ):
        curr_cached = raw_metrics["sglang:cached_tokens_total"]
        prev_cached = prev_raw["sglang:cached_tokens_total"]
        curr_prompt = raw_metrics["sglang:prompt_tokens_total"]
        prev_prompt = prev_raw["sglang:prompt_tokens_total"]
        if curr_prompt >= prev_prompt and curr_cached >= prev_cached:
            d_prompt = curr_prompt - prev_prompt
            d_cached = curr_cached - prev_cached
        else:
            # Handle SGLang worker restart (monotonic counter reset).
            d_prompt = curr_prompt
            d_cached = curr_cached
        if d_prompt > 0.0:
            cache_hit_rate = round(min(1.0, max(0.0, d_cached / d_prompt)), 4)
            cache_hit_rate_source = "counter_delta"

    if cache_hit_rate is None and gauge_cache_hit_rate is not None:
        if gauge_cache_hit_rate > 0.0 or not has_cache_counters:
            cache_hit_rate = gauge_cache_hit_rate
            cache_hit_rate_source = "gauge"

    # Generation throughput: prefer gauge, fallback to counter delta / dt.
    gen_throughput = round_opt(raw_metrics.get("sglang:gen_throughput"), 2)
    if (
        gen_throughput is None
        and dt is not None
        and dt > 0.0
        and "sglang:generation_tokens_total" in raw_metrics
        and "sglang:generation_tokens_total" in prev_raw
    ):
        curr_gt = raw_metrics["sglang:generation_tokens_total"]
        prev_gt = prev_raw["sglang:generation_tokens_total"]
        d_gt = (curr_gt - prev_gt) if curr_gt >= prev_gt else curr_gt
        gen_throughput = round(d_gt / dt, 2)

    # Retracted requests: supports gauge or monotonic counter with delta fallback.
    retracted_key = (
        "sglang:num_retracted_reqs"
        if "sglang:num_retracted_reqs" in raw_metrics
        else (
            "sglang:num_retracted_reqs_total"
            if "sglang:num_retracted_reqs_total" in raw_metrics
            else None
        )
    )
    retracted_val: int | None = None
    retracted_delta: int = 0
    if retracted_key is not None:
        retracted_val = int(round(raw_metrics[retracted_key]))
        if retracted_key in prev_raw:
            prev_ret = int(round(prev_raw[retracted_key]))
            retracted_delta = _counter_delta(retracted_val, prev_ret)

    next_state = (
        {"ts": now_ts, "raw": raw_metrics}
        if probe_ok
        else prev_state
    )

    sglang_entry = {
        "url": base_url,
        "metrics_url": metrics_url,
        "probe_path": probe_path_used,
        "reachable": probe_ok,
        "probe_rtt_ms": round_opt(probe_rtt_ms, 2),
        "num_running_reqs": num_running,
        "num_queue_reqs": num_queue,
        "token_usage": token_usage,
        "cache_hit_rate": cache_hit_rate,
        "cache_hit_rate_source": cache_hit_rate_source,
        "cached_tokens_counter_exposed": has_cache_counters,
        "gen_throughput_tps": gen_throughput,
        "spec_accept_length": spec_accept_len,
        "num_retracted_reqs": retracted_val,
        "num_retracted_reqs_delta": retracted_delta,
        "error": None if probe_ok else (http_err or tcp_err),
    }
    tunnel_entry = {
        "url": base_url,
        "host": host,
        "port": port,
        "status": tunnel_status,
        "degraded": degraded,
        "timed_out": timed_out,
        "tcp_ok": tcp_ok,
        "tcp_rtt_ms": round_opt(tcp_rtt_ms, 2),
        "http_ok": http_ok,
        "http_status": http_status,
        "probe_path": probe_path_used,
        "http_ttfb_ms": round_opt(http_ttfb_ms, 2),
        "probe_rtt_ms": round_opt(probe_rtt_ms, 2),
        "error": None if probe_ok else (http_err or tcp_err),
    }
    return sglang_entry, tunnel_entry, next_state


def collect_sglang_and_tunnel(
    sglang_urls: Sequence[str],
    timeout: float,
    rtt_warn_ms: float,
    api_key: str | None,
    prev_states: dict[str, dict[str, Any]],
    now_ts: float,
    probe_path: str = DEFAULT_PROBE_PATH,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Probe all SGLang backends concurrently for Layer 3 + Layer 4 telemetry."""
    urls = [u for u in sglang_urls if u]
    if not urls:
        empty_l3 = {
            "enabled": False,
            "total_backends": 0,
            "reachable_backends": 0,
            "total_running_reqs": 0,
            "total_queue_reqs": 0,
            "avg_token_usage": None,
            "max_token_usage": None,
            "avg_cache_hit_rate": None,
            "min_cache_hit_rate": None,
            "cached_tokens_counter_exposed": False,
            "cache_hit_rate_counter_backed": False,
            "total_gen_throughput_tps": None,
            "avg_spec_accept_length": None,
            "total_retracted_reqs": 0,
            "total_retracted_reqs_delta": 0,
            "backends": {},
        }
        empty_l4 = {
            "enabled": False,
            "rtt_warn_ms": rtt_warn_ms,
            "total_backends": 0,
            "reachable_backends": 0,
            "slow_backends": 0,
            "timeout_backends": 0,
            "unreachable_backends": 0,
            "max_tcp_rtt_ms": None,
            "max_probe_rtt_ms": None,
            "avg_probe_rtt_ms": None,
            "tunnel_degraded": False,
            "backends": {},
        }
        return empty_l3, empty_l4, dict(prev_states)

    sglang_map: dict[str, dict[str, Any]] = {}
    tunnel_map: dict[str, dict[str, Any]] = {}
    next_states: dict[str, dict[str, Any]] = dict(prev_states)

    workers = min(16, max(1, len(urls)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                _probe_single_sglang_backend,
                url,
                timeout,
                rtt_warn_ms,
                api_key,
                prev_states.get(url),
                now_ts,
                probe_path,
            ): url
            for url in urls
        }
        for fut in as_completed(future_map):
            url = future_map[fut]
            sg_entry, tun_entry, nxt = fut.result()
            sglang_map[url] = sg_entry
            tunnel_map[url] = tun_entry
            if nxt is not None:
                next_states[url] = nxt

    # Preserve input URL ordering for deterministic output.
    ordered_sg = {u: sglang_map[u] for u in urls}
    ordered_tun = {u: tunnel_map[u] for u in urls}

    reachable_sg = [b for b in ordered_sg.values() if b["reachable"]]
    running_vals = [
        b["num_running_reqs"] for b in reachable_sg if b["num_running_reqs"] is not None
    ]
    queue_vals = [
        b["num_queue_reqs"] for b in reachable_sg if b["num_queue_reqs"] is not None
    ]
    usage_vals = [
        b["token_usage"] for b in reachable_sg if b["token_usage"] is not None
    ]
    hit_vals = [
        b["cache_hit_rate"] for b in reachable_sg if b["cache_hit_rate"] is not None
    ]
    gen_vals = [
        b["gen_throughput_tps"]
        for b in reachable_sg
        if b["gen_throughput_tps"] is not None
    ]
    spec_vals = [
        b["spec_accept_length"]
        for b in reachable_sg
        if b["spec_accept_length"] is not None
    ]
    retracted_vals = [
        b["num_retracted_reqs"]
        for b in reachable_sg
        if b["num_retracted_reqs"] is not None
    ]
    retracted_deltas = [b["num_retracted_reqs_delta"] for b in reachable_sg]
    cached_counter_exposed = any(
        bool(b.get("cached_tokens_counter_exposed")) for b in reachable_sg
    )
    cache_hit_rate_counter_backed = any(
        b.get("cache_hit_rate") is not None
        and b.get("cache_hit_rate_source") == "counter_delta"
        for b in reachable_sg
    )

    layer3 = {
        "enabled": True,
        "total_backends": len(urls),
        "reachable_backends": len(reachable_sg),
        "total_running_reqs": sum(running_vals),
        "total_queue_reqs": sum(queue_vals),
        "avg_token_usage": (
            round(sum(usage_vals) / len(usage_vals), 4) if usage_vals else None
        ),
        "max_token_usage": round(max(usage_vals), 4) if usage_vals else None,
        "avg_cache_hit_rate": (
            round(sum(hit_vals) / len(hit_vals), 4) if hit_vals else None
        ),
        "min_cache_hit_rate": round(min(hit_vals), 4) if hit_vals else None,
        "cached_tokens_counter_exposed": cached_counter_exposed,
        "cache_hit_rate_counter_backed": cache_hit_rate_counter_backed,
        "total_gen_throughput_tps": (
            round(sum(gen_vals), 2) if gen_vals else None
        ),
        "avg_spec_accept_length": (
            round(sum(spec_vals) / len(spec_vals), 3) if spec_vals else None
        ),
        "total_retracted_reqs": sum(retracted_vals),
        "total_retracted_reqs_delta": sum(retracted_deltas),
        "backends": ordered_sg,
    }

    tun_entries = list(ordered_tun.values())
    tcp_rtts = [t["tcp_rtt_ms"] for t in tun_entries if t["tcp_rtt_ms"] is not None]
    probe_rtts = [
        t["probe_rtt_ms"] for t in tun_entries if t["probe_rtt_ms"] is not None
    ]
    slow_count = sum(1 for t in tun_entries if t["status"] == "slow")
    timeout_count = sum(1 for t in tun_entries if t["timed_out"])
    unreachable_count = sum(
        1 for t in tun_entries if t["status"] in ("unreachable", "http_error")
    )
    reachable_tun = sum(1 for t in tun_entries if t["tcp_ok"] and t["http_ok"])
    tunnel_degraded = any(t["degraded"] for t in tun_entries)

    layer4 = {
        "enabled": True,
        "rtt_warn_ms": rtt_warn_ms,
        "total_backends": len(urls),
        "reachable_backends": reachable_tun,
        "slow_backends": slow_count,
        "timeout_backends": timeout_count,
        "unreachable_backends": unreachable_count,
        "max_tcp_rtt_ms": round(max(tcp_rtts), 2) if tcp_rtts else None,
        "max_probe_rtt_ms": round(max(probe_rtts), 2) if probe_rtts else None,
        "avg_probe_rtt_ms": (
            round(sum(probe_rtts) / len(probe_rtts), 2) if probe_rtts else None
        ),
        "tunnel_degraded": tunnel_degraded,
        "backends": ordered_tun,
    }
    return layer3, layer4, next_states


# ---------------------------------------------------------------------------
# Bottleneck Classifier & Actionable Auto-Tuning Engine
# ---------------------------------------------------------------------------
def classify_bottleneck(
    layer1: dict[str, Any],
    layer2: dict[str, Any],
    layer3: dict[str, Any],
    layer4: dict[str, Any],
    *,
    rtt_warn_ms: float = DEFAULT_RTT_WARN_MS,
    prev_imbalance_streak: int = 0,
    imbalance_sustain_cycles: int = GPU_IMBALANCE_SUSTAIN_CYCLES,
) -> tuple[dict[str, Any], int]:
    """Classify the current live bottleneck state and generate recommendations.

    Returns (diagnosis_dict, updated_imbalance_streak).
    """
    active_states: list[str] = []
    reasons: list[str] = []
    recommendations: list[dict[str, str]] = []
    alerts: list[dict[str, Any]] = []

    w5 = layer1.get("window_5m", {})
    reqs_5m = safe_int(w5.get("request_count"), 0)
    errors_5m = safe_int(w5.get("error_count"), 0)
    ttft_5m = w5.get("ttft_ms", {})
    ttft_p95_ms = safe_float(ttft_5m.get("p95"))
    decode_5m = w5.get("decode_tps", {})
    decode_tps_p50 = safe_float(decode_5m.get("p50"))
    decode_tps_mean = safe_float(decode_5m.get("mean"))

    proxy_available = bool(layer2.get("available"))
    proxy_healthy = safe_int(layer2.get("healthy_backends"), 0)
    proxy_total = safe_int(layer2.get("total_backends"), 0)
    proxy_fail_open = safe_int(layer2.get("fail_open_backends"), 0)
    proxy_overload_delta = safe_int(layer2.get("overload_delta"), 8)
    proxy_affinity_rate = safe_float(layer2.get("affinity_hit_rate_pct"))
    proxy_overflows_delta = safe_int(
        (layer2.get("deltas") or {}).get("overload_overflows"), 0
    )
    proxy_errors_delta = safe_int(
        (layer2.get("deltas") or {}).get("errors"), 0
    )

    sglang_enabled = bool(layer3.get("enabled"))
    total_queue_reqs = safe_int(layer3.get("total_queue_reqs"), 0)
    avg_token_usage = safe_float(layer3.get("avg_token_usage"))
    avg_cache_hit_rate = safe_float(layer3.get("avg_cache_hit_rate"))
    retracted_delta = safe_int(layer3.get("total_retracted_reqs_delta"), 0)
    sglang_gen_tps = safe_float(layer3.get("total_gen_throughput_tps"))

    tunnel_enabled = bool(layer4.get("enabled"))
    max_probe_rtt_ms = safe_float(layer4.get("max_probe_rtt_ms"))
    timeout_backends = safe_int(layer4.get("timeout_backends"), 0)
    unreachable_backends = safe_int(layer4.get("unreachable_backends"), 0)
    slow_backends = safe_int(layer4.get("slow_backends"), 0)

    # 1. BACKEND_DOWN
    backend_down = False
    if proxy_available and proxy_total > 0 and proxy_healthy < proxy_total:
        backend_down = True
        msg = (
            f"Sticky proxy reports {proxy_healthy}/{proxy_total} healthy backends "
            f"(fail_open={proxy_fail_open})"
        )
        reasons.append(msg)
        alerts.append({"severity": "CRITICAL", "state": "BACKEND_DOWN", "message": msg})
        recommendations.append(
            {
                "code": "inspect_down_backend",
                "priority": "CRITICAL",
                "action": "Check unhealthy GPU backend & tunnel immediately",
                "detail": (
                    "Verify SGLang process health on GPU worker, inspect SSH/WireGuard "
                    "tunnel systemd unit, and confirm sticky proxy health probes."
                ),
            }
        )
    elif (not proxy_available) and tunnel_enabled and unreachable_backends > 0:
        backend_down = True
        msg = (
            f"{unreachable_backends}/{layer4.get('total_backends', 0)} SGLang backend(s) "
            "unreachable (connection refused or HTTP error)"
        )
        reasons.append(msg)
        alerts.append({"severity": "CRITICAL", "state": "BACKEND_DOWN", "message": msg})
        recommendations.append(
            {
                "code": "restore_unreachable_backend",
                "priority": "CRITICAL",
                "action": "Restore unreachable SGLang backend",
                "detail": (
                    "Check listener port binding, local tunnel forwarder, and SGLang server logs."
                ),
            }
        )
    if backend_down:
        active_states.append("BACKEND_DOWN")

    # 2. TUNNEL_CONGESTION
    # High probe RTT (> rtt_warn_ms) or probe timeout while GPU queue is low.
    high_rtt = max_probe_rtt_ms is not None and max_probe_rtt_ms > rtt_warn_ms
    low_gpu_queue = total_queue_reqs <= TUNNEL_LOW_QUEUE_MAX
    tunnel_congestion = False
    if tunnel_enabled and (high_rtt or timeout_backends > 0) and low_gpu_queue:
        tunnel_congestion = True
        active_states.append("TUNNEL_CONGESTION")
        tun_sev = (
            "CRITICAL"
            if (
                timeout_backends > 0
                or (max_probe_rtt_ms is not None and max_probe_rtt_ms >= rtt_warn_ms * 2.0)
            )
            else "WARNING"
        )
        msg = (
            f"Tunnel congestion detected: max_probe_rtt_ms={max_probe_rtt_ms} "
            f"(warn>{rtt_warn_ms}ms), timeouts={timeout_backends}, slow={slow_backends}, "
            f"gpu_queue={total_queue_reqs}"
        )
        reasons.append(msg)
        alerts.append({"severity": tun_sev, "state": "TUNNEL_CONGESTION", "message": msg})
        recommendations.append(
            {
                "code": "recover_tunnel",
                "priority": tun_sev,
                "action": "Reset or inspect GPU-to-VPS reverse tunnel / socket backpressure",
                "detail": (
                    "GPU queue is low while probe RTT is elevated or timing out. Check SSH "
                    "tunnel Multiplexing/KeepAlive, VPS<->GPU packet loss, or enable "
                    "--on-tunnel-stall-cmd automated recovery."
                ),
            }
        )

    # 3. GPU_PREFILL_SATURATION
    # High queue_reqs or p95 TTFT > 15s while probe RTT is fast & healthy (< 1000ms).
    fast_probe_rtt = (
        (not tunnel_enabled)
        or (
            timeout_backends == 0
            and max_probe_rtt_ms is not None
            and max_probe_rtt_ms < SATURATION_FAST_RTT_MS
        )
    )
    high_queue = sglang_enabled and total_queue_reqs >= SATURATION_QUEUE_MIN
    high_ttft = ttft_p95_ms is not None and ttft_p95_ms > SATURATION_TTFT_P95_MS
    gpu_saturation = False
    if fast_probe_rtt and (high_queue or high_ttft):
        gpu_saturation = True
        active_states.append("GPU_PREFILL_SATURATION")
        sat_sev = (
            "CRITICAL"
            if (
                total_queue_reqs >= SCALE_4GPU_QUEUE_THRESHOLD
                or (ttft_p95_ms is not None and ttft_p95_ms >= SCALE_4GPU_TTFT_P95_MS)
            )
            else "WARNING"
        )
        msg = (
            f"GPU prefill saturation with fast tunnel (rtt={max_probe_rtt_ms}ms): "
            f"queue_reqs={total_queue_reqs}, p95_ttft_ms={ttft_p95_ms}, "
            f"kv_usage={avg_token_usage}"
        )
        reasons.append(msg)
        alerts.append(
            {"severity": sat_sev, "state": "GPU_PREFILL_SATURATION", "message": msg}
        )

        # Concrete capacity recommendations
        if (
            total_queue_reqs >= SCALE_4GPU_QUEUE_THRESHOLD
            or (
                avg_token_usage is not None
                and avg_token_usage >= SCALE_4GPU_KV_USAGE_THRESHOLD
            )
            or (ttft_p95_ms is not None and ttft_p95_ms >= SCALE_4GPU_TTFT_P95_MS)
        ):
            recommendations.append(
                {
                    "code": "scale_to_4gpu",
                    "priority": "CRITICAL",
                    "action": "Scale inference pool from 2 GPUs to 4 GPUs",
                    "detail": (
                        f"Capacity threshold breached (queue={total_queue_reqs}, "
                        f"p95_ttft_ms={ttft_p95_ms}, kv_usage={avg_token_usage}). "
                        "Provision an additional 2-GPU worker node to halve prefill queueing."
                    ),
                }
            )
        if proxy_affinity_rate is not None and proxy_affinity_rate < 70.0:
            recommendations.append(
                {
                    "code": "check_sticky_affinity",
                    "priority": "WARNING",
                    "action": "Audit sticky proxy prefix affinity routing",
                    "detail": (
                        f"Affinity hit rate is {proxy_affinity_rate:.1f}% (<70%), causing "
                        "avoidable KV cache misses and duplicate prefill compute."
                    ),
                }
            )
        if proxy_overflows_delta > 0 or (
            proxy_available and safe_int(layer2.get("in_flight_spread"), 0) >= 4
        ):
            target_delta = max(2, proxy_overload_delta // 2)
            recommendations.append(
                {
                    "code": "tune_overload_delta",
                    "priority": "WARNING",
                    "action": f"Tune sticky proxy --overload-delta to {target_delta}",
                    "detail": (
                        f"Current --overload-delta={proxy_overload_delta}; reducing to "
                        f"{target_delta} spills prefill bursts across GPUs sooner."
                    ),
                }
            )
        if retracted_delta > 0:
            recommendations.append(
                {
                    "code": "kv_cache_retractions",
                    "priority": "WARNING",
                    "action": "Mitigate KV cache request retractions",
                    "detail": (
                        f"Observed {retracted_delta} retracted req(s) in the last cycle; "
                        "lower concurrency cap or add GPU memory headroom."
                    ),
                }
            )
        if not any(
            r["code"]
            in (
                "scale_to_4gpu",
                "check_sticky_affinity",
                "tune_overload_delta",
                "kv_cache_retractions",
            )
            for r in recommendations
        ):
            recommendations.append(
                {
                    "code": "monitor_prefill_headroom",
                    "priority": "WARNING",
                    "action": "Monitor prefill saturation and prepare 4-GPU scale-out",
                    "detail": (
                        f"Queue={total_queue_reqs}, p95_ttft_ms={ttft_p95_ms} with healthy "
                        "tunnel RTT. Verify sticky affinity and prepare 4-GPU expansion if sustained."
                    ),
                }
            )

    # 4. CACHE_THRASHING
    # cache_hit_rate < 0.40 while reqs_5m >= 10
    # Guard against false alarms when cached_tokens_total isn't exposed and
    # the sglang:cache_hit_rate gauge reports 0.0.
    sg_backends = layer3.get("backends") or {}
    cached_counter_exposed = bool(layer3.get("cached_tokens_counter_exposed")) or any(
        isinstance(b, dict)
        and b.get("reachable")
        and bool(b.get("cached_tokens_counter_exposed"))
        for b in sg_backends.values()
    )
    cache_hit_counter_backed = bool(
        layer3.get("cache_hit_rate_counter_backed")
    ) or any(
        isinstance(b, dict)
        and b.get("reachable")
        and b.get("cache_hit_rate_source") == "counter_delta"
        for b in sg_backends.values()
    )
    unverified_zero_cache_gauge = (
        avg_cache_hit_rate is not None
        and avg_cache_hit_rate == 0.0
        and not cached_counter_exposed
        and not cache_hit_counter_backed
    )

    cache_thrashing = False
    if (
        sglang_enabled
        and avg_cache_hit_rate is not None
        and not unverified_zero_cache_gauge
        and avg_cache_hit_rate < CACHE_THRASH_HIT_RATE_MAX
        and reqs_5m >= CACHE_THRASH_MIN_REQS_5M
    ):
        cache_thrashing = True
        active_states.append("CACHE_THRASHING")
        msg = (
            f"RadixAttention cache thrashing: cache_hit_rate={avg_cache_hit_rate:.3f} "
            f"(<{CACHE_THRASH_HIT_RATE_MAX:.2f}) with reqs_5m={reqs_5m}"
        )
        reasons.append(msg)
        alerts.append({"severity": "WARNING", "state": "CACHE_THRASHING", "message": msg})
        recommendations.append(
            {
                "code": "fix_prefix_instability",
                "priority": "WARNING",
                "action": "Fix prefix routing or unstable prompt headers",
                "detail": (
                    "Check sticky proxy affinity_hit_rate, ensure clients send stable "
                    "metadata.user_id / prompt_cache_key, and remove per-turn random/timestamp "
                    "strings from system prompts."
                ),
            }
        )

    # 5. GPU_IMBALANCE
    # abs(gpu0_in_flight - gpu1_in_flight) >= 8 sustained across cycles
    in_flight_spread = 0
    imbalance_source = "none"
    if proxy_available and len(layer2.get("in_flight_per_backend") or {}) >= 2:
        in_flight_spread = safe_int(layer2.get("in_flight_spread"), 0)
        imbalance_source = "proxy_in_flight"
    elif sglang_enabled:
        loads = [
            (b["num_running_reqs"] or 0) + (b["num_queue_reqs"] or 0)
            for b in (layer3.get("backends") or {}).values()
            if b.get("reachable")
            and b.get("num_running_reqs") is not None
        ]
        if len(loads) >= 2:
            in_flight_spread = max(loads) - min(loads)
            imbalance_source = "sglang_active_reqs"

    if in_flight_spread >= GPU_IMBALANCE_DELTA_MIN:
        imbalance_streak = prev_imbalance_streak + 1
    else:
        imbalance_streak = 0

    gpu_imbalance = False
    if imbalance_streak >= max(1, imbalance_sustain_cycles):
        gpu_imbalance = True
        active_states.append("GPU_IMBALANCE")
        suggested_delta = max(2, min(proxy_overload_delta - 2, max(4, proxy_overload_delta // 2)))
        msg = (
            f"Sustained GPU imbalance ({imbalance_streak} cycles): "
            f"in_flight_spread={in_flight_spread} (>={GPU_IMBALANCE_DELTA_MIN}) "
            f"via {imbalance_source}"
        )
        reasons.append(msg)
        alerts.append({"severity": "WARNING", "state": "GPU_IMBALANCE", "message": msg})
        recommendations.append(
            {
                "code": "lower_overload_delta",
                "priority": "WARNING",
                "action": f"Lower sticky proxy --overload-delta from {proxy_overload_delta} to {suggested_delta}",
                "detail": (
                    f"In-flight delta remained >={GPU_IMBALANCE_DELTA_MIN} for "
                    f"{imbalance_streak} consecutive cycles. Lowering --overload-delta "
                    "rebalances hot sessions earlier while preserving cache affinity."
                ),
            }
        )

    # Determine primary_state & overall severity
    priority_order = (
        "BACKEND_DOWN",
        "TUNNEL_CONGESTION",
        "GPU_PREFILL_SATURATION",
        "CACHE_THRASHING",
        "GPU_IMBALANCE",
    )
    primary_state: str | None = None
    for candidate in priority_order:
        if candidate in active_states:
            primary_state = candidate
            break

    if primary_state is not None:
        severities = [a["severity"] for a in alerts]
        overall_severity = "CRITICAL" if "CRITICAL" in severities else "WARNING"
    else:
        # No primary fault state triggered; evaluate HEALTHY_FAST vs IDLE vs DEGRADED.
        no_errors = (errors_5m == 0) and (proxy_errors_delta == 0)
        if reqs_5m > 0:
            fast_ttft = ttft_p95_ms is not None and ttft_p95_ms < FAST_TTFT_P95_MS
            fast_decode = (
                (decode_tps_p50 is not None and decode_tps_p50 >= FAST_DECODE_TPS_MIN)
                or (
                    decode_tps_p50 is None
                    and decode_tps_mean is not None
                    and decode_tps_mean >= FAST_DECODE_TPS_MIN
                )
            )
            if fast_ttft and fast_decode and no_errors:
                primary_state = "HEALTHY_FAST"
                active_states.append("HEALTHY_FAST")
                overall_severity = "OK"
                reasons.append(
                    f"Healthy & fast: p95_ttft={ttft_p95_ms}ms (<{FAST_TTFT_P95_MS:.0f}ms), "
                    f"decode_tps_p50={decode_tps_p50} (>={FAST_DECODE_TPS_MIN:.0f}), 0 errors"
                )
            else:
                primary_state = "DEGRADED_PERFORMANCE"
                active_states.append("DEGRADED_PERFORMANCE")
                overall_severity = "WARNING" if (not no_errors) else "INFO"
                sub_reasons: list[str] = []
                if not no_errors:
                    sub_reasons.append(
                        f"errors_5m={errors_5m}, proxy_err_delta={proxy_errors_delta}"
                    )
                if not fast_ttft:
                    sub_reasons.append(
                        f"p95_ttft_ms={ttft_p95_ms} (target<{FAST_TTFT_P95_MS:.0f}ms)"
                    )
                if not fast_decode:
                    sub_reasons.append(
                        f"decode_tps_p50={decode_tps_p50} (target>={FAST_DECODE_TPS_MIN:.0f})"
                    )
                msg = "Performance below HEALTHY_FAST SLO: " + "; ".join(sub_reasons)
                reasons.append(msg)
                if not no_errors:
                    alerts.append(
                        {
                            "severity": "WARNING",
                            "state": "DEGRADED_PERFORMANCE",
                            "message": msg,
                        }
                    )
                recommendations.append(
                    {
                        "code": "investigate_slo_dip",
                        "priority": overall_severity,
                        "action": "Inspect per-channel latency, errors, and decode throughput",
                        "detail": msg,
                    }
                )
        elif (
            (not layer1.get("enabled"))
            and sglang_enabled
            and sglang_gen_tps is not None
            and sglang_gen_tps >= FAST_DECODE_TPS_MIN
            and no_errors
        ):
            primary_state = "HEALTHY_FAST"
            active_states.append("HEALTHY_FAST")
            overall_severity = "OK"
            reasons.append(
                f"Healthy & fast (SGLang metrics): gen_tps={sglang_gen_tps}, 0 errors"
            )
        elif not no_errors:
            primary_state = "DEGRADED_PERFORMANCE"
            active_states.append("DEGRADED_PERFORMANCE")
            overall_severity = "WARNING"
            msg = f"Recent errors observed with 0 completed reqs: errors_5m={errors_5m}, proxy_err_delta={proxy_errors_delta}"
            reasons.append(msg)
            alerts.append(
                {"severity": "WARNING", "state": "DEGRADED_PERFORMANCE", "message": msg}
            )
        else:
            primary_state = "HEALTHY_IDLE"
            active_states.append("HEALTHY_IDLE")
            overall_severity = "OK"
            reasons.append("All configured layers healthy with no active 5m traffic")

    diagnosis = {
        "primary_state": primary_state,
        "active_states": active_states,
        "severity": overall_severity,
        "reasons": reasons,
        "recommendations": recommendations,
        "alerts": alerts,
        "signals": {
            "backend_down": backend_down,
            "tunnel_congestion": tunnel_congestion,
            "gpu_prefill_saturation": gpu_saturation,
            "cache_thrashing": cache_thrashing,
            "gpu_imbalance": gpu_imbalance,
            "in_flight_spread": in_flight_spread,
            "imbalance_streak": imbalance_streak,
        },
    }
    return diagnosis, imbalance_streak


# ---------------------------------------------------------------------------
# Cooldown-Protected Automated Recovery Hook
# ---------------------------------------------------------------------------
def maybe_run_tunnel_recovery(
    *,
    diagnosis: dict[str, Any],
    layer4: dict[str, Any],
    cmd: str,
    dry_run: bool,
    cooldown_sec: float,
    last_action_ts: float | None,
    now_ts: float,
    timeout_sec: float = DEFAULT_ACTION_TIMEOUT_SEC,
) -> tuple[dict[str, Any] | None, float | None]:
    """Trigger --on-tunnel-stall-cmd when TUNNEL_CONGESTION fires and cooldown allows."""
    cleaned_cmd = cmd.strip()
    if not cleaned_cmd:
        return None, last_action_ts
    if "TUNNEL_CONGESTION" not in (diagnosis.get("active_states") or []):
        return None, last_action_ts

    if last_action_ts is not None:
        elapsed = now_ts - last_action_ts
        if elapsed < cooldown_sec:
            remaining = round(max(0.0, cooldown_sec - elapsed), 2)
            return (
                {
                    "timestamp": format_utc_iso(now_ts),
                    "trigger_state": "TUNNEL_CONGESTION",
                    "command": cleaned_cmd,
                    "dry_run": dry_run,
                    "executed": False,
                    "would_execute": False,
                    "skipped_reason": "cooldown",
                    "cooldown_remaining_sec": remaining,
                },
                last_action_ts,
            )

    if dry_run:
        LOG.warning(
            "[DRY-RUN] TUNNEL_CONGESTION recovery suppressed; would execute: %s",
            cleaned_cmd,
        )
        return (
            {
                "timestamp": format_utc_iso(now_ts),
                "trigger_state": "TUNNEL_CONGESTION",
                "command": cleaned_cmd,
                "dry_run": True,
                "executed": False,
                "would_execute": True,
                "skipped_reason": "dry_run",
                "cooldown_remaining_sec": 0.0,
            },
            now_ts,
        )

    env = os.environ.copy()
    env["TPS_MONITOR_STATE"] = str(diagnosis.get("primary_state", "TUNNEL_CONGESTION"))
    env["TPS_MONITOR_MAX_RTT_MS"] = str(layer4.get("max_probe_rtt_ms") or "")
    env["TPS_MONITOR_TIMEOUT_BACKENDS"] = str(layer4.get("timeout_backends") or 0)

    LOG.warning("Executing TUNNEL_CONGESTION recovery command: %s", cleaned_cmd)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cleaned_cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        record = {
            "timestamp": format_utc_iso(now_ts),
            "trigger_state": "TUNNEL_CONGESTION",
            "command": cleaned_cmd,
            "dry_run": False,
            "executed": True,
            "would_execute": True,
            "skipped_reason": None,
            "returncode": proc.returncode,
            "duration_ms": duration_ms,
            "stdout": (proc.stdout or "").strip()[:MAX_ACTION_OUTPUT_CHARS],
            "stderr": (proc.stderr or "").strip()[:MAX_ACTION_OUTPUT_CHARS],
        }
        return record, now_ts
    except (subprocess.SubprocessError, OSError) as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        LOG.error("Tunnel recovery command failed: %s", exc)
        record = {
            "timestamp": format_utc_iso(now_ts),
            "trigger_state": "TUNNEL_CONGESTION",
            "command": cleaned_cmd,
            "dry_run": False,
            "executed": True,
            "would_execute": True,
            "skipped_reason": None,
            "returncode": -1,
            "duration_ms": duration_ms,
            "error": str(exc),
        }
        return record, now_ts


# ---------------------------------------------------------------------------
# Persistence: Atomic State File & Compact Rolling JSONL History
# ---------------------------------------------------------------------------
def build_history_record(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Extract a compact trend record from a full cycle snapshot."""
    w5 = snapshot.get("layer1_newapi", {}).get("window_5m", {})
    l2 = snapshot.get("layer2_proxy", {})
    l3 = snapshot.get("layer3_sglang", {})
    l4 = snapshot.get("layer4_tunnel", {})
    diag = snapshot.get("diagnosis", {})
    action = snapshot.get("recovery_action")

    return {
        "ts": snapshot.get("ts"),
        "iso_time": snapshot.get("iso_time"),
        "cycle": snapshot.get("cycle"),
        "state": diag.get("primary_state"),
        "active_states": diag.get("active_states", []),
        "severity": diag.get("severity"),
        "reqs_5m": w5.get("request_count", 0),
        "errors_5m": w5.get("error_count", 0),
        "error_rate_5m_pct": w5.get("error_rate_pct", 0.0),
        "ttft_p50_ms": (w5.get("ttft_ms") or {}).get("p50"),
        "ttft_p95_ms": (w5.get("ttft_ms") or {}).get("p95"),
        "decode_tps_p50": (w5.get("decode_tps") or {}).get("p50"),
        "decode_tps_mean": (w5.get("decode_tps") or {}).get("mean"),
        "e2e_tps_p50": (w5.get("e2e_tps") or {}).get("p50"),
        "prompt_tokens_p95": (w5.get("prompt_tokens") or {}).get("p95"),
        "active_users_5m": w5.get("active_distinct_users", 0),
        "active_tokens_5m": w5.get("active_distinct_tokens", 0),
        "proxy_healthy": l2.get("healthy_backends"),
        "proxy_total": l2.get("total_backends"),
        "proxy_in_flight": l2.get("in_flight_total"),
        "proxy_in_flight_spread": l2.get("in_flight_spread"),
        "proxy_affinity_hit_rate_pct": l2.get("affinity_hit_rate_pct"),
        "proxy_avg_ttfb_ms": l2.get("avg_ttfb_ms"),
        "sglang_running": l3.get("total_running_reqs"),
        "sglang_queue": l3.get("total_queue_reqs"),
        "sglang_token_usage": l3.get("avg_token_usage"),
        "sglang_cache_hit_rate": l3.get("avg_cache_hit_rate"),
        "sglang_gen_tps": l3.get("total_gen_throughput_tps"),
        "sglang_spec_accept_len": l3.get("avg_spec_accept_length"),
        "sglang_retracted_delta": l3.get("total_retracted_reqs_delta"),
        "max_probe_rtt_ms": l4.get("max_probe_rtt_ms"),
        "tunnel_degraded": l4.get("tunnel_degraded"),
        "action_executed": bool(action and action.get("executed")),
    }


def write_state_atomic(state_file: str, snapshot: dict[str, Any]) -> None:
    """Atomically persist the latest full snapshot JSON."""
    if not state_file.strip():
        return
    payload = json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(Path(state_file).expanduser(), payload)


def load_existing_history(history_file: str, max_lines: int) -> list[dict[str, Any]]:
    """Load up to max_lines existing JSONL records from disk on startup."""
    if not history_file.strip() or max_lines <= 0:
        return []
    path = Path(history_file).expanduser()
    if not path.is_file():
        return []
    tail: deque[str] = deque(maxlen=max_lines)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    tail.append(stripped)
    except OSError as exc:
        LOG.warning("Failed reading existing history %s: %s", path, exc)
        return []

    records: list[dict[str, Any]] = []
    for line in tail:
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            continue
    return records


def append_and_rotate_history(
    history_file: str,
    record: dict[str, Any],
    max_lines: int,
) -> int:
    """Append compact JSONL record and atomically prune when lines > max_lines."""
    if not history_file.strip() or max_lines <= 0:
        return 0
    path = Path(history_file).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))

    lines: list[str] = []
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                lines = [ln.rstrip("\r\n") for ln in handle if ln.strip()]
        except OSError:
            lines = []

    if len(lines) + 1 <= max_lines:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
        return len(lines) + 1

    lines.append(line)
    trimmed = lines[-max_lines:]
    atomic_write_text(path, "\n".join(trimmed) + "\n")
    return len(trimmed)


def format_cycle_summary(snapshot: dict[str, Any]) -> str:
    """Render a clean one-line structured summary for stdout / systemd journal."""
    diag = snapshot.get("diagnosis", {})
    w5 = snapshot.get("layer1_newapi", {}).get("window_5m", {})
    l2 = snapshot.get("layer2_proxy", {})
    l3 = snapshot.get("layer3_sglang", {})
    l4 = snapshot.get("layer4_tunnel", {})

    def _fmt(val: Any, suffix: str = "") -> str:
        if val is None:
            return "-"
        return f"{val}{suffix}"

    kv_pct = (
        f"{l3['avg_token_usage'] * 100.0:.1f}%"
        if l3.get("avg_token_usage") is not None
        else "-"
    )
    hit_pct = (
        f"{l3['avg_cache_hit_rate'] * 100.0:.1f}%"
        if l3.get("avg_cache_hit_rate") is not None
        else "-"
    )
    proxy_str = (
        f"{l2.get('healthy_backends', 0)}/{l2.get('total_backends', 0)}"
        if l2.get("available")
        else ("off" if not l2.get("enabled") else "err")
    )

    return (
        f"cycle={snapshot.get('cycle')} "
        f"state={diag.get('primary_state')} "
        f"sev={diag.get('severity')} "
        f"reqs5m={w5.get('request_count', 0)} "
        f"err5m={w5.get('error_count', 0)} "
        f"ttft_p50={_fmt((w5.get('ttft_ms') or {}).get('p50'), 'ms')} "
        f"ttft_p95={_fmt((w5.get('ttft_ms') or {}).get('p95'), 'ms')} "
        f"dec_tps_p50={_fmt((w5.get('decode_tps') or {}).get('p50'))} "
        f"e2e_tps_p50={_fmt((w5.get('e2e_tps') or {}).get('p50'))} "
        f"run={_fmt(l3.get('total_running_reqs'))} "
        f"q={_fmt(l3.get('total_queue_reqs'))} "
        f"kv={kv_pct} "
        f"hit={hit_pct} "
        f"gen_tps={_fmt(l3.get('total_gen_throughput_tps'))} "
        f"rtt_max={_fmt(l4.get('max_probe_rtt_ms'), 'ms')} "
        f"proxy={proxy_str} "
        f"inflight={_fmt(l2.get('in_flight_total'))}"
    )


# ---------------------------------------------------------------------------
# Built-in Zero-Dependency HTTP Status Server
# ---------------------------------------------------------------------------
class StatusHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server serving /status, /healthz, and /history."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        monitor: TPSLatencyMonitor,
    ) -> None:
        self.monitor = monitor
        super().__init__(server_address, StatusRequestHandler)


class StatusRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler for live monitor inspection."""

    server: StatusHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        LOG.debug("http %s - " + format, self.address_string(), *args)

    def _send_json(
        self, status: int, payload: dict[str, Any], head_only: bool = False
    ) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _handle_request(self, head_only: bool = False) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/") or "/"

        if route == "/healthz":
            self._send_json(
                HTTPStatus.OK,
                self.server.monitor.get_healthz_payload(),
                head_only=head_only,
            )
            return

        if route == "/status":
            self._send_json(
                HTTPStatus.OK,
                self.server.monitor.get_status_payload(),
                head_only=head_only,
            )
            return

        if route == "/history":
            qs = urllib.parse.parse_qs(parsed.query)
            raw_n = (qs.get("n") or ["30"])[0]
            try:
                requested_n = int(raw_n)
            except (TypeError, ValueError):
                requested_n = 30
            self._send_json(
                HTTPStatus.OK,
                self.server.monitor.get_history_payload(requested_n),
                head_only=head_only,
            )
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {
                "error": "not_found",
                "path": route,
                "endpoints": ["/status", "/healthz", "/history?n=30"],
            },
            head_only=head_only,
        )

    def do_GET(self) -> None:  # noqa: N802
        self._handle_request(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_request(head_only=True)


# ---------------------------------------------------------------------------
# Monitor Configuration & Orchestrator
# ---------------------------------------------------------------------------
@dataclass
class MonitorConfig:
    """Validated runtime configuration for TPSLatencyMonitor."""

    interval: float = DEFAULT_INTERVAL
    once: bool = False
    dry_run: bool = False
    newapi_db: str = ""
    proxy_url: str = DEFAULT_PROXY_URL
    sglang_urls: tuple[str, ...] = tuple(parse_url_list(DEFAULT_SGLANG_URLS))
    sglang_api_key_file: str = ""
    probe_path: str = DEFAULT_PROBE_PATH
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT
    rtt_warn_ms: float = DEFAULT_RTT_WARN_MS
    state_file: str = DEFAULT_STATE_FILE
    history_file: str = DEFAULT_HISTORY_FILE
    max_history_lines: int = DEFAULT_MAX_HISTORY_LINES
    status_host: str = DEFAULT_STATUS_HOST
    status_port: int = DEFAULT_STATUS_PORT
    no_http: bool = False
    on_tunnel_stall_cmd: str = ""
    action_cooldown_sec: float = DEFAULT_ACTION_COOLDOWN_SEC
    log_level: str = DEFAULT_LOG_LEVEL
    imbalance_sustain_cycles: int = GPU_IMBALANCE_SUSTAIN_CYCLES


class TPSLatencyMonitor:
    """24/7 4-layer telemetry collector, bottleneck classifier, and status daemon."""

    def __init__(
        self,
        config: MonitorConfig,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self._clock = clock
        self._started_mono = time.monotonic()
        self._started_ts = self._clock()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._api_key = (
            read_api_key_file(config.sglang_api_key_file)
            if config.sglang_api_key_file.strip()
            else None
        )

        self._cycle = 0
        self._prev_proxy_totals: dict[str, int] | None = None
        self._prev_sglang_states: dict[str, dict[str, Any]] = {}
        self._imbalance_streak = 0
        self._last_action_ts: float | None = None

        self._latest_snapshot: dict[str, Any] | None = None
        self._recent_alerts: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT_ALERTS)
        self._history_buffer: deque[dict[str, Any]] = deque(
            load_existing_history(config.history_file, config.max_history_lines),
            maxlen=max(1, config.max_history_lines),
        )

        self._http_server: StatusHTTPServer | None = None
        self._http_thread: threading.Thread | None = None

    @property
    def http_port(self) -> int | None:
        """Return the bound HTTP server port (useful when binding port 0 in tests)."""
        if self._http_server is None:
            return None
        return int(self._http_server.server_address[1])

    def start_http_server(self) -> None:
        """Start the built-in background HTTP status server."""
        if self.config.no_http or self._http_server is not None:
            return
        server = StatusHTTPServer(
            (self.config.status_host, self.config.status_port), self
        )
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.25},
            name="tps-monitor-http",
            daemon=True,
        )
        self._http_server = server
        self._http_thread = thread
        thread.start()
        LOG.info(
            "Status HTTP server listening on http://%s:%d (/status, /healthz, /history)",
            self.config.status_host,
            server.server_address[1],
        )

    def stop_http_server(self) -> None:
        """Gracefully stop the background HTTP server."""
        server = self._http_server
        thread = self._http_thread
        self._http_server = None
        self._http_thread = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def stop(self) -> None:
        """Signal the main monitoring loop to exit."""
        self._stop_event.set()

    def get_healthz_payload(self) -> dict[str, Any]:
        """Build JSON response for GET /healthz."""
        with self._lock:
            snap = self._latest_snapshot
            cycle = self._cycle
        return {
            "ok": True,
            "service": "tps-latency-monitor",
            "cycle": cycle,
            "state": (
                snap.get("diagnosis", {}).get("primary_state")
                if snap is not None
                else "INITIALIZING"
            ),
            "last_cycle_ts": snap.get("ts") if snap is not None else None,
            "last_cycle_iso": snap.get("iso_time") if snap is not None else None,
            "uptime_seconds": round(time.monotonic() - self._started_mono, 2),
        }

    def get_status_payload(self) -> dict[str, Any]:
        """Build JSON response for GET /status."""
        with self._lock:
            if self._latest_snapshot is None:
                return {
                    "status": "initializing",
                    "cycle": 0,
                    "uptime_seconds": round(time.monotonic() - self._started_mono, 2),
                    "alerts": list(self._recent_alerts)[-STATUS_ALERTS_LIMIT:],
                }
            # Return shallow copy with live uptime.
            payload = dict(self._latest_snapshot)
            payload["uptime_seconds"] = round(
                time.monotonic() - self._started_mono, 2
            )
            return payload

    def get_history_payload(self, requested_n: int = 30) -> dict[str, Any]:
        """Build JSON response for GET /history?n=N."""
        n = max(1, min(self.config.max_history_lines, requested_n))
        with self._lock:
            items = list(self._history_buffer)[-n:]
        return {
            "count": len(items),
            "requested": n,
            "max_history_lines": self.config.max_history_lines,
            "history": items,
        }

    def run_cycle(self, now_ts: float | None = None) -> dict[str, Any]:
        """Execute one complete 4-layer collection, classification, and persistence cycle."""
        cycle_start_mono = time.monotonic()
        ts = float(now_ts) if now_ts is not None else float(self._clock())
        iso_time = format_utc_iso(ts)

        # Layer 1: one-api.db read-only SQLite
        layer1 = collect_newapi_metrics(self.config.newapi_db, ts)

        # Layer 2: Sticky proxy /proxy-stats
        layer2, next_proxy_totals = collect_proxy_stats(
            self.config.proxy_url,
            timeout=self.config.probe_timeout,
            prev_totals=self._prev_proxy_totals,
        )

        # Layer 3 & Layer 4: Direct SGLang Prometheus /metrics + Tunnel socket probe
        layer3, layer4, next_sglang_states = collect_sglang_and_tunnel(
            self.config.sglang_urls,
            timeout=self.config.probe_timeout,
            rtt_warn_ms=self.config.rtt_warn_ms,
            api_key=self._api_key,
            prev_states=self._prev_sglang_states,
            now_ts=ts,
            probe_path=self.config.probe_path,
        )

        # Bottleneck classification & actionable recommendations
        diagnosis, next_imbalance_streak = classify_bottleneck(
            layer1,
            layer2,
            layer3,
            layer4,
            rtt_warn_ms=self.config.rtt_warn_ms,
            prev_imbalance_streak=self._imbalance_streak,
            imbalance_sustain_cycles=self.config.imbalance_sustain_cycles,
        )

        # Automated tunnel recovery (cooldown + dry-run safe)
        recovery_action, next_action_ts = maybe_run_tunnel_recovery(
            diagnosis=diagnosis,
            layer4=layer4,
            cmd=self.config.on_tunnel_stall_cmd,
            dry_run=self.config.dry_run,
            cooldown_sec=self.config.action_cooldown_sec,
            last_action_ts=self._last_action_ts,
            now_ts=ts,
        )

        # Update stateful trackers and bounded alert ring buffer
        cycle_alerts: list[dict[str, Any]] = []
        for alert in diagnosis.get("alerts") or []:
            cycle_alerts.append(
                {
                    "ts": round(ts, 3),
                    "iso_time": iso_time,
                    "cycle": self._cycle + 1,
                    "severity": alert["severity"],
                    "state": alert["state"],
                    "message": alert["message"],
                }
            )
        if recovery_action is not None:
            action_sev = "WARNING" if recovery_action.get("executed") else "INFO"
            cycle_alerts.append(
                {
                    "ts": round(ts, 3),
                    "iso_time": iso_time,
                    "cycle": self._cycle + 1,
                    "severity": action_sev,
                    "state": "TUNNEL_RECOVERY_ACTION",
                    "message": (
                        f"recovery dry_run={recovery_action.get('dry_run')} "
                        f"executed={recovery_action.get('executed')} "
                        f"skipped={recovery_action.get('skipped_reason')} "
                        f"rc={recovery_action.get('returncode')}"
                    ),
                }
            )

        cycle_duration_ms = round((time.monotonic() - cycle_start_mono) * 1000.0, 2)

        with self._lock:
            self._cycle += 1
            cycle_num = self._cycle
            self._prev_proxy_totals = next_proxy_totals
            self._prev_sglang_states = next_sglang_states
            self._imbalance_streak = next_imbalance_streak
            self._last_action_ts = next_action_ts
            for alert_entry in cycle_alerts:
                self._recent_alerts.append(alert_entry)
            last_10_alerts = list(self._recent_alerts)[-STATUS_ALERTS_LIMIT:]

            snapshot: dict[str, Any] = {
                "schema_version": 1,
                "ts": round(ts, 3),
                "iso_time": iso_time,
                "cycle": cycle_num,
                "cycle_duration_ms": cycle_duration_ms,
                "uptime_seconds": round(time.monotonic() - self._started_mono, 2),
                "dry_run": self.config.dry_run,
                "layer1_newapi": layer1,
                "layer2_proxy": layer2,
                "layer3_sglang": layer3,
                "layer4_tunnel": layer4,
                "diagnosis": diagnosis,
                "recommendations": diagnosis.get("recommendations", []),
                "recovery_action": recovery_action,
                "alerts": last_10_alerts,
            }
            history_record = build_history_record(snapshot)
            self._latest_snapshot = snapshot
            self._history_buffer.append(history_record)

        # Persist state atomically + append/prune rolling JSONL history
        try:
            write_state_atomic(self.config.state_file, snapshot)
        except OSError as exc:
            LOG.error("Failed writing state file %s: %s", self.config.state_file, exc)

        try:
            append_and_rotate_history(
                self.config.history_file,
                history_record,
                self.config.max_history_lines,
            )
        except OSError as exc:
            LOG.error(
                "Failed writing history file %s: %s", self.config.history_file, exc
            )

        summary_line = format_cycle_summary(snapshot)
        sev = diagnosis.get("severity", "OK")
        if sev == "CRITICAL":
            LOG.error("%s", summary_line)
        elif sev == "WARNING":
            LOG.warning("%s", summary_line)
        else:
            LOG.info("%s", summary_line)

        return snapshot

    def run(self) -> int:
        """Run either a single cycle (--once) or the continuous 24/7 loop."""
        if self.config.once:
            self.run_cycle()
            return 0

        self.start_http_server()
        try:
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                try:
                    self.run_cycle()
                except Exception as exc:  # pragma: no cover - defensive daemon guard
                    LOG.exception("Unexpected error in monitor cycle: %s", exc)
                elapsed = time.monotonic() - t0
                wait_sec = max(0.05, self.config.interval - elapsed)
                self._stop_event.wait(timeout=wait_sec)
        finally:
            self.stop_http_server()
        return 0


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="tps_latency_monitor.py",
        description=(
            "24/7 Continuous 4-Layer TPS, Latency & Auto-Optimization Monitor "
            "for SGLang + Sticky Proxy + new-api stacks."
        ),
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL,
        help=f"Collection interval in seconds (default: {DEFAULT_INTERVAL}).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single telemetry cycle, persist outputs, and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Suppress execution of --on-tunnel-stall-cmd while logging decisions.",
    )
    parser.add_argument(
        "--newapi-db",
        type=str,
        default="",
        help=(
            "Path or file: SQLite URI for one-api.db (opened read-only with mode=ro). "
            "Leave empty to disable Layer 1."
        ),
    )
    parser.add_argument(
        "--proxy-url",
        type=str,
        default=DEFAULT_PROXY_URL,
        help=(
            f"Base URL of sticky proxy serving /proxy-stats (default: {DEFAULT_PROXY_URL}). "
            "Pass empty string to disable Layer 2."
        ),
    )
    parser.add_argument(
        "--sglang-urls",
        type=str,
        default=DEFAULT_SGLANG_URLS,
        help=(
            "Comma-separated SGLang backend base URLs for /metrics and tunnel probes "
            f"(default: {DEFAULT_SGLANG_URLS}). Pass empty string to disable Layers 3 & 4."
        ),
    )
    parser.add_argument(
        "--sglang-api-key-file",
        type=str,
        default="",
        help="Optional file containing Bearer API key for SGLang /metrics requests.",
    )
    parser.add_argument(
        "--probe-path",
        type=str,
        default=DEFAULT_PROBE_PATH,
        help=(
            "Primary HTTP path for backend Layer 3/4 probes "
            f"(default: {DEFAULT_PROBE_PATH}). Automatically falls back to /health "
            "and /v1/models when the primary path returns HTTP 404/401/403."
        ),
    )
    parser.add_argument(
        "--probe-timeout",
        type=float,
        default=DEFAULT_PROBE_TIMEOUT,
        help=f"Timeout in seconds for HTTP/TCP probes (default: {DEFAULT_PROBE_TIMEOUT}).",
    )
    parser.add_argument(
        "--rtt-warn-ms",
        type=float,
        default=DEFAULT_RTT_WARN_MS,
        help=(
            "Probe RTT warning threshold in milliseconds for tunnel congestion detection "
            f"(default: {DEFAULT_RTT_WARN_MS})."
        ),
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default=DEFAULT_STATE_FILE,
        help=f"Atomic JSON latest snapshot path (default: {DEFAULT_STATE_FILE}).",
    )
    parser.add_argument(
        "--history-file",
        type=str,
        default=DEFAULT_HISTORY_FILE,
        help=f"Rolling JSONL history file path (default: {DEFAULT_HISTORY_FILE}).",
    )
    parser.add_argument(
        "--max-history-lines",
        type=int,
        default=DEFAULT_MAX_HISTORY_LINES,
        help=(
            "Maximum lines retained in --history-file before pruning "
            f"(default: {DEFAULT_MAX_HISTORY_LINES})."
        ),
    )
    parser.add_argument(
        "--status-host",
        type=str,
        default=DEFAULT_STATUS_HOST,
        help=f"Bind address for status HTTP server (default: {DEFAULT_STATUS_HOST}).",
    )
    parser.add_argument(
        "--status-port",
        type=int,
        default=DEFAULT_STATUS_PORT,
        help=f"TCP port for status HTTP server (default: {DEFAULT_STATUS_PORT}).",
    )
    parser.add_argument(
        "--no-http",
        action="store_true",
        help="Disable built-in HTTP status endpoint.",
    )
    parser.add_argument(
        "--on-tunnel-stall-cmd",
        type=str,
        default="",
        help=(
            "Optional shell command to trigger automated tunnel recovery on "
            "TUNNEL_CONGESTION (protected by --action-cooldown-sec and --dry-run)."
        ),
    )
    parser.add_argument(
        "--action-cooldown-sec",
        type=float,
        default=DEFAULT_ACTION_COOLDOWN_SEC,
        help=(
            "Minimum seconds between executions of --on-tunnel-stall-cmd "
            f"(default: {DEFAULT_ACTION_COOLDOWN_SEC})."
        ),
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=DEFAULT_LOG_LEVEL,
        help=f"Logging level: DEBUG, INFO, WARNING, ERROR (default: {DEFAULT_LOG_LEVEL}).",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> MonitorConfig:
    """Parse and validate CLI arguments into a MonitorConfig."""
    parser = build_arg_parser()
    ns = parser.parse_args(argv)

    if ns.interval <= 0:
        parser.error("--interval must be > 0")
    if ns.probe_timeout <= 0:
        parser.error("--probe-timeout must be > 0")
    if ns.rtt_warn_ms <= 0:
        parser.error("--rtt-warn-ms must be > 0")
    if ns.max_history_lines < 1:
        parser.error("--max-history-lines must be >= 1")
    if ns.status_port < 0 or ns.status_port > 65535:
        parser.error("--status-port must be in 0..65535")
    if ns.action_cooldown_sec < 0:
        parser.error("--action-cooldown-sec must be >= 0")

    log_level = str(ns.log_level).upper()
    if log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        parser.error(f"Invalid --log-level: {ns.log_level!r}")

    try:
        sglang_urls = tuple(parse_url_list(ns.sglang_urls))
    except ValueError as exc:
        parser.error(f"Invalid --sglang-urls: {exc}")

    if ns.proxy_url.strip():
        try:
            proxy_url = normalize_base_url(ns.proxy_url)
        except ValueError as exc:
            parser.error(f"Invalid --proxy-url: {exc}")
    else:
        proxy_url = ""

    return MonitorConfig(
        interval=float(ns.interval),
        once=bool(ns.once),
        dry_run=bool(ns.dry_run),
        newapi_db=str(ns.newapi_db),
        proxy_url=proxy_url,
        sglang_urls=sglang_urls,
        sglang_api_key_file=str(ns.sglang_api_key_file),
        probe_path=_normalize_probe_path(str(ns.probe_path)),
        probe_timeout=float(ns.probe_timeout),
        rtt_warn_ms=float(ns.rtt_warn_ms),
        state_file=str(ns.state_file),
        history_file=str(ns.history_file),
        max_history_lines=int(ns.max_history_lines),
        status_host=str(ns.status_host),
        status_port=int(ns.status_port),
        no_http=bool(ns.no_http),
        on_tunnel_stall_cmd=str(ns.on_tunnel_stall_cmd),
        action_cooldown_sec=float(ns.action_cooldown_sec),
        log_level=log_level,
    )


def configure_logging(level_name: str) -> None:
    """Configure clean stdout logging suitable for systemd journald."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(handler)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    config = parse_args(argv)
    configure_logging(config.log_level)

    monitor = TPSLatencyMonitor(config)

    def _handle_signal(signum: int, _frame: Any) -> None:
        LOG.info("Received signal %d; shutting down gracefully...", signum)
        monitor.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    return monitor.run()


if __name__ == "__main__":
    raise SystemExit(main())
