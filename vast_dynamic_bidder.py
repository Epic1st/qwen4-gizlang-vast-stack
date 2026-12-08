#!/usr/bin/env python3
"""
Dynamic Vast.ai Interruptible Bid & Office-Hours Cost Optimizer.

Zero external dependencies: runs on standard Python 3.10+ stdlib only.
Zero hardcoded secrets: reads VAST_API_KEY exclusively from os.environ.

Features:
  1. Demand & Market State Machine:
     - Polls Vast.ai GET /api/v1/instances/ for target instance status, bid,
       min_bid floor, and machine_id.
     - Polls Vast.ai POST /api/v0/bundles/ for machine_id to detect sibling GPU
       availability (rented/free) and live host min_bid floor.
     - Polls optional SGLang /metrics endpoints (sglang:num_running_reqs +
       sglang:num_queue_reqs) and optional read-only new-api SQLite DB
       (logs WHERE type=2 counts over 5m / 10m / 15m / 30m windows).
  2. Dynamic Bid Policy with Hysteresis, Office-Hours Shield & Hard Cap:
     - Preemption auto-recovery when stopped unexpectedly on a rentable host.
     - Zero-delay upward bidding on active/peak demand or rising host floor.
     - Office-hours no-step-down shield (09:00-21:00 IST): never steps down
       below --peak-bid while there is any recent demand (reqs_15m > 0 or
       active_reqs > 0), supports optional --office-min-bid floor, and requires
       a sustained --office-idle-minutes (default 20 min) idle window before
       stepping down during office hours while keeping fast off-hours step-down.
     - Cooldown-gated downward bidding when cooling off or idle.
     - Strict hard cap (--max-bid) enforced on every bid decision.
     - Optional IST office-hours auto-stop (idle >= 30 min -> $0/hr GPU) and
       auto-start 10 min before office window opens (OFF by default).
  3. Production Hardening & Safety Modes:
     - Optional self-healing SGLang recovery hook (--recovery-ssh-cmd): probes
       TCP + /v1/models (with optional --sglang-api-key-file and separate
       --sglang-health-timeout, default 15s) and runs recovery after >= 3
       consecutive failed cycles while running (10-min cooldown); suppresses
       timeouts/5xx while live traffic is active unless all endpoints fail
       with hard TCP ConnectionRefusedError / ECONNREFUSED.
     - Vast.ai low-credit runway monitor (GET /api/v0/users/current/ on startup
       and every 10 poll cycles, non-fatal): emits WARNING below --low-credit-warn
       ($10 default) and CRITICAL below $3 with estimated hours of runway.
     - --dry-run logs exact decisions without calling any mutating PUT API or
       executing recovery commands.
     - --once executes a single evaluation cycle (ideal for testing or cron).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import datetime as dt
import errno
import http.client
import inspect
import json
import logging
import os
from pathlib import Path
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


LOG = logging.getLogger("vast_dynamic_bidder")

DEFAULT_API_BASE = "https://console.vast.ai"
DEFAULT_OFFICE_HOURS_IST = "09:00-21:00"
IST_TZ_NAME = "Asia/Kolkata"
SECONDS_PER_DAY = 86_400
DEFAULT_OFFICE_IDLE_MINUTES = 20.0
DEFAULT_SGLANG_TIMEOUT = 3.0
DEFAULT_SGLANG_HEALTH_TIMEOUT = 15.0
DEFAULT_RECOVERY_FAIL_THRESHOLD = 3
DEFAULT_RECOVERY_COOLDOWN_SEC = 600
DEFAULT_RECOVERY_CMD_TIMEOUT = 60.0
DEFAULT_LOW_CREDIT_WARN = 10.0
DEFAULT_LOW_CREDIT_CRITICAL = 3.0
DEFAULT_CREDIT_CHECK_CYCLES = 10
DEFAULT_DPH_TOTAL_TOLERANCE = 0.015

_PROM_METRIC_RE = re.compile(
    r"^(sglang:num_running_reqs|sglang:num_queue_reqs)"
    r"(?:\{[^}]*\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:\s+\d+)?$"
)
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_HTTP_5XX_RE = re.compile(r"(?:^|[^0-9a-z])http[_\s-]?5\d\d(?:[^0-9a-z]|$)")


class VastApiError(RuntimeError):
    """Raised when a Vast.ai HTTP request fails."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class InstanceNotFoundError(VastApiError):
    """Raised when the target instance ID is not present in Vast.ai account."""


@dataclass(frozen=True)
class BidPolicy:
    idle_bid: float = 1.00
    active_bid: float = 1.25
    peak_bid: float = 1.55
    max_bid: float = 1.60
    min_margin: float = 0.03
    preempt_margin: float = 0.05
    cooldown_down_sec: int = 300
    idle_window_sec: int = 600
    peak_active_reqs: int = 6
    peak_reqs_5m: int = 12
    office_hours_ist: str = DEFAULT_OFFICE_HOURS_IST
    enable_offhours_stop: bool = False
    offhours_idle_sec: int = 1800
    preopen_lead_sec: int = 600
    min_bid_delta: float = 0.005
    hold_cap_in_office_hours: bool = True
    office_min_bid: float | None = None
    office_idle_sec: int = 1200


@dataclass(frozen=True)
class InstanceSnapshot:
    instance_id: int
    actual_status: str
    cur_state: str
    dph_base: float
    dph_total: float
    min_bid: float | None
    machine_id: int | None
    intended_status: str = ""
    num_gpus: int = 1
    is_bid: bool = True
    gpu_name: str = ""
    rentable: bool | None = None


@dataclass(frozen=True)
class MarketSnapshot:
    machine_id: int | None
    machine_rentable: bool
    host_min_bid: float
    bundle_min_bid: float | None = None
    instance_min_bid: float | None = None
    free_bundle_min_bid: float | None = None
    offers_count: int = 0
    free_gpu_max: int = 0
    sibling_gpus_free: bool = False
    sibling_gpus_rented: bool = False
    self_bid_filtered: bool = False
    non_rentable_ignored: int = 0


@dataclass(frozen=True)
class DemandSnapshot:
    running_reqs: int = 0
    queue_reqs: int = 0
    reqs_5m: int = 0
    reqs_10m: int = 0
    reqs_15m: int = 0
    reqs_30m: int = 0
    last_db_activity_ts: float | None = None
    has_sglang: bool = False
    has_newapi_db: bool = False
    sglang_reachable: int = 0
    sglang_total: int = 0
    db_error: str | None = None
    errors: tuple[str, ...] = ()

    @property
    def active_reqs(self) -> int:
        return max(0, self.running_reqs + self.queue_reqs)


@dataclass
class ControllerState:
    last_active_ts: float | None = None
    last_peak_ts: float | None = None
    last_bid_up_ts: float | None = None
    idle_since_ts: float | None = None
    offhours_stopped: bool = False
    last_action: str = ""
    last_target_bid: float | None = None
    sglang_unhealthy_streak: int = 0
    last_recovery_ts: float | None = None
    last_known_host_floor: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_active_ts": self.last_active_ts,
            "last_peak_ts": self.last_peak_ts,
            "last_bid_up_ts": self.last_bid_up_ts,
            "idle_since_ts": self.idle_since_ts,
            "offhours_stopped": self.offhours_stopped,
            "last_action": self.last_action,
            "last_target_bid": self.last_target_bid,
            "sglang_unhealthy_streak": self.sglang_unhealthy_streak,
            "last_recovery_ts": self.last_recovery_ts,
            "last_known_host_floor": self.last_known_host_floor,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ControllerState:
        streak = _to_int_opt(data.get("sglang_unhealthy_streak"))
        return cls(
            last_active_ts=_to_float_opt(data.get("last_active_ts")),
            last_peak_ts=_to_float_opt(data.get("last_peak_ts")),
            last_bid_up_ts=_to_float_opt(data.get("last_bid_up_ts")),
            idle_since_ts=_to_float_opt(data.get("idle_since_ts")),
            offhours_stopped=bool(data.get("offhours_stopped", False)),
            last_action=str(data.get("last_action") or ""),
            last_target_bid=_to_float_opt(data.get("last_target_bid")),
            sglang_unhealthy_streak=max(0, streak or 0),
            last_recovery_ts=_to_float_opt(data.get("last_recovery_ts")),
            last_known_host_floor=_to_float_opt(data.get("last_known_host_floor")),
        )


@dataclass(frozen=True)
class AccountCreditSnapshot:
    credit_usd: float
    balance_usd: float | None = None
    username: str = ""


@dataclass(frozen=True)
class CreditRunwayStatus:
    credit_usd: float
    dph_total: float
    runway_hours: float | None
    severity: str
    message: str


@dataclass(frozen=True)
class RecoveryOutcome:
    status: str
    healthy_count: int = 0
    total_count: int = 0
    streak: int = 0
    cooldown_remaining_sec: float = 0.0
    returncode: int | None = None
    details: tuple[str, ...] = ()
    failure_kinds: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyDecision:
    action: str
    tier: str
    reason: str
    target_bid: float | None = None
    target_state: str | None = None
    idle_seconds: float = 0.0
    cooldown_remaining_sec: float = 0.0
    in_office_hours: bool = True
    in_preopen_window: bool = False
    mutating: bool = False


def _to_float_opt(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return None
    return parsed


def _to_float(value: Any, default: float = 0.0) -> float:
    parsed = _to_float_opt(value)
    return default if parsed is None else parsed


def _to_int_opt(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def get_ist_timezone() -> dt.tzinfo:
    """Return Asia/Kolkata tzinfo with fixed UTC+05:30 fallback (India has no DST)."""
    try:
        return ZoneInfo(IST_TZ_NAME)
    except ZoneInfoNotFoundError:
        return dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")


def parse_office_hours(window: str) -> tuple[int, int]:
    """Parse 'HH:MM-HH:MM' into (open_sec_of_day, close_sec_of_day)."""
    parts = [p.strip() for p in window.split("-")]
    if len(parts) != 2:
        raise ValueError(
            f"Invalid office hours window '{window}'. Expected 'HH:MM-HH:MM'."
        )

    parsed: list[int] = []
    for part in parts:
        match = _HHMM_RE.match(part)
        if not match:
            raise ValueError(
                f"Invalid time '{part}' in '{window}'. Expected 24h 'HH:MM'."
            )
        hour = int(match.group(1))
        minute = int(match.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(
                f"Out-of-range time '{part}' in '{window}'. Expected 00:00..23:59."
            )
        parsed.append(hour * 3600 + minute * 60)
    return parsed[0], parsed[1]


def evaluate_office_schedule(
    now_ist: dt.datetime,
    open_sec: int,
    close_sec: int,
    preopen_lead_sec: int,
) -> tuple[bool, bool, int]:
    """Return (in_office_hours, in_preopen_window, seconds_until_open)."""
    sec_of_day = now_ist.hour * 3600 + now_ist.minute * 60 + now_ist.second
    if open_sec == close_sec:
        return True, False, 0

    if open_sec < close_sec:
        in_office = open_sec <= sec_of_day < close_sec
    else:
        in_office = sec_of_day >= open_sec or sec_of_day < close_sec

    seconds_until_open = (open_sec - sec_of_day) % SECONDS_PER_DAY
    in_preopen = (
        not in_office
        and preopen_lead_sec > 0
        and 0 < seconds_until_open <= preopen_lead_sec
    )
    return in_office, in_preopen, seconds_until_open


def clamp_bid(
    desired_floor: float,
    host_min_bid: float,
    margin: float,
    max_bid: float,
) -> float:
    """Compute min(max_bid, max(desired_floor, host_min_bid + margin)) rounded to 3 dp."""
    floor_with_margin = max(0.0, host_min_bid) + max(0.0, margin)
    target = max(desired_floor, floor_with_margin)
    return round(min(max_bid, target), 3)


def _floor_within_cap(host_min_bid: float, margin: float, max_bid: float) -> bool:
    """Float-safe check for host_min_bid + margin <= max_bid."""
    return round(max(0.0, host_min_bid) + max(0.0, margin), 6) <= round(max_bid, 6)


def _compute_idle_seconds(
    policy: BidPolicy,
    obs_state: ControllerState,
    demand: DemandSnapshot,
    now_ts: float,
) -> float:
    """Compute continuous idle duration in seconds and update obs_state timestamps."""
    if demand.last_db_activity_ts is not None:
        if (
            obs_state.last_active_ts is None
            or demand.last_db_activity_ts > obs_state.last_active_ts
        ):
            obs_state.last_active_ts = demand.last_db_activity_ts

    if obs_state.last_active_ts is not None:
        return max(0.0, now_ts - obs_state.last_active_ts)

    if demand.has_newapi_db and demand.db_error is None:
        if demand.reqs_30m == 0:
            return float(max(policy.idle_window_sec, policy.offhours_idle_sec))
        if demand.reqs_10m == 0:
            return float(policy.idle_window_sec)
        return 0.0

    if obs_state.idle_since_ts is None:
        obs_state.idle_since_ts = now_ts
    return max(0.0, now_ts - obs_state.idle_since_ts)


def evaluate_policy(
    policy: BidPolicy,
    state: ControllerState,
    instance: InstanceSnapshot,
    market: MarketSnapshot,
    demand: DemandSnapshot,
    now_ts: float,
    now_ist: dt.datetime | None = None,
) -> tuple[PolicyDecision, ControllerState, ControllerState]:
    """
    Pure state-machine evaluation.

    Returns:
      - decision: PolicyDecision describing actions to take (if any)
      - observed_state: state with read-only observation timestamps updated
      - committed_state: state to adopt once any mutating PUT calls succeed
    """
    ist_tz = get_ist_timezone()
    if now_ist is None:
        now_ist = dt.datetime.fromtimestamp(now_ts, tz=ist_tz)
    elif now_ist.tzinfo is None:
        now_ist = now_ist.replace(tzinfo=ist_tz)
    else:
        now_ist = now_ist.astimezone(ist_tz)

    open_sec, close_sec = parse_office_hours(policy.office_hours_ist)
    in_office, in_preopen, sec_until_open = evaluate_office_schedule(
        now_ist=now_ist,
        open_sec=open_sec,
        close_sec=close_sec,
        preopen_lead_sec=policy.preopen_lead_sec,
    )

    obs_state = replace(state)
    cur_state = (instance.cur_state or instance.actual_status or "").lower()
    host_min_bid = max(0.0, market.host_min_bid)
    current_bid = max(0.0, instance.dph_base)
    current_dph_total = max(0.0, instance.dph_total)
    # Defense-in-depth against Vast.ai self-bid dph_total inflation when
    # siblings.free=False (free_bundle_min_bid is None) and instance is running:
    # Vast.ai sets instance.min_bid == instance.dph_total, which must never
    # trigger a false BID_UP ping-pong.
    if (
        cur_state == "running"
        and market.free_bundle_min_bid is None
        and current_dph_total > 0
        and instance.min_bid is not None
        and abs(instance.min_bid - current_dph_total) <= DEFAULT_DPH_TOTAL_TOLERANCE
        and abs(host_min_bid - instance.min_bid) <= DEFAULT_DPH_TOTAL_TOLERANCE
    ):
        fallback_vals = [
            val
            for val in (market.bundle_min_bid, obs_state.last_known_host_floor)
            if val is not None
            and val >= 0
            and (current_bid <= 0 or val < round(current_bid - 0.01, 6))
        ]
        host_min_bid = max(fallback_vals) if fallback_vals else 0.0
    elif market.free_bundle_min_bid is not None and market.free_bundle_min_bid >= 0:
        obs_state.last_known_host_floor = round(market.free_bundle_min_bid, 4)
    elif (
        not market.self_bid_filtered
        and host_min_bid > 0
        and (cur_state != "running" or current_bid <= 0 or host_min_bid < round(current_bid - 0.01, 6))
    ):
        obs_state.last_known_host_floor = round(host_min_bid, 4)
    active_reqs = demand.active_reqs
    reqs_5m = demand.reqs_5m
    reqs_10m = demand.reqs_10m
    reqs_15m = demand.reqs_15m
    reqs_30m = demand.reqs_30m

    # Update activity / idle observation timestamps
    is_peak = (
        active_reqs >= policy.peak_active_reqs
        or reqs_5m >= policy.peak_reqs_5m
    )
    is_active = active_reqs >= 1 or reqs_5m >= 1
    has_recent_demand = (
        active_reqs > 0 or reqs_5m > 0 or reqs_10m > 0 or reqs_15m > 0
    )
    effective_idle_window_sec = (
        max(policy.idle_window_sec, policy.office_idle_sec)
        if in_office
        else policy.idle_window_sec
    )

    if is_peak:
        obs_state.last_active_ts = now_ts
        obs_state.last_peak_ts = now_ts
        obs_state.idle_since_ts = None
        idle_seconds = 0.0
    elif is_active:
        obs_state.last_active_ts = now_ts
        obs_state.idle_since_ts = None
        idle_seconds = 0.0
    else:
        idle_seconds = _compute_idle_seconds(policy, obs_state, demand, now_ts)

    # ------------------------------------------------------------------
    # Branch 1: Instance is currently STOPPED
    # ------------------------------------------------------------------
    if cur_state == "stopped":
        # 1a. Intentionally stopped for off-hours
        if policy.enable_offhours_stop and obs_state.offhours_stopped:
            if in_preopen or in_office:
                if not market.machine_rentable:
                    decision = PolicyDecision(
                        action="SKIP_OFFHOURS_START",
                        tier="OFFHOURS_START",
                        reason=(
                            "Office window open/pre-open, but machine is currently "
                            "not rentable; waiting."
                        ),
                        idle_seconds=idle_seconds,
                        in_office_hours=in_office,
                        in_preopen_window=in_preopen,
                        mutating=False,
                    )
                    return decision, obs_state, obs_state

                if not _floor_within_cap(host_min_bid, policy.min_margin, policy.max_bid):
                    decision = PolicyDecision(
                        action="SKIP_OFFHOURS_START",
                        tier="OFFHOURS_START",
                        reason=(
                            f"Office window open/pre-open, but host_min_bid+margin "
                            f"(${host_min_bid + policy.min_margin:.3f}) > max_bid "
                            f"(${policy.max_bid:.3f}); refusing to exceed cap."
                        ),
                        idle_seconds=idle_seconds,
                        in_office_hours=in_office,
                        in_preopen_window=in_preopen,
                        mutating=False,
                    )
                    return decision, obs_state, obs_state

                start_floor = policy.idle_bid
                if policy.office_min_bid is not None:
                    start_floor = max(start_floor, policy.office_min_bid)
                start_bid = clamp_bid(
                    start_floor, host_min_bid, policy.min_margin, policy.max_bid
                )
                bid_needed = abs(start_bid - current_bid) >= policy.min_bid_delta
                decision = PolicyDecision(
                    action="OFFHOURS_START",
                    tier="PREOPEN" if in_preopen else "OFFICE_OPEN",
                    reason=(
                        f"Starting GPU before/at office hours ({policy.office_hours_ist} IST, "
                        f"opens in {sec_until_open}s) with bid ${start_bid:.3f}/hr."
                    ),
                    target_bid=start_bid if bid_needed else None,
                    target_state="running",
                    idle_seconds=idle_seconds,
                    in_office_hours=in_office,
                    in_preopen_window=in_preopen,
                    mutating=True,
                )
                committed = replace(
                    obs_state,
                    offhours_stopped=False,
                    last_bid_up_ts=now_ts,
                    idle_since_ts=now_ts,
                    last_action=decision.action,
                    last_target_bid=start_bid,
                )
                return decision, obs_state, committed

            decision = PolicyDecision(
                action="OFFHOURS_WAIT",
                tier="OFFHOURS_STOPPED",
                reason=(
                    f"Intentionally stopped for off-hours ({policy.office_hours_ist} IST); "
                    f"next window opens in {sec_until_open}s."
                ),
                idle_seconds=idle_seconds,
                in_office_hours=in_office,
                in_preopen_window=in_preopen,
                mutating=False,
            )
            return decision, obs_state, obs_state

        # 1b. Already stopped outside office hours when off-hours stop is enabled
        # and there has been no recent demand (>= offhours_idle_sec): stay stopped
        # instead of ping-ponging start -> stop after a daemon restart.
        if (
            policy.enable_offhours_stop
            and not in_office
            and not in_preopen
            and active_reqs == 0
            and reqs_5m == 0
            and reqs_10m == 0
            and reqs_30m == 0
            and idle_seconds >= policy.offhours_idle_sec
        ):
            decision = PolicyDecision(
                action="OFFHOURS_WAIT",
                tier="OFFHOURS_STOPPED",
                reason=(
                    f"Stopped outside IST office hours ({policy.office_hours_ist}) "
                    f"with idle={idle_seconds:.0f}s >= {policy.offhours_idle_sec}s; "
                    f"staying stopped until pre-open ({sec_until_open}s)."
                ),
                idle_seconds=idle_seconds,
                in_office_hours=in_office,
                in_preopen_window=in_preopen,
                mutating=False,
            )
            committed = replace(obs_state, offhours_stopped=True, last_action=decision.action)
            return decision, committed, committed

        # 1c. Stopped unexpectedly (Preemption Auto-Recovery)
        if not market.machine_rentable:
            decision = PolicyDecision(
                action="SKIP_PREEMPTION_RECOVERY",
                tier="PREEMPTED",
                reason=(
                    "Instance cur_state=stopped (unexpected), but machine_rentable=False; "
                    "cannot auto-recover right now."
                ),
                idle_seconds=idle_seconds,
                in_office_hours=in_office,
                in_preopen_window=in_preopen,
                mutating=False,
            )
            return decision, obs_state, obs_state

        if not _floor_within_cap(host_min_bid, policy.min_margin, policy.max_bid):
            decision = PolicyDecision(
                action="SKIP_PREEMPTION_RECOVERY",
                tier="PREEMPTED",
                reason=(
                    f"Instance cur_state=stopped (unexpected), but host_min_bid+min_margin "
                    f"(${host_min_bid + policy.min_margin:.3f}) > max_bid "
                    f"(${policy.max_bid:.3f}); hard cap prevents auto-recovery."
                ),
                idle_seconds=idle_seconds,
                in_office_hours=in_office,
                in_preopen_window=in_preopen,
                mutating=False,
            )
            return decision, obs_state, obs_state

        recovery_bid = round(
            min(policy.max_bid, round(host_min_bid + policy.preempt_margin, 3)), 3
        )
        decision = PolicyDecision(
            action="PREEMPTION_RECOVER",
            tier="PREEMPTED",
            reason=(
                f"Preemption auto-recovery: cur_state=stopped, machine_rentable=True, "
                f"host_min_bid=${host_min_bid:.3f} -> raising bid to ${recovery_bid:.3f}/hr "
                f"and starting instance."
            ),
            target_bid=recovery_bid,
            target_state="running",
            idle_seconds=idle_seconds,
            in_office_hours=in_office,
            in_preopen_window=in_preopen,
            mutating=True,
        )
        committed = replace(
            obs_state,
            offhours_stopped=False,
            last_bid_up_ts=now_ts,
            last_action=decision.action,
            last_target_bid=recovery_bid,
        )
        return decision, obs_state, committed

    # ------------------------------------------------------------------
    # Branch 2: Transitional states (loading / creating / starting / etc.)
    # ------------------------------------------------------------------
    if cur_state != "running":
        decision = PolicyDecision(
            action="WAIT_TRANSITION",
            tier="TRANSITION",
            reason=f"Instance in transitional state cur_state='{cur_state}'; holding.",
            idle_seconds=idle_seconds,
            in_office_hours=in_office,
            in_preopen_window=in_preopen,
            mutating=False,
        )
        return decision, obs_state, obs_state

    # Instance is running -> clear any stale offhours_stopped flag
    if obs_state.offhours_stopped:
        obs_state.offhours_stopped = False

    # ------------------------------------------------------------------
    # Branch 3: Optional Off-Hours Auto-Stop (while running)
    # ------------------------------------------------------------------
    if (
        policy.enable_offhours_stop
        and not in_office
        and not in_preopen
        and active_reqs == 0
        and reqs_5m == 0
        and reqs_10m == 0
        and reqs_30m == 0
        and idle_seconds >= policy.offhours_idle_sec
    ):
        decision = PolicyDecision(
            action="OFFHOURS_STOP",
            tier="OFFHOURS_IDLE",
            reason=(
                f"Outside IST office hours ({policy.office_hours_ist}) and idle for "
                f"{idle_seconds:.0f}s >= {policy.offhours_idle_sec}s; stopping GPU ($0/hr)."
            ),
            target_state="stopped",
            idle_seconds=idle_seconds,
            in_office_hours=in_office,
            in_preopen_window=in_preopen,
            mutating=True,
        )
        committed = replace(
            obs_state,
            offhours_stopped=True,
            last_action=decision.action,
        )
        return decision, obs_state, committed

    # ------------------------------------------------------------------
    # Branch 4: Running Instance Dynamic Bid Policy
    # ------------------------------------------------------------------
    office_floor_base = (
        policy.office_min_bid
        if (in_office and policy.office_min_bid is not None)
        else 0.0
    )
    idle_floor = max(policy.idle_bid, office_floor_base)
    active_floor = max(policy.active_bid, office_floor_base)
    peak_floor = max(policy.peak_bid, office_floor_base)

    office_idle_held = False
    office_shield_held = False

    if is_peak:
        tier = "PEAK"
        desired_bid = clamp_bid(
            peak_floor, host_min_bid, policy.min_margin, policy.max_bid
        )
    elif is_active:
        tier = "ACTIVE"
        desired_bid = clamp_bid(
            active_floor, host_min_bid, policy.min_margin, policy.max_bid
        )
    elif (
        active_reqs == 0
        and reqs_5m == 0
        and reqs_10m == 0
        and (not in_office or reqs_15m == 0)
        and idle_seconds >= effective_idle_window_sec
    ):
        tier = "IDLE"
        desired_bid = clamp_bid(
            idle_floor, host_min_bid, policy.min_margin, policy.max_bid
        )
    else:
        tier = "WARM_IDLE"
        floor_bid = clamp_bid(
            idle_floor, host_min_bid, policy.min_margin, policy.max_bid
        )
        active_target = clamp_bid(
            active_floor, host_min_bid, policy.min_margin, policy.max_bid
        )
        unshielded_warm = round(max(floor_bid, min(current_bid, active_target)), 3)
        if (
            in_office
            and policy.office_idle_sec > 0
            and idle_seconds < effective_idle_window_sec
        ):
            held_bid = round(max(floor_bid, min(current_bid, policy.max_bid)), 3)
            if held_bid - unshielded_warm > policy.min_bid_delta:
                office_idle_held = True
            desired_bid = held_bid
        else:
            desired_bid = unshielded_warm

    # Office-Hours No-Step-Down Shield:
    # During active IST office hours whenever there is ANY recent demand
    # (reqs_15m > 0 or active_reqs > 0), NEVER step down below peak_bid
    # (clamped to max_bid).
    shield_floor = clamp_bid(
        peak_floor, host_min_bid, policy.min_margin, policy.max_bid
    )
    if (
        in_office
        and policy.hold_cap_in_office_hours
        and policy.peak_bid > 0
        and has_recent_demand
    ):
        protected_bid = round(min(current_bid, shield_floor), 3)
        if (
            desired_bid < current_bid - policy.min_bid_delta
            and protected_bid > desired_bid + policy.min_bid_delta
        ):
            desired_bid = protected_bid
            office_shield_held = True
        elif office_idle_held and protected_bid >= current_bid - policy.min_bid_delta:
            office_shield_held = True
            office_idle_held = False

    delta = round(desired_bid - current_bid, 6)

    # 4a. Upward adjustment: ZERO delay upward
    if delta > policy.min_bid_delta:
        decision = PolicyDecision(
            action="BID_UP",
            tier=tier,
            reason=(
                f"Tier={tier} (active_reqs={active_reqs}, reqs_5m={reqs_5m}, "
                f"host_min_bid=${host_min_bid:.3f}): raising bid immediately "
                f"${current_bid:.3f} -> ${desired_bid:.3f}/hr (cap ${policy.max_bid:.3f})."
            ),
            target_bid=desired_bid,
            idle_seconds=idle_seconds,
            in_office_hours=in_office,
            in_preopen_window=in_preopen,
            mutating=True,
        )
        committed = replace(
            obs_state,
            last_bid_up_ts=now_ts,
            last_action=decision.action,
            last_target_bid=desired_bid,
        )
        return decision, obs_state, committed

    # 4b. Downward adjustment: hysteresis cooldown enforced
    if delta < -policy.min_bid_delta:
        cooldown_blockers: list[float] = []
        if obs_state.last_bid_up_ts is not None:
            rem = policy.cooldown_down_sec - (now_ts - obs_state.last_bid_up_ts)
            if rem > 0:
                cooldown_blockers.append(rem)
        if tier in ("ACTIVE", "WARM_IDLE") and obs_state.last_peak_ts is not None:
            rem = policy.cooldown_down_sec - (now_ts - obs_state.last_peak_ts)
            if rem > 0:
                cooldown_blockers.append(rem)
        if tier == "IDLE" and obs_state.last_active_ts is not None:
            rem = policy.cooldown_down_sec - (now_ts - obs_state.last_active_ts)
            if rem > 0:
                cooldown_blockers.append(rem)

        cooldown_remaining = max(cooldown_blockers, default=0.0)
        if cooldown_remaining > 0:
            decision = PolicyDecision(
                action="HOLD_COOLDOWN",
                tier=tier,
                reason=(
                    f"Tier={tier} wants step-down ${current_bid:.3f} -> ${desired_bid:.3f}/hr, "
                    f"holding for cooldown ({cooldown_remaining:.0f}s remaining)."
                ),
                target_bid=None,
                idle_seconds=idle_seconds,
                cooldown_remaining_sec=cooldown_remaining,
                in_office_hours=in_office,
                in_preopen_window=in_preopen,
                mutating=False,
            )
            committed = replace(obs_state, last_action=decision.action)
            return decision, obs_state, committed

        decision = PolicyDecision(
            action="BID_DOWN",
            tier=tier,
            reason=(
                f"Tier={tier} (idle={idle_seconds:.0f}s, reqs_10m={reqs_10m}, "
                f"host_min_bid=${host_min_bid:.3f}): stepping bid down "
                f"${current_bid:.3f} -> ${desired_bid:.3f}/hr."
            ),
            target_bid=desired_bid,
            idle_seconds=idle_seconds,
            in_office_hours=in_office,
            in_preopen_window=in_preopen,
            mutating=True,
        )
        committed = replace(
            obs_state,
            last_action=decision.action,
            last_target_bid=desired_bid,
        )
        return decision, obs_state, committed

    # 4c. Already within min_bid_delta of desired bid
    if office_shield_held:
        decision = PolicyDecision(
            action="HOLD_OFFICE_SHIELD",
            tier=tier,
            reason=(
                f"Office-hours shield active (active_reqs={active_reqs}, "
                f"reqs_15m={reqs_15m}, host_min_bid=${host_min_bid:.3f}): holding "
                f"${current_bid:.3f}/hr without stepping down below peak floor "
                f"${shield_floor:.3f}/hr."
            ),
            idle_seconds=idle_seconds,
            in_office_hours=in_office,
            in_preopen_window=in_preopen,
            mutating=False,
        )
        committed = replace(obs_state, last_action=decision.action)
        return decision, obs_state, committed

    if office_idle_held:
        decision = PolicyDecision(
            action="HOLD_OFFICE_IDLE",
            tier=tier,
            reason=(
                f"Office-hours idle hold (idle={idle_seconds:.0f}s < "
                f"{effective_idle_window_sec}s, host_min_bid=${host_min_bid:.3f}): "
                f"holding ${current_bid:.3f}/hr until sustained office idle window elapses."
            ),
            idle_seconds=idle_seconds,
            in_office_hours=in_office,
            in_preopen_window=in_preopen,
            mutating=False,
        )
        committed = replace(obs_state, last_action=decision.action)
        return decision, obs_state, committed

    decision = PolicyDecision(
        action="HOLD",
        tier=tier,
        reason=(
            f"Tier={tier} optimal: current bid ${current_bid:.3f}/hr already matches "
            f"target ${desired_bid:.3f}/hr (host_min_bid=${host_min_bid:.3f})."
        ),
        idle_seconds=idle_seconds,
        in_office_hours=in_office,
        in_preopen_window=in_preopen,
        mutating=False,
    )
    committed = replace(obs_state, last_action=decision.action)
    return decision, obs_state, committed


# =============================================================================
# Demand Collectors (SGLang Prometheus /metrics + Read-Only new-api SQLite)
# =============================================================================


def _split_urls(urls: Sequence[str] | str) -> list[str]:
    """Normalize a comma-separated string or sequence of endpoint URLs/host:ports."""
    if isinstance(urls, str):
        raw_items: Sequence[str] = (urls,)
    else:
        raw_items = urls
    cleaned: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            entry = part.strip()
            if entry:
                cleaned.append(entry)
    return cleaned


def _normalize_metrics_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        return ""
    if "://" not in url:
        url = f"http://{url}"
    parsed = urllib.parse.urlsplit(url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1/models"):
        path = f"{path[: -len('/v1/models')]}/metrics"
    elif path.endswith("/v1"):
        path = f"{path[: -len('/v1')]}/metrics"
    elif not path.endswith("/metrics"):
        path = f"{path}/metrics"
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, path, parsed.query, "")
    )


def parse_sglang_metrics(text: str) -> tuple[int, int]:
    """Parse sglang:num_running_reqs and sglang:num_queue_reqs from Prometheus text."""
    running_total = 0.0
    queue_total = 0.0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_METRIC_RE.match(line)
        if not match:
            continue
        metric_name, val_str = match.group(1), match.group(2)
        val = float(val_str)
        if val < 0:
            continue
        if metric_name == "sglang:num_running_reqs":
            running_total += val
        elif metric_name == "sglang:num_queue_reqs":
            queue_total += val
    return int(round(running_total)), int(round(queue_total))


def collect_sglang_demand(
    urls: Sequence[str] | str, timeout: float = DEFAULT_SGLANG_TIMEOUT
) -> tuple[int, int, int, list[str]]:
    """Poll SGLang /metrics endpoints and return (running, queued, reachable, errors)."""
    total_running = 0
    total_queue = 0
    reachable = 0
    errors: list[str] = []

    for raw_url in _split_urls(urls):
        metrics_url = _normalize_metrics_url(raw_url)
        if not metrics_url:
            continue
        req = urllib.request.Request(
            metrics_url,
            headers={"Accept": "text/plain", "User-Agent": "vast-dynamic-bidder/1.0"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            running, queued = parse_sglang_metrics(body)
            total_running += running
            total_queue += queued
            reachable += 1
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"sglang({metrics_url}): {exc}")

    return total_running, total_queue, reachable, errors


def _build_readonly_sqlite_uri(db_spec: str) -> str:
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


def collect_newapi_demand(
    db_spec: str, now_ts: float
) -> tuple[int, int, int, int, float | None, str | None]:
    """
    Read-only SQLite query against new-api logs (type=2 = consumption requests).

    Returns: (reqs_5m, reqs_10m, reqs_15m, reqs_30m, last_activity_ts, error_msg)
    """
    uri = _build_readonly_sqlite_uri(db_spec)
    ts_5m = int(now_ts - 300)
    ts_10m = int(now_ts - 600)
    ts_15m = int(now_ts - 900)
    ts_30m = int(now_ts - 1800)

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 2000")
        row = conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0),
                MAX(created_at)
            FROM logs
            WHERE type = 2 AND created_at >= ?
            """,
            (ts_5m, ts_10m, ts_15m, ts_30m, ts_30m),
        ).fetchone()
        if not row:
            return 0, 0, 0, 0, None, None
        return (
            int(row[0] or 0),
            int(row[1] or 0),
            int(row[2] or 0),
            int(row[3] or 0),
            _to_float_opt(row[4]),
            None,
        )
    except (sqlite3.Error, OSError) as exc:
        return 0, 0, 0, 0, None, f"newapi-db: {exc}"
    finally:
        if conn is not None:
            conn.close()


def collect_demand(
    sglang_urls: Sequence[str] | str,
    newapi_db: str,
    now_ts: float,
    sglang_timeout: float = DEFAULT_SGLANG_TIMEOUT,
) -> DemandSnapshot:
    """Aggregate live demand from configured SGLang endpoints and new-api DB."""
    clean_urls = _split_urls(sglang_urls)
    errors: list[str] = []

    running_reqs = 0
    queue_reqs = 0
    reachable = 0
    if clean_urls:
        running_reqs, queue_reqs, reachable, sg_errors = collect_sglang_demand(
            clean_urls, timeout=sglang_timeout
        )
        errors.extend(sg_errors)

    reqs_5m = reqs_10m = reqs_15m = reqs_30m = 0
    last_db_ts: float | None = None
    db_error: str | None = None
    has_db = bool(newapi_db.strip())
    if has_db:
        (
            reqs_5m,
            reqs_10m,
            reqs_15m,
            reqs_30m,
            last_db_ts,
            db_error,
        ) = collect_newapi_demand(newapi_db, now_ts)
        if db_error:
            errors.append(db_error)

    return DemandSnapshot(
        running_reqs=running_reqs,
        queue_reqs=queue_reqs,
        reqs_5m=reqs_5m,
        reqs_10m=reqs_10m,
        reqs_15m=reqs_15m,
        reqs_30m=reqs_30m,
        last_db_activity_ts=last_db_ts,
        has_sglang=bool(clean_urls),
        has_newapi_db=has_db,
        sglang_reachable=reachable,
        sglang_total=len(clean_urls),
        db_error=db_error,
        errors=tuple(errors),
    )


# =============================================================================
# Self-Healing SGLang Health Probes & Recovery Hook
# =============================================================================


def _normalize_health_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        return ""
    if "://" not in url:
        url = f"http://{url}"
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() == "tcp":
        return url
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1/models"
    elif path.endswith("/metrics"):
        base = path[: -len("/metrics")]
        path = f"{base}/v1/models"
    elif path.endswith("/v1"):
        path = f"{path}/models"
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, path, parsed.query, "")
    )


def _load_api_key_file(path: str) -> str:
    spec = path.strip()
    if not spec:
        return ""
    try:
        raw = Path(spec).expanduser().read_text(encoding="utf-8")
    except OSError as exc:
        LOG.warning("Could not read --sglang-api-key-file %s: %s", spec, exc)
        return ""
    for line in raw.splitlines():
        token = line.strip()
        if token and not token.startswith("#"):
            return token
    return ""


def _classify_probe_exception(exc: BaseException) -> str:
    """Classify a probe exception as 'connect_refused', 'timeout', or 'other'."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return "connect_refused"
        if isinstance(cur, (TimeoutError, socket.timeout)):
            return "timeout"
        if isinstance(cur, OSError):
            err_no = getattr(cur, "errno", None)
            if err_no == errno.ECONNREFUSED:
                return "connect_refused"
            if err_no == errno.ETIMEDOUT:
                return "timeout"
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException):
            cur = reason
            continue
        if isinstance(reason, str):
            low_reason = reason.lower()
            if (
                "connection refused" in low_reason
                or "connectionrefused" in low_reason
                or "econnrefused" in low_reason
            ):
                return "connect_refused"
            if "timed out" in low_reason or "timeout" in low_reason:
                return "timeout"
        cur = cur.__cause__ or cur.__context__
    msg = str(exc).lower()
    if (
        "connection refused" in msg
        or "connectionrefused" in msg
        or "econnrefused" in msg
        or "errno 111" in msg
        or "winerror 10061" in msg
    ):
        return "connect_refused"
    if (
        "timed out" in msg
        or "timeout" in msg
        or "etimedout" in msg
        or "errno 110" in msg
        or "winerror 10060" in msg
    ):
        return "timeout"
    return "other"


def classify_probe_failure(detail: str) -> str:
    """Classify a probe failure detail string into connect_refused/timeout/http_5xx/other."""
    low = detail.strip().lower()
    if (
        low.startswith("connect_refused")
        or "connection refused" in low
        or "connectionrefused" in low
        or "econnrefused" in low
        or "errno 111" in low
        or "winerror 10061" in low
    ):
        return "connect_refused"
    if low.startswith("http_5xx") or _HTTP_5XX_RE.search(low):
        return "http_5xx"
    if (
        low.startswith("timeout")
        or "timed out" in low
        or "timeout" in low
        or "etimedout" in low
        or "errno 110" in low
        or "winerror 10060" in low
    ):
        return "timeout"
    return "other"


def probe_sglang_health_url(
    raw_url: str,
    timeout: float = DEFAULT_SGLANG_HEALTH_TIMEOUT,
    api_key: str = "",
) -> tuple[bool, str]:
    """
    Probe an SGLang endpoint via TCP connect + HTTP GET (/v1/models by default).

    Returns (is_healthy, detail) where failure details carry structured prefixes
    ('connect_refused', 'timeout', 'http_5xx', or 'connect_failed'/'tcp_failed'):
    - Treats TCP connect failure, socket EOF/reset (e.g. dead SSH forward target),
      timeouts, and HTTP 5xx (e.g. proxy 502/503/504) as UNHEALTHY.
    - Treats HTTP 2xx..4xx (including 401/403 when auth-gated without a key) as
      ALIVE so a running server without /metrics or with auth never false-triggers.
    """
    health_url = _normalize_health_url(raw_url)
    if not health_url:
        return False, "empty_url"

    parsed = urllib.parse.urlsplit(health_url)
    host = parsed.hostname
    if not host:
        return False, f"invalid_url({health_url})"

    try:
        port = parsed.port
    except ValueError as exc:
        return False, f"invalid_url({health_url}): {exc}"

    if parsed.scheme.lower() == "tcp":
        if not port:
            return False, f"missing_port({health_url})"
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True, f"tcp_ok({host}:{port})"
        except OSError as exc:
            kind = _classify_probe_exception(exc)
            if kind == "connect_refused":
                return False, f"connect_refused({host}:{port}): {exc}"
            if kind == "timeout":
                return False, f"timeout({host}:{port}): {exc}"
            return False, f"tcp_failed({host}:{port}): {exc}"

    headers = {
        "Accept": "application/json",
        "User-Agent": "vast-dynamic-bidder/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(health_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200) or 200
            if 200 <= status < 500:
                return True, f"http_{status}"
            return False, f"http_5xx(http_{status})"
    except urllib.error.HTTPError as exc:
        code = exc.code
        try:
            exc.close()
        except Exception:
            pass
        if 200 <= code < 500:
            if code in (401, 403) and api_key:
                LOG.warning(
                    "SGLang health probe %s returned HTTP %d with API key "
                    "(endpoint alive; check --sglang-api-key-file).",
                    health_url,
                    code,
                )
            return True, f"http_{code}_alive"
        return False, f"http_5xx(http_{code})"
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
    ) as exc:
        kind = _classify_probe_exception(exc)
        if kind == "connect_refused":
            return False, f"connect_refused({health_url}): {exc}"
        if kind == "timeout":
            return False, f"timeout({health_url}): {exc}"
        return False, f"connect_failed({health_url}): {exc}"


def check_sglang_health_classified(
    urls: Sequence[str] | str,
    timeout: float = DEFAULT_SGLANG_HEALTH_TIMEOUT,
    api_key: str = "",
    probe_fn: Callable[[str, float, str], Any] | None = None,
) -> tuple[int, int, list[str], list[str]]:
    """
    Probe all configured health URLs and return
    (healthy_count, total, failure_details, failure_kinds).
    """
    clean_urls = _split_urls(urls)
    probe = probe_fn or probe_sglang_health_url
    healthy = 0
    details: list[str] = []
    failure_kinds: list[str] = []
    for url in clean_urls:
        res = probe(url, timeout, api_key)
        if isinstance(res, tuple) and len(res) == 3:
            ok, raw_kind, detail = bool(res[0]), str(res[1]), str(res[2])
            kind = (
                raw_kind
                if raw_kind in ("connect_refused", "timeout", "http_5xx", "other")
                else classify_probe_failure(detail)
            )
        else:
            ok, detail = bool(res[0]), str(res[1])
            kind = "ok" if ok else classify_probe_failure(detail)
        if ok:
            healthy += 1
        else:
            details.append(f"{url}: {detail}")
            failure_kinds.append(kind)
    return healthy, len(clean_urls), details, failure_kinds


def check_sglang_health(
    urls: Sequence[str] | str,
    timeout: float = DEFAULT_SGLANG_HEALTH_TIMEOUT,
    api_key: str = "",
    probe_fn: Callable[[str, float, str], Any] | None = None,
) -> tuple[int, int, list[str]]:
    """Probe all configured health URLs and return (healthy_count, total, details)."""
    healthy, total, details, _kinds = check_sglang_health_classified(
        urls=urls,
        timeout=timeout,
        api_key=api_key,
        probe_fn=probe_fn,
    )
    return healthy, total, details


def _default_recovery_runner(
    cmd: str, timeout: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def maybe_run_sglang_recovery(
    *,
    cur_state: str,
    target_state: str | None,
    health_urls: Sequence[str] | str,
    recovery_ssh_cmd: str,
    state: ControllerState,
    now_ts: float,
    dry_run: bool,
    demand: DemandSnapshot | None = None,
    sglang_timeout: float = DEFAULT_SGLANG_HEALTH_TIMEOUT,
    sglang_health_timeout: float | None = None,
    sglang_api_key_file: str = "",
    fail_threshold: int = DEFAULT_RECOVERY_FAIL_THRESHOLD,
    cooldown_sec: int = DEFAULT_RECOVERY_COOLDOWN_SEC,
    cmd_timeout: float = DEFAULT_RECOVERY_CMD_TIMEOUT,
    probe_fn: Callable[[str, float, str], Any] | None = None,
    runner_fn: Callable[[str, float], subprocess.CompletedProcess[str]] | None = None,
) -> tuple[RecoveryOutcome, ControllerState]:
    """
    Evaluate SGLang liveness and optionally execute --recovery-ssh-cmd.

    Triggers only when:
      - recovery_ssh_cmd is non-empty,
      - instance cur_state == 'running' and not being stopped this cycle,
      - ALL configured health URLs fail for >= fail_threshold consecutive cycles,
      - while live traffic is active (demand.reqs_5m > 0 or demand.active_reqs > 0),
        ONLY hard TCP ConnectionRefusedError / ECONNREFUSED across ALL endpoints
        counts toward recovery; timeouts/http_5xx/other are suppressed and reset
        sglang_unhealthy_streak = 0 to eliminate false positives under heavy load,
      - cooldown_sec has elapsed since last_recovery_ts.
    Respects dry_run without executing any external command.
    """
    cmd = recovery_ssh_cmd.strip()
    if not cmd:
        return RecoveryOutcome(status="DISABLED", streak=state.sglang_unhealthy_streak), state

    clean_urls = _split_urls(health_urls)
    if not clean_urls:
        LOG.warning(
            "SGLang recovery hook enabled, but no --sglang-health-urls or "
            "--sglang-urls configured; skipping recovery check."
        )
        return (
            RecoveryOutcome(status="SKIPPED_NO_URLS", streak=0),
            replace(state, sglang_unhealthy_streak=0),
        )

    if cur_state != "running" or target_state == "stopped":
        next_state = (
            replace(state, sglang_unhealthy_streak=0)
            if state.sglang_unhealthy_streak != 0
            else state
        )
        return (
            RecoveryOutcome(
                status="SKIPPED_NOT_RUNNING",
                total_count=len(clean_urls),
                streak=0,
            ),
            next_state,
        )

    effective_health_timeout = (
        sglang_health_timeout
        if sglang_health_timeout is not None
        else sglang_timeout
    )
    api_key = _load_api_key_file(sglang_api_key_file)
    healthy_count, total_count, failure_details, failure_kinds = (
        check_sglang_health_classified(
            urls=clean_urls,
            timeout=effective_health_timeout,
            api_key=api_key,
            probe_fn=probe_fn,
        )
    )

    if healthy_count > 0:
        if state.sglang_unhealthy_streak > 0:
            LOG.info(
                "SGLang health recovered (%d/%d endpoints alive); resetting unhealthy streak.",
                healthy_count,
                total_count,
            )
        next_state = (
            replace(state, sglang_unhealthy_streak=0)
            if state.sglang_unhealthy_streak != 0
            else state
        )
        return (
            RecoveryOutcome(
                status="HEALTHY",
                healthy_count=healthy_count,
                total_count=total_count,
                streak=0,
                details=tuple(failure_details),
                failure_kinds=tuple(failure_kinds),
            ),
            next_state,
        )

    live_reqs_5m = demand.reqs_5m if demand is not None else 0
    live_active_reqs = demand.active_reqs if demand is not None else 0
    live_traffic_active = (live_reqs_5m > 0) or (live_active_reqs > 0)
    all_connect_refused = bool(failure_kinds) and all(
        kind == "connect_refused" for kind in failure_kinds
    )
    detail_summary = "; ".join(failure_details) or "all endpoints unreachable"
    kinds_summary = ",".join(failure_kinds) or "unknown"

    if live_traffic_active and not all_connect_refused:
        LOG.warning(
            "SGLang probe slow/timed out, but live traffic active "
            "(reqs_5m=%d, active_reqs=%d, kinds=%s) — suppressing recovery "
            "(0/%d alive): %s",
            live_reqs_5m,
            live_active_reqs,
            kinds_summary,
            total_count,
            detail_summary,
        )
        next_state = (
            replace(state, sglang_unhealthy_streak=0)
            if state.sglang_unhealthy_streak != 0
            else state
        )
        return (
            RecoveryOutcome(
                status="SUPPRESSED_ACTIVE_TRAFFIC",
                healthy_count=0,
                total_count=total_count,
                streak=0,
                details=tuple(failure_details),
                failure_kinds=tuple(failure_kinds),
            ),
            next_state,
        )

    threshold = max(1, fail_threshold)
    new_streak = state.sglang_unhealthy_streak + 1

    if new_streak < threshold:
        LOG.warning(
            "SGLang health check failed (0/%d alive, streak=%d/%d, kinds=%s while running): %s",
            total_count,
            new_streak,
            threshold,
            kinds_summary,
            detail_summary,
        )
        return (
            RecoveryOutcome(
                status="UNHEALTHY_WAIT",
                healthy_count=0,
                total_count=total_count,
                streak=new_streak,
                details=tuple(failure_details),
                failure_kinds=tuple(failure_kinds),
            ),
            replace(state, sglang_unhealthy_streak=new_streak),
        )

    cooldown_rem = 0.0
    if state.last_recovery_ts is not None and cooldown_sec > 0:
        cooldown_rem = max(0.0, cooldown_sec - (now_ts - state.last_recovery_ts))
    if cooldown_rem > 0:
        LOG.warning(
            "SGLang unhealthy (0/%d alive, streak=%d/%d, kinds=%s) while running, "
            "but recovery hook in cooldown (%.0fs remaining): %s",
            total_count,
            new_streak,
            threshold,
            kinds_summary,
            cooldown_rem,
            detail_summary,
        )
        return (
            RecoveryOutcome(
                status="COOLDOWN",
                healthy_count=0,
                total_count=total_count,
                streak=new_streak,
                cooldown_remaining_sec=cooldown_rem,
                details=tuple(failure_details),
                failure_kinds=tuple(failure_kinds),
            ),
            replace(state, sglang_unhealthy_streak=new_streak),
        )

    if dry_run:
        LOG.warning(
            "[DRY-RUN] SGLang unhealthy (0/%d alive, streak=%d/%d, kinds=%s) while running; "
            "would execute recovery command: %s | failures: %s",
            total_count,
            new_streak,
            threshold,
            kinds_summary,
            cmd,
            detail_summary,
        )
        return (
            RecoveryOutcome(
                status="DRY_RUN",
                healthy_count=0,
                total_count=total_count,
                streak=new_streak,
                details=tuple(failure_details),
                failure_kinds=tuple(failure_kinds),
            ),
            replace(state, sglang_unhealthy_streak=new_streak),
        )

    LOG.warning(
        "SGLang unhealthy (0/%d alive, streak=%d/%d, kinds=%s) while running; "
        "executing recovery command: %s | failures: %s",
        total_count,
        new_streak,
        threshold,
        kinds_summary,
        cmd,
        detail_summary,
    )
    runner = runner_fn or _default_recovery_runner
    try:
        proc = runner(cmd, cmd_timeout)
        stdout_snip = (proc.stdout or "").strip().replace("\n", " | ")[:240]
        stderr_snip = (proc.stderr or "").strip().replace("\n", " | ")[:240]
        if proc.returncode == 0:
            LOG.info(
                "SGLang recovery command succeeded (rc=0, cooldown=%ds)%s",
                cooldown_sec,
                f" stdout={stdout_snip!r}" if stdout_snip else "",
            )
            return (
                RecoveryOutcome(
                    status="TRIGGERED",
                    healthy_count=0,
                    total_count=total_count,
                    streak=0,
                    returncode=0,
                    details=tuple(failure_details),
                    failure_kinds=tuple(failure_kinds),
                ),
                replace(state, sglang_unhealthy_streak=0, last_recovery_ts=now_ts),
            )
        LOG.error(
            "SGLang recovery command failed (rc=%d, cooldown=%ds) stderr=%r stdout=%r",
            proc.returncode,
            cooldown_sec,
            stderr_snip,
            stdout_snip,
        )
        return (
            RecoveryOutcome(
                status="FAILED",
                healthy_count=0,
                total_count=total_count,
                streak=0,
                returncode=proc.returncode,
                details=tuple(failure_details),
                failure_kinds=tuple(failure_kinds),
            ),
            replace(state, sglang_unhealthy_streak=0, last_recovery_ts=now_ts),
        )
    except subprocess.TimeoutExpired:
        LOG.error(
            "SGLang recovery command timed out after %.1fs (cooldown=%ds).",
            cmd_timeout,
            cooldown_sec,
        )
        return (
            RecoveryOutcome(
                status="FAILED",
                healthy_count=0,
                total_count=total_count,
                streak=0,
                details=tuple(failure_details),
                failure_kinds=tuple(failure_kinds),
            ),
            replace(state, sglang_unhealthy_streak=0, last_recovery_ts=now_ts),
        )
    except OSError as exc:
        LOG.error(
            "SGLang recovery command failed to launch (cooldown=%ds): %s",
            cooldown_sec,
            exc,
        )
        return (
            RecoveryOutcome(
                status="FAILED",
                healthy_count=0,
                total_count=total_count,
                streak=0,
                details=tuple(failure_details),
                failure_kinds=tuple(failure_kinds),
            ),
            replace(state, sglang_unhealthy_streak=0, last_recovery_ts=now_ts),
        )


# =============================================================================
# Vast.ai REST API Client (stdlib urllib only, Bearer token from os.environ)
# =============================================================================


class VastClient:
    """Minimal stdlib-only Vast.ai REST API client."""

    def __init__(
        self,
        api_key: str,
        api_base: str = DEFAULT_API_BASE,
        timeout: float = 15.0,
    ) -> None:
        if not api_key:
            raise ValueError("VAST_API_KEY must be non-empty.")
        self._api_key = api_key
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        retries: int = 0,
    ) -> Any:
        url = f"{self._api_base}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "vast-dynamic-bidder/1.0",
        }
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        attempt = 0
        while True:
            req = urllib.request.Request(
                url=url, data=data, headers=headers, method=method
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace").strip()
                    if not raw:
                        return {}
                    return json.loads(raw)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    err_body = ""
                retryable = exc.code in (429, 502, 503, 504)
                if retryable and attempt < retries:
                    attempt += 1
                    time.sleep(min(4.0, float(2 ** (attempt - 1))))
                    continue
                raise VastApiError(
                    f"{method} {path} failed with HTTP {exc.code}: {err_body}",
                    status_code=exc.code,
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                if attempt < retries:
                    attempt += 1
                    time.sleep(min(4.0, float(2 ** (attempt - 1))))
                    continue
                raise VastApiError(f"{method} {path} failed: {exc}") from None

    def get_instance(self, instance_id: int) -> InstanceSnapshot:
        """Query GET /api/v1/instances/ and extract target instance snapshot."""
        data = self._request_json("GET", "/api/v1/instances/", retries=2)
        if isinstance(data, dict):
            instances = data.get("instances", [])
        elif isinstance(data, list):
            instances = data
        else:
            instances = []

        for item in instances:
            if not isinstance(item, dict):
                continue
            if _to_int_opt(item.get("id")) == instance_id:
                actual_status = str(item.get("actual_status") or "").lower()
                cur_state = str(
                    item.get("cur_state") or actual_status or ""
                ).lower()
                return InstanceSnapshot(
                    instance_id=instance_id,
                    actual_status=actual_status,
                    cur_state=cur_state,
                    intended_status=str(item.get("intended_status") or "").lower(),
                    dph_base=_to_float(item.get("dph_base"), 0.0),
                    dph_total=_to_float(item.get("dph_total"), 0.0),
                    min_bid=_to_float_opt(item.get("min_bid")),
                    machine_id=_to_int_opt(item.get("machine_id")),
                    num_gpus=max(1, _to_int_opt(item.get("num_gpus")) or 1),
                    is_bid=bool(item.get("is_bid", True)),
                    gpu_name=str(item.get("gpu_name") or ""),
                    rentable=(
                        bool(item.get("rentable"))
                        if item.get("rentable") is not None
                        else None
                    ),
                )

        raise InstanceNotFoundError(
            f"Instance {instance_id} not found in GET /api/v1/instances/."
        )

    def get_machine_market(
        self,
        machine_id: int | None,
        num_gpus: int,
        instance_min_bid: float | None,
        *,
        current_bid: float | None = None,
        current_dph_total: float | None = None,
        instance_running: bool = False,
        known_host_floor: float | None = None,
    ) -> MarketSnapshot:
        """
        Query POST /api/v0/bundles/ for machine_id to inspect sibling GPUs & min_bid.

        Vast.ai collapses multiple GPU contracts of the same size on a host into one
        representative offer per bundle_id. Filtering rentable=True and ordering by
        min_bid ascending avoids non-deterministic selection of non-rentable
        (on-demand-occupied) contracts whose min_bid reflects inflated shadow prices
        and randomly flips machine_rentable to False.
        """
        if machine_id is None:
            inst_floor = (
                round(instance_min_bid, 4)
                if instance_min_bid is not None and instance_min_bid >= 0
                else None
            )
            self_filtered = False
            if instance_running and inst_floor is not None and (
                (
                    current_dph_total is not None
                    and current_dph_total > 0
                    and abs(inst_floor - current_dph_total) <= DEFAULT_DPH_TOTAL_TOLERANCE
                )
                or (
                    current_bid is not None
                    and current_bid > 0
                    and inst_floor >= round(current_bid - 0.01, 6)
                )
            ):
                host_floor = (
                    round(known_host_floor, 4)
                    if known_host_floor is not None
                    and known_host_floor >= 0
                    and (
                        current_bid is None
                        or current_bid <= 0
                        or known_host_floor < round(current_bid - 0.01, 6)
                    )
                    else 0.0
                )
                self_filtered = True
            else:
                host_floor = round(max(0.0, inst_floor or 0.0), 4)
            return MarketSnapshot(
                machine_id=None,
                machine_rentable=False,
                host_min_bid=host_floor,
                instance_min_bid=inst_floor,
                self_bid_filtered=self_filtered,
            )

        payload = {
            "machine_id": {"eq": machine_id},
            "type": "bid",
            "rentable": {"eq": True},
            "order": [["min_bid", "asc"]],
            "limit": 64,
        }
        data = self._request_json("POST", "/api/v0/bundles/", payload=payload, retries=2)
        if isinstance(data, dict):
            raw_offers = data.get("offers", [])
        elif isinstance(data, list):
            raw_offers = data
        else:
            raw_offers = []

        offers = [
            o
            for o in raw_offers
            if isinstance(o, dict)
            and (_to_int_opt(o.get("machine_id")) in (None, machine_id))
        ]
        return analyze_bundle_offers(
            machine_id=machine_id,
            offers=offers,
            num_gpus=num_gpus,
            instance_min_bid=instance_min_bid,
            current_bid=current_bid,
            current_dph_total=current_dph_total,
            instance_running=instance_running,
            known_host_floor=known_host_floor,
        )

    def set_bid_price(self, instance_id: int, price: float) -> Any:
        """PUT /api/v0/instances/bid_price/{id}/ with {'price': price}."""
        return self._request_json(
            "PUT",
            f"/api/v0/instances/bid_price/{instance_id}/",
            payload={"price": round(price, 3)},
            retries=0,
        )

    def set_instance_state(self, instance_id: int, state: str) -> Any:
        """PUT /api/v0/instances/{id}/ with {'state': 'running'|'stopped'}."""
        if state not in ("running", "stopped"):
            raise ValueError(f"Unsupported instance state '{state}'.")
        return self._request_json(
            "PUT",
            f"/api/v0/instances/{instance_id}/",
            payload={"state": state},
            retries=0,
        )

    def get_current_user_credit(self) -> AccountCreditSnapshot:
        """Query GET /api/v0/users/current/ for remaining Vast.ai credit balance."""
        data = self._request_json("GET", "/api/v0/users/current/", retries=1)
        if not isinstance(data, dict):
            raise VastApiError(
                "Unexpected response format from GET /api/v0/users/current/."
            )
        nested = data.get("user")
        source = (
            nested
            if isinstance(nested, dict) and "credit" not in data and "balance" not in data
            else data
        )
        credit = _to_float_opt(source.get("credit"))
        balance = _to_float_opt(source.get("balance"))
        if credit is None:
            credit = balance
        if credit is None:
            raise VastApiError(
                "Missing credit/balance field in GET /api/v0/users/current/."
            )
        username = str(source.get("username") or source.get("email") or "")
        return AccountCreditSnapshot(
            credit_usd=round(credit, 4),
            balance_usd=round(balance, 4) if balance is not None else None,
            username=username,
        )


def evaluate_credit_runway(
    credit_usd: float,
    dph_total: float,
    warn_usd: float = DEFAULT_LOW_CREDIT_WARN,
    critical_usd: float = DEFAULT_LOW_CREDIT_CRITICAL,
) -> CreditRunwayStatus:
    """Compute remaining Vast.ai credit runway and alert severity."""
    burn_rate = max(0.0, dph_total)
    if burn_rate > 0:
        runway_hours: float | None = round(max(0.0, credit_usd / burn_rate), 2)
        runway_str = f"{runway_hours:.1f}h at ${burn_rate:.3f}/hr"
    else:
        runway_hours = None
        runway_str = "N/A (dph_total=$0.000/hr)"

    if critical_usd > 0 and credit_usd < critical_usd:
        severity = "CRITICAL"
        message = (
            f"LOW VAST CREDIT CRITICAL: remaining=${credit_usd:.2f} "
            f"(< ${critical_usd:.2f} critical threshold), est_runway={runway_str} "
            f"— top up Vast.ai credit immediately!"
        )
    elif warn_usd > 0 and credit_usd < warn_usd:
        severity = "WARNING"
        message = (
            f"LOW VAST CREDIT WARNING: remaining=${credit_usd:.2f} "
            f"(< ${warn_usd:.2f} warn threshold), est_runway={runway_str} "
            f"— top up Vast.ai credit soon."
        )
    else:
        severity = "OK"
        message = (
            f"Vast credit check: remaining=${credit_usd:.2f}, "
            f"est_runway={runway_str} (warn<${warn_usd:.2f}, crit<${critical_usd:.2f})."
        )

    return CreditRunwayStatus(
        credit_usd=round(credit_usd, 4),
        dph_total=round(burn_rate, 4),
        runway_hours=runway_hours,
        severity=severity,
        message=message,
    )


def check_credit_runway(
    client: Any,
    dph_total: float,
    warn_usd: float = DEFAULT_LOW_CREDIT_WARN,
    critical_usd: float = DEFAULT_LOW_CREDIT_CRITICAL,
) -> CreditRunwayStatus | None:
    """Non-fatally query Vast.ai credit balance and emit INFO/WARNING/CRITICAL log."""
    getter = getattr(client, "get_current_user_credit", None)
    if not callable(getter):
        return None
    try:
        acct = getter()
    except Exception as exc:
        LOG.warning("Vast credit runway check failed (non-fatal): %s", exc)
        return None

    status = evaluate_credit_runway(
        credit_usd=acct.credit_usd,
        dph_total=dph_total,
        warn_usd=warn_usd,
        critical_usd=critical_usd,
    )
    if status.severity == "CRITICAL":
        LOG.critical("%s", status.message)
    elif status.severity == "WARNING":
        LOG.warning("%s", status.message)
    else:
        LOG.info("%s", status.message)
    return status


def _normalize_offer_min_bid(
    offer: dict[str, Any], target_gpus: int
) -> float | None:
    """Normalize an offer's min_bid to target_gpus via per-GPU rate * target_gpus."""
    bid = _to_float_opt(offer.get("min_bid"))
    if bid is None or bid < 0:
        return None
    offer_gpus = _to_int_opt(offer.get("num_gpus"))
    if offer_gpus is None or offer_gpus <= 0 or offer_gpus == target_gpus:
        return round(bid, 4)
    return round((bid / offer_gpus) * target_gpus, 4)


def _min_normalized_bid(
    offers: Sequence[dict[str, Any]], target_gpus: int
) -> float | None:
    """Return the lowest normalized min_bid across offers, or None if none valid."""
    bids = [
        norm
        for o in offers
        if (norm := _normalize_offer_min_bid(o, target_gpus)) is not None
    ]
    return min(bids) if bids else None


def analyze_bundle_offers(
    machine_id: int,
    offers: Sequence[dict[str, Any]],
    num_gpus: int,
    instance_min_bid: float | None,
    *,
    current_bid: float | None = None,
    current_dph_total: float | None = None,
    instance_running: bool = False,
    self_bid_tolerance: float = 0.01,
    dph_total_tolerance: float = DEFAULT_DPH_TOTAL_TOLERANCE,
    known_host_floor: float | None = None,
) -> MarketSnapshot:
    """
    Derive host rentability, sibling GPU status, and live host_min_bid floor.

    Rules:
      1. Ignore rentable=False offers for host_min_bid calculation: on Vast.ai,
         non-rentable (on-demand-occupied) slots carry inflated shadow min_bid
         values (often 85-95% of on-demand rate) that do not reflect the host's
         interruptible bid floor.
      2. Normalize every rentable offer's min_bid linearly to the instance's
         num_gpus: (offer.min_bid / offer.num_gpus) * num_gpus.
      3. Distinguish unrented host base floor vs. self-bid inflation vs.
         competing bids:
           - While instance_running=True:
             * Free (rented=False) rentable offers represent the uncontested
               host base floor and cannot be inflated by our own bid.
             * If only rented=True rentable offers exist, prefer offers with
               offer.num_gpus <= num_gpus (avoiding larger composite bundles
               averaging our bid with sibling GPUs) and exclude normalized bids
               >= current_bid - self_bid_tolerance (which reflect our own
               active bid / outbid shadow while we hold the GPUs) so an idle
               winning instance can step down safely toward --idle-bid.
             * A lower competing rented bid (instance_min_bid < bid < current_bid)
               is preserved so we stay above genuine competing tenants.
           - While instance_running=False (stopped / preempted):
             * Never filter out rented offers as self-bid; if enough free GPUs
               exist (free_gpu_max >= num_gpus), use the matching free floor;
               otherwise use the lowest rentable offer with num_gpus >= target
               (falling back to scaled smaller rentable offers).
    """
    target_gpus = max(1, num_gpus)
    rentable_offers = [o for o in offers if bool(o.get("rentable", True))]
    non_rentable_ignored = len(offers) - len(rentable_offers)
    free_offers = [o for o in rentable_offers if not bool(o.get("rented", False))]
    rented_rentable_offers = [o for o in rentable_offers if bool(o.get("rented", False))]
    rented_offers = [o for o in offers if bool(o.get("rented", False))]

    free_gpu_max = max(
        (_to_int_opt(o.get("num_gpus")) or target_gpus for o in free_offers),
        default=0,
    )
    machine_rentable = any(
        (_to_int_opt(o.get("num_gpus")) or target_gpus) >= target_gpus
        for o in rentable_offers
    )

    free_bundle_min_bid = _min_normalized_bid(free_offers, target_gpus)
    bundle_min_bid: float | None = None
    self_bid_filtered = False

    if instance_running:
        if free_bundle_min_bid is not None:
            bundle_min_bid = free_bundle_min_bid
        elif rented_rentable_offers:
            same_or_smaller = [
                o
                for o in rented_rentable_offers
                if (_to_int_opt(o.get("num_gpus")) or target_gpus) <= target_gpus
            ]
            candidate_offers = same_or_smaller or rented_rentable_offers
            norm_bids = [
                norm
                for o in candidate_offers
                if (norm := _normalize_offer_min_bid(o, target_gpus)) is not None
            ]
            if current_bid is not None and current_bid > 0:
                cutoff = round(current_bid - max(0.0, self_bid_tolerance), 6)
                non_self = [b for b in norm_bids if b < cutoff]
                if len(non_self) < len(norm_bids):
                    self_bid_filtered = True
                norm_bids = non_self
            if norm_bids:
                bundle_min_bid = min(norm_bids)
    else:
        if free_gpu_max >= target_gpus and free_bundle_min_bid is not None:
            free_exact = [
                o
                for o in free_offers
                if (_to_int_opt(o.get("num_gpus")) or target_gpus) == target_gpus
            ]
            free_fit = [
                o
                for o in free_offers
                if (_to_int_opt(o.get("num_gpus")) or target_gpus) >= target_gpus
            ]
            bundle_min_bid = (
                _min_normalized_bid(free_exact, target_gpus)
                or _min_normalized_bid(free_fit, target_gpus)
                or free_bundle_min_bid
            )
        elif rentable_offers:
            exact_offers = [
                o
                for o in rentable_offers
                if (_to_int_opt(o.get("num_gpus")) or target_gpus) == target_gpus
            ]
            fit_offers = [
                o
                for o in rentable_offers
                if (_to_int_opt(o.get("num_gpus")) or target_gpus) >= target_gpus
            ]
            bundle_min_bid = (
                _min_normalized_bid(exact_offers, target_gpus)
                or _min_normalized_bid(fit_offers, target_gpus)
                or _min_normalized_bid(rentable_offers, target_gpus)
            )

    inst_floor = (
        round(instance_min_bid, 4)
        if instance_min_bid is not None and instance_min_bid >= 0
        else None
    )
    inst_matches_dph_total = (
        instance_running
        and inst_floor is not None
        and current_dph_total is not None
        and current_dph_total > 0
        and abs(inst_floor - current_dph_total) <= max(0.0, dph_total_tolerance)
    )
    inst_matches_self_bid = (
        instance_running
        and inst_floor is not None
        and current_bid is not None
        and current_bid > 0
        and inst_floor >= round(current_bid - max(0.0, self_bid_tolerance), 6)
    )
    free_exceeds_current = (
        free_bundle_min_bid is not None
        and current_bid is not None
        and free_bundle_min_bid > current_bid
    )

    if inst_matches_dph_total or (inst_matches_self_bid and not free_exceeds_current):
        # While running, Vast.ai often sets instance.min_bid == instance.dph_total
        # (or >= current_bid) when siblings.free=False, reflecting our own bid +
        # storage/bandwidth cost rather than a competing tenant outbidding us.
        if free_bundle_min_bid is not None:
            host_min_bid = free_bundle_min_bid
            self_bid_filtered = True
        else:
            fallback_candidates = [
                val
                for val in (bundle_min_bid, known_host_floor)
                if val is not None
                and val >= 0
                and (
                    current_bid is None
                    or current_bid <= 0
                    or val < round(current_bid - max(0.0, self_bid_tolerance), 6)
                )
            ]
            host_min_bid = max(fallback_candidates) if fallback_candidates else 0.0
            self_bid_filtered = True
    else:
        floor_candidates = [
            val for val in (inst_floor, bundle_min_bid) if val is not None
        ]
        host_min_bid = max(floor_candidates) if floor_candidates else 0.0

    return MarketSnapshot(
        machine_id=machine_id,
        machine_rentable=machine_rentable,
        host_min_bid=round(host_min_bid, 4),
        bundle_min_bid=bundle_min_bid,
        instance_min_bid=inst_floor,
        free_bundle_min_bid=free_bundle_min_bid,
        offers_count=len(offers),
        free_gpu_max=free_gpu_max,
        sibling_gpus_free=bool(free_offers),
        sibling_gpus_rented=bool(rented_offers),
        self_bid_filtered=self_bid_filtered,
        non_rentable_ignored=non_rentable_ignored,
    )


# =============================================================================
# Persistence & Execution Orchestration
# =============================================================================


def load_state(state_file: str) -> ControllerState:
    if not state_file:
        return ControllerState()
    path = Path(state_file)
    if not path.exists():
        return ControllerState()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return ControllerState.from_dict(data)
    except (OSError, json.JSONDecodeError) as exc:
        LOG.warning("Could not load state file %s: %s (starting fresh)", path, exc)
    return ControllerState()


def save_state(state_file: str, state: ControllerState) -> None:
    if not state_file:
        return
    path = Path(state_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def execute_decision(
    client: VastClient,
    instance_id: int,
    decision: PolicyDecision,
    dry_run: bool,
) -> bool:
    """Apply mutating PUT endpoints for decision; returns True if mutations applied."""
    if not decision.mutating:
        return False

    if decision.target_bid is not None:
        if dry_run:
            LOG.info(
                "[DRY-RUN] PUT /api/v0/instances/bid_price/%d/ payload=%s",
                instance_id,
                json.dumps({"price": decision.target_bid}),
            )
        else:
            LOG.info(
                "PUT /api/v0/instances/bid_price/%d/ price=$%.3f/hr",
                instance_id,
                decision.target_bid,
            )
            client.set_bid_price(instance_id, decision.target_bid)

    if decision.target_state is not None:
        if dry_run:
            LOG.info(
                "[DRY-RUN] PUT /api/v0/instances/%d/ payload=%s",
                instance_id,
                json.dumps({"state": decision.target_state}),
            )
        else:
            LOG.info(
                "PUT /api/v0/instances/%d/ state=%s",
                instance_id,
                decision.target_state,
            )
            client.set_instance_state(instance_id, decision.target_state)

    return not dry_run


def _call_get_machine_market(
    client: Any,
    *,
    machine_id: int | None,
    num_gpus: int,
    instance_min_bid: float | None,
    current_bid: float | None,
    current_dph_total: float | None,
    instance_running: bool,
    known_host_floor: float | None,
) -> MarketSnapshot:
    """Invoke client.get_machine_market while staying compatible with custom stubs."""
    kwargs: dict[str, Any] = {
        "machine_id": machine_id,
        "num_gpus": num_gpus,
        "instance_min_bid": instance_min_bid,
        "current_bid": current_bid,
        "instance_running": instance_running,
    }
    if isinstance(client, VastClient):
        kwargs["current_dph_total"] = current_dph_total
        kwargs["known_host_floor"] = known_host_floor
    else:
        try:
            sig = inspect.signature(client.get_machine_market)
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            if has_varkw or "current_dph_total" in sig.parameters:
                kwargs["current_dph_total"] = current_dph_total
            if has_varkw or "known_host_floor" in sig.parameters:
                kwargs["known_host_floor"] = known_host_floor
        except (TypeError, ValueError):
            pass
    return client.get_machine_market(**kwargs)


def run_cycle(
    client: VastClient,
    instance_id: int,
    policy: BidPolicy,
    state: ControllerState,
    sglang_urls: Sequence[str] | str,
    newapi_db: str,
    dry_run: bool,
    sglang_timeout: float = DEFAULT_SGLANG_TIMEOUT,
    now_ts: float | None = None,
    *,
    cycle_index: int = 0,
    sglang_health_urls: Sequence[str] | str = (),
    sglang_health_timeout: float = DEFAULT_SGLANG_HEALTH_TIMEOUT,
    sglang_api_key_file: str = "",
    recovery_ssh_cmd: str = "",
    recovery_fail_threshold: int = DEFAULT_RECOVERY_FAIL_THRESHOLD,
    recovery_cooldown_sec: int = DEFAULT_RECOVERY_COOLDOWN_SEC,
    recovery_cmd_timeout: float = DEFAULT_RECOVERY_CMD_TIMEOUT,
    low_credit_warn: float = DEFAULT_LOW_CREDIT_WARN,
    low_credit_critical: float = DEFAULT_LOW_CREDIT_CRITICAL,
    credit_check_cycles: int = DEFAULT_CREDIT_CHECK_CYCLES,
    recovery_probe_fn: Callable[[str, float, str], Any] | None = None,
    recovery_runner_fn: Callable[[str, float], subprocess.CompletedProcess[str]] | None = None,
) -> tuple[PolicyDecision, ControllerState]:
    """Execute one full observe -> decide -> act cycle."""
    ts = time.time() if now_ts is None else now_ts
    instance = client.get_instance(instance_id)
    if not instance.is_bid:
        LOG.warning(
            "Instance %d reports is_bid=False (on-demand); bid_price updates may not apply.",
            instance_id,
        )

    if credit_check_cycles > 0 and cycle_index % credit_check_cycles == 0:
        check_credit_runway(
            client=client,
            dph_total=instance.dph_total,
            warn_usd=low_credit_warn,
            critical_usd=low_credit_critical,
        )

    cur_state = (instance.cur_state or instance.actual_status or "").lower()
    market = _call_get_machine_market(
        client,
        machine_id=instance.machine_id,
        num_gpus=instance.num_gpus,
        instance_min_bid=instance.min_bid,
        current_bid=instance.dph_base,
        current_dph_total=instance.dph_total,
        instance_running=(cur_state == "running"),
        known_host_floor=state.last_known_host_floor,
    )
    demand = collect_demand(
        sglang_urls=sglang_urls,
        newapi_db=newapi_db,
        now_ts=ts,
        sglang_timeout=sglang_timeout,
    )
    for err in demand.errors:
        LOG.warning("Demand source warning: %s", err)

    decision, obs_state, committed_state = evaluate_policy(
        policy=policy,
        state=state,
        instance=instance,
        market=market,
        demand=demand,
        now_ts=ts,
    )

    inst_min_str = (
        f"${market.instance_min_bid:.3f}"
        if market.instance_min_bid is not None
        else "none"
    )
    bundle_min_str = (
        f"${market.bundle_min_bid:.3f}"
        if market.bundle_min_bid is not None
        else "none"
    )
    floor_flags = ""
    if market.self_bid_filtered:
        floor_flags += ",self_bid_filtered"
    if market.non_rentable_ignored > 0:
        floor_flags += f",ignored_unrentable={market.non_rentable_ignored}"

    LOG.info(
        "state=%s(actual=%s) bid=$%.3f(tot=$%.3f) host_min=$%.3f(inst=%s,bundle=%s%s) rentable=%s "
        "siblings(free=%s,rented=%s) demand(active=%d[run=%d,q=%d],5m=%d,10m=%d,15m=%d) "
        "ist_office=%s preopen=%s -> action=%s tier=%s | %s",
        instance.cur_state,
        instance.actual_status,
        instance.dph_base,
        instance.dph_total,
        market.host_min_bid,
        inst_min_str,
        bundle_min_str,
        floor_flags,
        market.machine_rentable,
        market.sibling_gpus_free,
        market.sibling_gpus_rented,
        demand.active_reqs,
        demand.running_reqs,
        demand.queue_reqs,
        demand.reqs_5m,
        demand.reqs_10m,
        demand.reqs_15m,
        decision.in_office_hours,
        decision.in_preopen_window,
        decision.action,
        decision.tier,
        decision.reason,
    )

    if decision.mutating:
        applied = execute_decision(client, instance_id, decision, dry_run=dry_run)
        next_state = committed_state if applied else obs_state
    else:
        next_state = committed_state

    if recovery_ssh_cmd.strip():
        probe_urls = _split_urls(sglang_health_urls) or _split_urls(sglang_urls)
        _recovery_outcome, next_state = maybe_run_sglang_recovery(
            cur_state=cur_state,
            target_state=decision.target_state,
            health_urls=probe_urls,
            recovery_ssh_cmd=recovery_ssh_cmd,
            state=next_state,
            now_ts=ts,
            dry_run=dry_run,
            demand=demand,
            sglang_timeout=sglang_health_timeout,
            sglang_health_timeout=sglang_health_timeout,
            sglang_api_key_file=sglang_api_key_file,
            fail_threshold=recovery_fail_threshold,
            cooldown_sec=recovery_cooldown_sec,
            cmd_timeout=recovery_cmd_timeout,
            probe_fn=recovery_probe_fn,
            runner_fn=recovery_runner_fn,
        )

    return decision, next_state


# =============================================================================
# CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Dynamic Vast.ai interruptible bid & office-hours cost optimizer. "
            "Reads VAST_API_KEY exclusively from environment variable VAST_API_KEY."
        )
    )
    parser.add_argument(
        "--instance-id",
        type=int,
        required=True,
        help="Target Vast.ai instance ID.",
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help=f"Vast.ai API base URL (default: {DEFAULT_API_BASE}).",
    )
    parser.add_argument(
        "--sglang-urls",
        default="",
        help=(
            "Comma-separated SGLang endpoint URLs or host:port values on any port "
            "to poll /metrics (e.g. 127.0.0.1:30011,127.0.0.1:30012 or "
            "http://127.0.0.1:30001,http://127.0.0.1:30002)."
        ),
    )
    parser.add_argument(
        "--newapi-db",
        default="",
        help=(
            "Optional path or file: SQLite URI for new-api DB (read-only query on "
            "logs WHERE type=2 for 5m/10m/15m/30m demand counts)."
        ),
    )
    parser.add_argument(
        "--idle-bid",
        type=float,
        default=1.00,
        help="Target $/hr bid floor when idle (default: 1.00).",
    )
    parser.add_argument(
        "--active-bid",
        type=float,
        default=1.25,
        help="Target $/hr bid floor under active demand (default: 1.25).",
    )
    parser.add_argument(
        "--peak-bid",
        type=float,
        default=1.55,
        help="Target $/hr bid floor under peak demand (default: 1.55).",
    )
    parser.add_argument(
        "--max-bid",
        type=float,
        default=1.60,
        help="Hard $/hr bid ceiling never exceeded (default: 1.60).",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.03,
        help="Minimum $/hr safety margin above host min_bid (default: 0.03).",
    )
    parser.add_argument(
        "--preempt-margin",
        type=float,
        default=0.05,
        help="Extra $/hr margin above host min_bid on preemption recovery (default: 0.05).",
    )
    parser.add_argument(
        "--cooldown-down-sec",
        type=int,
        default=300,
        help="Seconds to hold before stepping bid downward (default: 300).",
    )
    parser.add_argument(
        "--idle-window-sec",
        type=int,
        default=600,
        help="Idle observation window in seconds before stepping to idle-bid (default: 600).",
    )
    parser.add_argument(
        "--poll-sec",
        type=int,
        default=60,
        help="Polling interval in seconds for daemon loop (default: 60).",
    )
    parser.add_argument(
        "--office-hours-ist",
        default=DEFAULT_OFFICE_HOURS_IST,
        help=f"Office hours window in IST HH:MM-HH:MM (default: {DEFAULT_OFFICE_HOURS_IST}).",
    )
    parser.add_argument(
        "--hold-cap-in-office-hours",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Hold bid at or above --peak-bid during IST office hours whenever "
            "there is recent demand (reqs_15m > 0 or active_reqs > 0) "
            "(default: True; pass --no-hold-cap-in-office-hours to disable)."
        ),
    )
    parser.add_argument(
        "--office-min-bid",
        type=float,
        default=None,
        help=(
            "Optional minimum $/hr bid floor enforced during IST office hours "
            "even when idle (clamped by --max-bid; default: None)."
        ),
    )
    parser.add_argument(
        "--office-idle-minutes",
        type=float,
        default=DEFAULT_OFFICE_IDLE_MINUTES,
        help=(
            "Sustained idle window in minutes required before stepping down "
            f"during IST office hours (default: {int(DEFAULT_OFFICE_IDLE_MINUTES)})."
        ),
    )
    parser.add_argument(
        "--sglang-health-urls",
        default="",
        help=(
            "Optional comma-separated SGLang health probe URLs or host:port values "
            "on any port (TCP + /v1/models, e.g. 127.0.0.1:30011,127.0.0.1:30012); "
            "falls back to --sglang-urls when --recovery-ssh-cmd is configured."
        ),
    )
    parser.add_argument(
        "--sglang-api-key-file",
        default="",
        help=(
            "Optional path to file containing Bearer API key for SGLang "
            "/v1/models health probes (read at runtime, never logged)."
        ),
    )
    parser.add_argument(
        "--recovery-ssh-cmd",
        default="",
        help=(
            "Optional SSH/shell command to recover SGLang when cur_state=running "
            "and ALL health URLs fail for >= --recovery-fail-threshold consecutive "
            "cycles (disabled by default unless provided)."
        ),
    )
    parser.add_argument(
        "--recovery-fail-threshold",
        type=int,
        default=DEFAULT_RECOVERY_FAIL_THRESHOLD,
        help=(
            "Consecutive unhealthy poll cycles while running before triggering "
            f"--recovery-ssh-cmd (default: {DEFAULT_RECOVERY_FAIL_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--recovery-cooldown-sec",
        type=int,
        default=DEFAULT_RECOVERY_COOLDOWN_SEC,
        help=(
            "Cooldown in seconds between SGLang recovery command executions "
            f"(default: {DEFAULT_RECOVERY_COOLDOWN_SEC} = 10 min)."
        ),
    )
    parser.add_argument(
        "--recovery-cmd-timeout",
        type=float,
        default=DEFAULT_RECOVERY_CMD_TIMEOUT,
        help=(
            "Timeout in seconds for --recovery-ssh-cmd execution "
            f"(default: {DEFAULT_RECOVERY_CMD_TIMEOUT:.1f})."
        ),
    )
    parser.add_argument(
        "--low-credit-warn",
        type=float,
        default=DEFAULT_LOW_CREDIT_WARN,
        help=(
            "Emit WARNING when Vast.ai remaining credit falls below this USD "
            f"amount (CRITICAL below $3; default: {DEFAULT_LOW_CREDIT_WARN:.1f})."
        ),
    )
    parser.add_argument(
        "--low-credit-critical",
        type=float,
        default=DEFAULT_LOW_CREDIT_CRITICAL,
        help=(
            "Emit CRITICAL when Vast.ai remaining credit falls below this USD "
            f"amount (default: {DEFAULT_LOW_CREDIT_CRITICAL:.1f})."
        ),
    )
    parser.add_argument(
        "--credit-check-cycles",
        type=int,
        default=DEFAULT_CREDIT_CHECK_CYCLES,
        help=(
            "Poll-cycle interval for GET /api/v0/users/current/ credit runway "
            f"checks (startup + every N cycles; 0 disables; default: {DEFAULT_CREDIT_CHECK_CYCLES})."
        ),
    )
    parser.add_argument(
        "--enable-offhours-stop",
        action="store_true",
        default=False,
        help=(
            "Enable auto-stop outside IST office hours once idle >= 30 min ($0/hr GPU) "
            "and auto-start 10 min before window opens (OFF by default)."
        ),
    )
    parser.add_argument(
        "--offhours-idle-sec",
        type=int,
        default=1800,
        help="Idle seconds required before off-hours auto-stop (default: 1800 = 30 min).",
    )
    parser.add_argument(
        "--preopen-lead-sec",
        type=int,
        default=600,
        help="Seconds before IST office hours open to auto-start GPU (default: 600 = 10 min).",
    )
    parser.add_argument(
        "--min-bid-delta",
        type=float,
        default=0.005,
        help="Minimum $/hr difference required to issue bid_price PUT (default: 0.005).",
    )
    parser.add_argument(
        "--state-file",
        default="",
        help="Optional JSON file path to persist hysteresis/off-hours state across restarts.",
    )
    parser.add_argument(
        "--http-timeout",
        type=float,
        default=15.0,
        help="Timeout in seconds for Vast.ai API requests (default: 15.0).",
    )
    parser.add_argument(
        "--sglang-timeout",
        type=float,
        default=DEFAULT_SGLANG_TIMEOUT,
        help=(
            "Timeout in seconds for SGLang /metrics requests "
            f"(default: {DEFAULT_SGLANG_TIMEOUT:.1f})."
        ),
    )
    parser.add_argument(
        "--sglang-health-timeout",
        type=float,
        default=DEFAULT_SGLANG_HEALTH_TIMEOUT,
        help=(
            "Timeout in seconds for SGLang /v1/models recovery health probes "
            "(distinct from --sglang-timeout used for /metrics; "
            f"default: {DEFAULT_SGLANG_HEALTH_TIMEOUT:.1f})."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Log exact decisions without calling any mutating Vast.ai PUT endpoints.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        default=False,
        help="Run a single poll-and-evaluate cycle and exit.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.instance_id <= 0:
        raise ValueError("--instance-id must be a positive integer.")
    if args.max_bid <= 0:
        raise ValueError("--max-bid must be > 0.")
    for name in ("idle_bid", "active_bid", "peak_bid"):
        val = getattr(args, name)
        if val <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be > 0.")
    if args.office_min_bid is not None and args.office_min_bid <= 0:
        raise ValueError("--office-min-bid must be > 0.")
    if args.office_idle_minutes < 0:
        raise ValueError("--office-idle-minutes must be >= 0.")
    if args.min_margin < 0 or args.preempt_margin < 0:
        raise ValueError("--min-margin and --preempt-margin must be >= 0.")
    if args.cooldown_down_sec < 0 or args.idle_window_sec < 0:
        raise ValueError("--cooldown-down-sec and --idle-window-sec must be >= 0.")
    if args.poll_sec < 1:
        raise ValueError("--poll-sec must be >= 1.")
    if args.offhours_idle_sec < 0 or args.preopen_lead_sec < 0:
        raise ValueError("--offhours-idle-sec and --preopen-lead-sec must be >= 0.")
    if args.recovery_fail_threshold < 1:
        raise ValueError("--recovery-fail-threshold must be >= 1.")
    if args.recovery_cooldown_sec < 0:
        raise ValueError("--recovery-cooldown-sec must be >= 0.")
    if args.recovery_cmd_timeout <= 0:
        raise ValueError("--recovery-cmd-timeout must be > 0.")
    if args.low_credit_warn < 0 or args.low_credit_critical < 0:
        raise ValueError("--low-credit-warn and --low-credit-critical must be >= 0.")
    if args.credit_check_cycles < 0:
        raise ValueError("--credit-check-cycles must be >= 0.")
    if args.http_timeout <= 0:
        raise ValueError("--http-timeout must be > 0.")
    if args.sglang_timeout <= 0:
        raise ValueError("--sglang-timeout must be > 0.")
    if args.sglang_health_timeout <= 0:
        raise ValueError("--sglang-health-timeout must be > 0.")
    parse_office_hours(args.office_hours_ist)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    try:
        _validate_args(args)
    except ValueError as exc:
        LOG.error("Invalid arguments: %s", exc)
        return 2

    api_key = os.environ.get("VAST_API_KEY", "").strip()
    if not api_key:
        LOG.error(
            "Missing VAST_API_KEY environment variable. Set VAST_API_KEY before running."
        )
        return 2

    policy = BidPolicy(
        idle_bid=args.idle_bid,
        active_bid=args.active_bid,
        peak_bid=args.peak_bid,
        max_bid=args.max_bid,
        min_margin=args.min_margin,
        preempt_margin=args.preempt_margin,
        cooldown_down_sec=args.cooldown_down_sec,
        idle_window_sec=args.idle_window_sec,
        office_hours_ist=args.office_hours_ist,
        enable_offhours_stop=args.enable_offhours_stop,
        offhours_idle_sec=args.offhours_idle_sec,
        preopen_lead_sec=args.preopen_lead_sec,
        min_bid_delta=args.min_bid_delta,
        hold_cap_in_office_hours=args.hold_cap_in_office_hours,
        office_min_bid=args.office_min_bid,
        office_idle_sec=int(round(args.office_idle_minutes * 60.0)),
    )

    sglang_urls = _split_urls(args.sglang_urls)
    sglang_health_urls = _split_urls(args.sglang_health_urls)
    client = VastClient(
        api_key=api_key,
        api_base=args.api_base,
        timeout=args.http_timeout,
    )
    state = load_state(args.state_file)

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        LOG.info("Received signal %d; shutting down cleanly.", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    office_min_str = (
        f"${policy.office_min_bid:.2f}"
        if policy.office_min_bid is not None
        else "none"
    )
    LOG.info(
        "Starting vast_dynamic_bidder: instance=%d dry_run=%s once=%s "
        "bids(idle=%.2f,active=%.2f,peak=%.2f,cap=%.2f,margin=%.2f) "
        "office(hours=%s IST,shield=%s,min_bid=%s,idle_min=%.1f) "
        "recovery_hook=%s(threshold=%d,health_timeout=%.1fs) low_credit(warn=$%.2f,crit=$%.2f,every=%d) "
        "cooldown=%ds poll=%ds offhours_stop=%s",
        args.instance_id,
        args.dry_run,
        args.once,
        policy.idle_bid,
        policy.active_bid,
        policy.peak_bid,
        policy.max_bid,
        policy.min_margin,
        policy.office_hours_ist,
        policy.hold_cap_in_office_hours,
        office_min_str,
        policy.office_idle_sec / 60.0,
        "enabled" if args.recovery_ssh_cmd.strip() else "disabled",
        args.recovery_fail_threshold,
        args.sglang_health_timeout,
        args.low_credit_warn,
        args.low_credit_critical,
        args.credit_check_cycles,
        policy.cooldown_down_sec,
        args.poll_sec,
        policy.enable_offhours_stop,
    )

    cycle_index = 0
    while not stop_event.is_set():
        try:
            _decision, state = run_cycle(
                client=client,
                instance_id=args.instance_id,
                policy=policy,
                state=state,
                sglang_urls=sglang_urls,
                newapi_db=args.newapi_db,
                dry_run=args.dry_run,
                sglang_timeout=args.sglang_timeout,
                cycle_index=cycle_index,
                sglang_health_urls=sglang_health_urls,
                sglang_health_timeout=args.sglang_health_timeout,
                sglang_api_key_file=args.sglang_api_key_file,
                recovery_ssh_cmd=args.recovery_ssh_cmd,
                recovery_fail_threshold=args.recovery_fail_threshold,
                recovery_cooldown_sec=args.recovery_cooldown_sec,
                recovery_cmd_timeout=args.recovery_cmd_timeout,
                low_credit_warn=args.low_credit_warn,
                low_credit_critical=args.low_credit_critical,
                credit_check_cycles=args.credit_check_cycles,
            )
            cycle_index += 1
            if not args.dry_run and args.state_file:
                save_state(args.state_file, state)
        except InstanceNotFoundError as exc:
            LOG.error("%s", exc)
            if args.once:
                return 1
        except VastApiError as exc:
            LOG.error("Vast.ai API error: %s", exc)
            if args.once:
                return 1
        except Exception as exc:
            LOG.exception("Unexpected error in bidder cycle: %s", exc)
            if args.once:
                return 1

        if args.once:
            break
        stop_event.wait(args.poll_sec)

    return 0


if __name__ == "__main__":
    sys.exit(main())
