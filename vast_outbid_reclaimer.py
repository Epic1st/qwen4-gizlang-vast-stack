#!/usr/bin/env python3
"""24/7 Automated Vast.ai Outbid Reclaimer, Service Healer & Safe Step-Down Controller.

Designed as a single authoritative controller per interruptible Vast.ai pod (e.g.
#10000001, 8x RTX PRO 6000 WS running DP=16 CUDA MPS Gizlang workers behind a local
sticky proxy at http://127.0.0.1:30000/proxy-stats).

4-Stage Automated State Machine:
  Stage 1 - Fast Outbid Detection (--poll-sec 10):
      Polls GET /api/v1/instances/ and VPS /proxy-stats every 10s.
      - Respects a 90s RECLAIM_BOOTING grace window when intended_status == "running"
        and cur_state in ("running", "loading", "starting", "created") while the
        container restarts after a reclaim (prevents false outbid loops).
      - Triggers immediate RECLAIM if intended_status == "stopped" OR
        cur_state == "stopped" OR actual_status in ("exited", "stopped", None)
        OR "outbid" in status_msg.
      - Triggers SERVICE-ONLY HEAL if instance is "running" but healthy_backends < 16
        for --service-fail-threshold (3) consecutive polls (30s).
  Stage 2 - Immediate Higher-Bid Reclaim + Instant Post-Win Lowering:
      Queries live competing min_bid on machine_id (POST /api/v0/bundles/ + instance
      min_bid), detects On-Demand locks cleanly without API spam, computes winning
      bid = min(reclaim_max_bid, round(competing * 1.06 + 0.10, 2)), updates bid_price
      + starts instance, confirms win (intended=running, cur=running, dph matches bid),
      and immediately lowers bid to max(target_bid, pre_reclaim_floor + floor_buffer,
      learned_floor) BEFORE Stage 3 boot (--instant-lower-after-win default True).
  Stage 3 - Auto-Start 16/16 CUDA MPS Service + Dynamic SSH Discovery:
      Waits up to 90s for actual_status == "running", dynamically resolves live SSH
      endpoint (FRP 127.0.0.1:30025 -> public_ipaddr:ports['22/tcp'] -> ssh_host:ssh_port),
      kicks /root/onstart.sh idempotently if not already booting, and waits up to 240s
      for VPS /proxy-stats healthy_backends >= expected_backends (16).
  Stage 4 - Immediate Price Lowering + Host Floor & Anti-Ping-Pong Protection:
      Once continuously healthy (16/16) for --stepdown-cooldown (15s default),
      drops bid in ONE clean step to safe_low = max(target_bid, learned_floor,
      host_floor_bid) where host_floor_bid tracks live_host_min_bid + --floor-buffer
      (falling back to observed_host_floor within 3600s when Vast self-masks bundles).
      Persists (last_stepdown_ts, prev_safe_bid, new_lower_bid) to JSON state; if an
      outbid occurs within --pingpong-window (180s default) after lowering, reclaims
      at competing * 1.06 + $0.10, immediately lowers to learned_floor = max(target_bid,
      competing + pingpong_buffer), and locks that floor for --pingpong-lock-sec (600s).

Secrets Policy:
  Reads VAST_API_KEY exclusively from environment (or systemd EnvironmentFile).
  Never hardcodes API keys, tokens, or passwords.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

LOG = logging.getLogger("vast_outbid_reclaimer")

DEFAULT_VAST_API_BASE = "https://console.vast.ai"
DEFAULT_PROXY_STATS_URL = "http://127.0.0.1:30000/proxy-stats"
DEFAULT_STATE_FILE = "/opt/vast-bidder/reclaimer_state.json"
DEFAULT_SSH_KEY = "/root/.ssh/id_ed25519_vast"
DEFAULT_FRP_SSH_HOST = "127.0.0.1"
DEFAULT_FRP_SSH_PORT = 30025
DEFAULT_ONSTART_CMD = "bash /root/onstart.sh"


# ---------------------------------------------------------------------------
# Helpers & Data Models
# ---------------------------------------------------------------------------


def _to_float_opt(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if f == f else None  # NaN check
    except (TypeError, ValueError):
        return None


def _to_int_opt(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _round_cents(val: float) -> float:
    return round(float(val), 2)


def _utc_iso(ts: float | None = None) -> str:
    t = time.time() if ts is None else ts
    return dt.datetime.fromtimestamp(t, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclasses.dataclass
class ReclaimerConfig:
    instance_id: int
    poll_sec: float = 10.0
    proxy_stats_url: str = DEFAULT_PROXY_STATS_URL
    proxy_timeout_sec: float = 5.0
    expected_backends: int = 16
    service_fail_threshold: int = 3
    service_heal_cooldown_sec: float = 120.0

    # Stage 2 reclaim parameters
    reclaim_max_bid: float = 7.50
    reclaim_margin_pct: float = 0.06
    reclaim_margin_abs: float = 0.10
    reclaim_escalate_pct: float = 0.06
    reclaim_max_retries: int = 3
    reclaim_poll_sec: float = 15.0
    reclaim_poll_step_sec: float = 3.0
    ondemand_backoff_sec: float = 60.0

    # Stage 3 boot & service recovery parameters
    boot_wait_sec: float = 90.0
    boot_poll_step_sec: float = 3.0
    service_ready_timeout_sec: float = 240.0
    service_ready_poll_sec: float = 5.0
    ssh_key: str = DEFAULT_SSH_KEY
    ssh_user: str = "root"
    ssh_timeout_sec: float = 10.0
    frp_ssh_host: str = DEFAULT_FRP_SSH_HOST
    frp_ssh_port: int = DEFAULT_FRP_SSH_PORT
    onstart_cmd: str = DEFAULT_ONSTART_CMD

    # Stage 4 immediate lowering & anti-ping-pong parameters
    target_bid: float = 4.35
    instant_lower_after_win: bool = True
    floor_buffer: float = 0.02
    pingpong_buffer: float = 0.05
    stepdown_cooldown_sec: float = 15.0
    stepdown_interval_sec: float = 15.0
    stepdown_step: float = 0.0  # 0.0 = immediate one-step drop to safe_low
    pingpong_window_sec: float = 180.0
    pingpong_lock_sec: float = 600.0

    # Misc
    credit_check_interval_sec: float = 600.0
    low_credit_warn: float = 10.0
    state_file: str = DEFAULT_STATE_FILE
    vast_api_base: str = DEFAULT_VAST_API_BASE
    dry_run: bool = False


@dataclasses.dataclass
class InstanceSnapshot:
    instance_id: int
    machine_id: int | None
    num_gpus: int
    actual_status: str | None
    intended_status: str | None
    cur_state: str | None
    status_msg: str
    dph_base: float
    dph_total: float
    min_bid: float | None
    is_bid: bool
    rentable: bool | None
    public_ipaddr: str | None
    ports: dict[str, Any]
    ssh_host: str | None
    ssh_port: int | None

    @classmethod
    def from_api(cls, item: dict[str, Any]) -> InstanceSnapshot:
        raw_actual = item.get("actual_status")
        actual = str(raw_actual).strip().lower() if raw_actual is not None else None
        raw_intended = item.get("intended_status")
        intended = str(raw_intended).strip().lower() if raw_intended is not None else None
        raw_cur = item.get("cur_state")
        cur = str(raw_cur).strip().lower() if raw_cur is not None else None
        ports_raw = item.get("ports")
        ports = ports_raw if isinstance(ports_raw, dict) else {}
        rentable_raw = item.get("rentable")
        rentable = bool(rentable_raw) if isinstance(rentable_raw, bool) else None
        return cls(
            instance_id=_to_int_opt(item.get("id")) or 0,
            machine_id=_to_int_opt(item.get("machine_id")),
            num_gpus=max(1, _to_int_opt(item.get("num_gpus")) or 1),
            actual_status=actual,
            intended_status=intended,
            cur_state=cur,
            status_msg=str(item.get("status_msg") or ""),
            dph_base=_to_float_opt(item.get("dph_base")) or 0.0,
            dph_total=_to_float_opt(item.get("dph_total")) or 0.0,
            min_bid=_to_float_opt(item.get("min_bid")),
            is_bid=bool(item.get("is_bid", True)),
            rentable=rentable,
            public_ipaddr=str(item.get("public_ipaddr")).strip()
            if item.get("public_ipaddr")
            else None,
            ports=ports,
            ssh_host=str(item.get("ssh_host")).strip() if item.get("ssh_host") else None,
            ssh_port=_to_int_opt(item.get("ssh_port")),
        )

    def is_outbid_or_stopped(self) -> bool:
        if self.intended_status == "stopped":
            return True
        if self.cur_state == "stopped":
            return True
        if self.actual_status in ("exited", "stopped", None, ""):
            return True
        if "outbid" in self.status_msg.lower():
            return True
        return False

    def is_running(self) -> bool:
        return self.actual_status == "running" and self.intended_status == "running"

    def is_starting_or_running(self) -> bool:
        return self.intended_status == "running" and self.actual_status in (
            "running",
            "loading",
            "creating",
            "starting",
        )


@dataclasses.dataclass
class ProxySnapshot:
    reachable: bool
    healthy_backends: int = 0
    total_backends: int = 0
    in_flight: int = 0
    error: str = ""


@dataclasses.dataclass
class MarketInfo:
    machine_id: int | None
    rentable: bool
    on_demand_locked: bool
    competing_min_bid: float | None
    live_host_min_bid: float | None
    free_gpu_max: int = 0
    total_offers: int = 0
    rentable_offers: int = 0


@dataclasses.dataclass
class ReclaimerState:
    healthy_since_ts: float | None = None
    last_reclaim_ts: float | None = None
    last_reclaim_bid: float | None = None
    last_stepdown_ts: float | None = None
    last_stepdown_prev_bid: float | None = None
    last_stepdown_new_bid: float | None = None
    learned_floor: float = 0.0
    learned_floor_until: float = 0.0
    pingpong_trips: int = 0
    reclaim_count: int = 0
    stepdown_count: int = 0
    service_heal_count: int = 0
    service_unhealthy_streak: int = 0
    last_service_heal_ts: float | None = None
    ondemand_locked_until: float = 0.0
    last_credit_check_ts: float = 0.0
    observed_host_floor: float = 0.0
    observed_host_floor_ts: float = 0.0
    recent_own_bids: list[list[float]] = dataclasses.field(default_factory=list)

    def active_learned_floor(self, now: float) -> float:
        if self.learned_floor > 0 and self.learned_floor_until > now:
            return round(self.learned_floor, 2)
        return 0.0

    def active_observed_host_floor(self, now: float, max_age_sec: float = 3600.0) -> float:
        if (
            self.observed_host_floor > 0
            and self.observed_host_floor_ts > 0
            and (now - self.observed_host_floor_ts) <= max_age_sec
        ):
            return round(self.observed_host_floor, 4)
        return 0.0

    def record_own_bid(self, now: float, price: float, ttl_sec: float = 900.0) -> None:
        cutoff = now - ttl_sec
        self.recent_own_bids = [
            pair for pair in self.recent_own_bids if len(pair) == 2 and pair[0] >= cutoff
        ]
        self.recent_own_bids.append([round(now, 1), round(price, 3)])
        if len(self.recent_own_bids) > 32:
            self.recent_own_bids = self.recent_own_bids[-32:]

    def is_recent_own_bid(self, now: float, candidate: float, tol: float = 0.025) -> bool:
        cutoff = now - 900.0
        direct_tol = min(tol, 0.009)
        for pair in self.recent_own_bids:
            if len(pair) != 2 or pair[0] < cutoff:
                continue
            own_p = pair[1]
            if abs(candidate - own_p) <= direct_tol:
                return True
            if abs(candidate - round(own_p * 1.05 + 0.005, 3)) <= tol:
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReclaimerState:
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if filtered.get("observed_host_floor") is None:
            filtered["observed_host_floor"] = 0.0
        if filtered.get("observed_host_floor_ts") is None:
            filtered["observed_host_floor_ts"] = 0.0
        return cls(**filtered)


def load_state(path: str) -> ReclaimerState:
    if not path or not os.path.exists(path):
        return ReclaimerState()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict):
            return ReclaimerState.from_dict(raw)
    except Exception as exc:
        LOG.warning("Failed to load state file %s (%s); starting fresh.", path, exc)
    return ReclaimerState()


def save_state(path: str, state: ReclaimerState) -> None:
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".reclaimer_state_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state.to_dict(), fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Vast.ai & Proxy Clients
# ---------------------------------------------------------------------------


class VastApiError(RuntimeError):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        payload: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class VastClient:
    def __init__(self, api_key: str, base_url: str = DEFAULT_VAST_API_BASE, timeout: float = 15.0) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        retries: int = 2,
    ) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "vast-outbid-reclaimer/1.0",
        }
        body: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")

        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        parsed = json.loads(raw) if raw.strip() else {}
                    except json.JSONDecodeError:
                        parsed = raw
                    return int(resp.status), parsed
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
                try:
                    parsed = json.loads(raw) if raw.strip() else {}
                except json.JSONDecodeError:
                    parsed = raw
                if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(min(4.0, 0.8 * (attempt + 1)))
                    last_exc = VastApiError(f"HTTP {exc.code}: {raw[:300]}", exc.code, parsed)
                    continue
                return int(exc.code), parsed
            except Exception as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(min(4.0, 0.8 * (attempt + 1)))
                    continue
                raise VastApiError(f"{method} {path} failed: {exc}") from exc
        raise VastApiError(f"{method} {path} failed: {last_exc}")

    def get_instance(self, instance_id: int) -> InstanceSnapshot | None:
        status, data = self._request("GET", "/api/v1/instances/")
        if status >= 400 or not isinstance(data, dict):
            raise VastApiError(f"GET /api/v1/instances/ HTTP {status}: {str(data)[:200]}", status, data)
        for item in data.get("instances", []):
            if isinstance(item, dict) and _to_int_opt(item.get("id")) == instance_id:
                return InstanceSnapshot.from_api(item)
        return None

    def get_machine_bundles(self, machine_id: int) -> list[dict[str, Any]]:
        payload = {
            "machine_id": {"eq": machine_id},
            "type": "bid",
            "order": [["min_bid", "asc"]],
            "limit": 64,
        }
        status, data = self._request("POST", "/api/v0/bundles/", payload=payload)
        if status >= 400:
            raise VastApiError(f"POST /api/v0/bundles/ HTTP {status}: {str(data)[:200]}", status, data)
        if isinstance(data, dict):
            raw_offers = data.get("offers", [])
        elif isinstance(data, list):
            raw_offers = data
        else:
            raw_offers = []
        return [
            o
            for o in raw_offers
            if isinstance(o, dict) and (_to_int_opt(o.get("machine_id")) in (None, machine_id))
        ]

    def set_bid_price(self, instance_id: int, price: float) -> tuple[int, Any]:
        return self._request(
            "PUT",
            f"/api/v0/instances/bid_price/{instance_id}/",
            payload={"price": _round_cents(price)},
            retries=1,
        )

    def start_instance(self, instance_id: int) -> tuple[int, Any]:
        return self._request(
            "PUT",
            f"/api/v0/instances/{instance_id}/",
            payload={"state": "running"},
            retries=1,
        )

    def get_credit(self) -> float | None:
        status, data = self._request("GET", "/api/v0/users/current/", retries=1)
        if status >= 400 or not isinstance(data, dict):
            return None
        return _to_float_opt(data.get("credit"))


def fetch_proxy_stats(url: str, timeout: float = 5.0) -> ProxySnapshot:
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(data, dict):
            return ProxySnapshot(reachable=False, error="non-dict JSON")
        totals = data.get("totals") if isinstance(data.get("totals"), dict) else {}
        return ProxySnapshot(
            reachable=True,
            healthy_backends=_to_int_opt(data.get("healthy_backends")) or 0,
            total_backends=_to_int_opt(data.get("total_backends")) or 0,
            in_flight=_to_int_opt(totals.get("in_flight")) or 0,
        )
    except Exception as exc:
        return ProxySnapshot(reachable=False, error=str(exc))


# ---------------------------------------------------------------------------
# Market Analysis (Self-Bid Filtering & On-Demand Lock Detection)
# ---------------------------------------------------------------------------


def _normalize_offer_min_bid(offer: dict[str, Any], target_gpus: int) -> float | None:
    bid = _to_float_opt(offer.get("min_bid"))
    if bid is None or bid <= 0:
        return None
    offer_gpus = _to_int_opt(offer.get("num_gpus"))
    if offer_gpus is None or offer_gpus <= 0 or offer_gpus == target_gpus:
        return round(bid, 4)
    return round((bid / offer_gpus) * target_gpus, 4)


def analyze_market(
    inst: InstanceSnapshot,
    offers: Sequence[dict[str, Any]],
    state: ReclaimerState,
    now: float,
) -> MarketInfo:
    """Analyze host market state for both RECLAIM (stopped) and STEP-DOWN (running)."""
    target_gpus = max(1, inst.num_gpus)
    rentable_offers = [o for o in offers if bool(o.get("rentable", False))]
    free_offers = [o for o in rentable_offers if not bool(o.get("rented", False))]
    rented_rentable = [o for o in rentable_offers if bool(o.get("rented", False))]

    free_gpu_max = max(
        (_to_int_opt(o.get("num_gpus")) or 0 for o in free_offers),
        default=0,
    )
    has_rentable_fit = any(
        (_to_int_opt(o.get("num_gpus")) or 0) >= target_gpus for o in rentable_offers
    )
    machine_rentable = has_rentable_fit or (inst.rentable is True)

    # On-demand lock detection when stopped:
    # If instance reports rentable=False AND no rentable bid offers exist for target_gpus
    # (either bundles returned empty or all offers have rentable=False), host is on-demand locked.
    on_demand_locked = (
        not inst.is_running()
        and inst.rentable is False
        and not has_rentable_fit
        and len(rentable_offers) == 0
    )

    cur_bid = inst.dph_base
    cur_tot = inst.dph_total

    def _is_self_shadow(val: float, *, include_ge_cur_bid: bool = True) -> bool:
        if cur_bid > 0:
            if include_ge_cur_bid and val >= round(cur_bid - 0.005, 4):
                return True
            if abs(val - cur_bid) <= 0.009:
                return True
            if abs(val - round(cur_bid * 1.05 + 0.005, 3)) <= 0.03:
                return True
        if cur_tot > 0 and abs(val - cur_tot) <= 0.025:
            return True
        if state.is_recent_own_bid(now, val, tol=0.025):
            return True
        return False

    # 1) Competing min_bid (used when STOPPED to calculate winning reclaim bid):
    # Filter out our own recent/current bid shadow whenever intended_status == "running"
    # (e.g. transient container restart while actual_status == "exited"), while keeping
    # genuine competing bids when intended_status == "stopped".
    filter_self_competing = inst.intended_status == "running"
    competing_candidates: list[float] = []
    if inst.min_bid is not None and inst.min_bid > 0:
        cand = round(inst.min_bid, 4)
        if not (filter_self_competing and _is_self_shadow(cand, include_ge_cur_bid=False)):
            competing_candidates.append(cand)
    exact_rentable = [
        o for o in rentable_offers if (_to_int_opt(o.get("num_gpus")) or 0) == target_gpus
    ]
    bundle_pool = exact_rentable or rentable_offers
    for o in bundle_pool:
        norm = _normalize_offer_min_bid(o, target_gpus)
        if norm is not None and norm > 0:
            if not (filter_self_competing and _is_self_shadow(norm, include_ge_cur_bid=False)):
                competing_candidates.append(norm)
    competing_min_bid = max(competing_candidates) if competing_candidates else None

    # 2) Live host_min_bid while RUNNING (filters out our own self-bid shadow!):
    live_host_min_bid: float | None = None
    if inst.is_running() or inst.intended_status == "running":
        if free_offers:
            free_bids = [
                b for o in free_offers if (b := _normalize_offer_min_bid(o, target_gpus)) is not None
            ]
            if free_bids:
                live_host_min_bid = min(free_bids)
        else:
            non_self: list[float] = []
            if (
                inst.min_bid is not None
                and inst.min_bid > 0
                and not _is_self_shadow(inst.min_bid, include_ge_cur_bid=True)
            ):
                non_self.append(round(inst.min_bid, 4))
            same_or_smaller = [
                o
                for o in rented_rentable
                if (_to_int_opt(o.get("num_gpus")) or target_gpus) <= target_gpus
            ]
            for o in (same_or_smaller or rented_rentable):
                norm = _normalize_offer_min_bid(o, target_gpus)
                if norm is not None and norm > 0 and not _is_self_shadow(norm, include_ge_cur_bid=True):
                    non_self.append(norm)
            if non_self:
                live_host_min_bid = min(non_self)
    else:
        live_host_min_bid = competing_min_bid

    return MarketInfo(
        machine_id=inst.machine_id,
        rentable=machine_rentable,
        on_demand_locked=on_demand_locked,
        competing_min_bid=competing_min_bid,
        live_host_min_bid=live_host_min_bid,
        free_gpu_max=free_gpu_max,
        total_offers=len(offers),
        rentable_offers=len(rentable_offers),
    )


# ---------------------------------------------------------------------------
# Dynamic SSH Discovery & Remote Onstart Kick
# ---------------------------------------------------------------------------


def _tcp_port_open(host: str, port: int, timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def resolve_ssh_candidates(
    inst: InstanceSnapshot,
    cfg: ReclaimerConfig,
    tcp_probe: Callable[[str, int, float], bool] = _tcp_port_open,
) -> list[tuple[str, int, str]]:
    """Return ordered list of (host, port, label) SSH targets from live Vast API state."""
    candidates: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int]] = set()

    # 1. FRP tunnel loopback (fastest when frpc already reconnected)
    if cfg.frp_ssh_host and cfg.frp_ssh_port > 0:
        if tcp_probe(cfg.frp_ssh_host, cfg.frp_ssh_port, 2.0):
            key = (cfg.frp_ssh_host, cfg.frp_ssh_port)
            candidates.append((cfg.frp_ssh_host, cfg.frp_ssh_port, "frp"))
            seen.add(key)

    # 2. Direct mapped port 22/tcp from live Vast instance ports dict
    port_mappings = inst.ports.get("22/tcp") if isinstance(inst.ports, dict) else None
    if inst.public_ipaddr and isinstance(port_mappings, list):
        for entry in port_mappings:
            if not isinstance(entry, dict):
                continue
            hp = _to_int_opt(entry.get("HostPort"))
            if hp and hp > 0:
                key = (inst.public_ipaddr, hp)
                if key not in seen:
                    candidates.append((inst.public_ipaddr, hp, "direct_22"))
                    seen.add(key)
                break

    # 3. Vast SSH proxy host:port
    if inst.ssh_host and inst.ssh_port and inst.ssh_port > 0:
        key = (inst.ssh_host, inst.ssh_port)
        if key not in seen:
            candidates.append((inst.ssh_host, inst.ssh_port, "vast_proxy"))
            seen.add(key)

    return candidates


def build_remote_kick_script(onstart_cmd: str, expected_backends: int) -> str:
    """Idempotent remote bash command: skips if onstart already running or workers healthy."""
    return (
        "set -e; "
        "if pgrep -f 'bash /root/onstart\\.sh' >/dev/null 2>&1; then "
        "  echo 'ONSTART_ALREADY_RUNNING'; exit 0; "
        "fi; "
        "GIZ_CNT=$(pgrep -fc '/opt/giz-ai/bin/giz ai serve' 2>/dev/null || echo 0); "
        "FRPC_OK=$(pgrep -x frpc >/dev/null 2>&1 && echo 1 || echo 0); "
        "MPS_OK=$(pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1 && echo 1 || echo 0); "
        f"if [ \"$GIZ_CNT\" -ge {int(expected_backends)} ] && [ \"$FRPC_OK\" -eq 1 ] && [ \"$MPS_OK\" -eq 1 ]; then "
        "  echo \"WORKERS_ALREADY_UP giz=$GIZ_CNT frpc=1 mps=1\"; exit 0; "
        "fi; "
        f"nohup {onstart_cmd} </dev/null >/var/log/onstart-reclaim.log 2>&1 & "
        "echo \"ONSTART_LAUNCHED pid=$! prev_giz=$GIZ_CNT frpc=$FRPC_OK mps=$MPS_OK\""
    )


def default_ssh_runner(
    host: str,
    port: int,
    user: str,
    ssh_key: str,
    remote_cmd: str,
    timeout: float,
) -> tuple[bool, str]:
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={max(3, int(timeout))}",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-i",
        ssh_key,
        "-p",
        str(port),
        f"{user}@{host}",
        remote_cmd,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout + 8.0,
            check=False,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode == 0:
            return True, out or "ok"
        return False, f"rc={proc.returncode} err={err[:200]} out={out[:120]}"
    except Exception as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# Core 4-Stage Controller
# ---------------------------------------------------------------------------


def _is_resources_unavailable(status: int, payload: Any) -> bool:
    text = json.dumps(payload).lower() if isinstance(payload, (dict, list)) else str(payload).lower()
    if "resources_unavailable" in text:
        return True
    if isinstance(payload, dict) and payload.get("success") is False and "unavailable" in text:
        return True
    return status in (400, 409) and "unavailable" in text


class OutbidReclaimer:
    def __init__(
        self,
        cfg: ReclaimerConfig,
        vast: VastClient,
        state: ReclaimerState,
        *,
        proxy_fetcher: Callable[[str, float], ProxySnapshot] = fetch_proxy_stats,
        ssh_runner: Callable[[str, int, str, str, str, float], tuple[bool, str]] = default_ssh_runner,
        tcp_probe: Callable[[str, int, float], bool] = _tcp_port_open,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.vast = vast
        self.state = state
        self.proxy_fetcher = proxy_fetcher
        self.ssh_runner = ssh_runner
        self.tcp_probe = tcp_probe
        self.clock = clock
        self.sleeper = sleeper

    def _persist(self) -> None:
        if self.cfg.state_file:
            save_state(self.cfg.state_file, self.state)

    def _maybe_log_credit(self, now: float) -> None:
        if (now - self.state.last_credit_check_ts) < self.cfg.credit_check_interval_sec:
            return
        self.state.last_credit_check_ts = now
        try:
            credit = self.vast.get_credit()
            if credit is not None:
                if credit < self.cfg.low_credit_warn:
                    LOG.warning("Vast credit LOW: $%.2f (warn < $%.2f)", credit, self.cfg.low_credit_warn)
                else:
                    LOG.info("Vast credit balance: $%.2f", credit)
        except Exception as exc:
            LOG.warning("Credit check failed: %s", exc)

    def _query_market(self, inst: InstanceSnapshot, now: float) -> MarketInfo:
        offers: list[dict[str, Any]] = []
        if inst.machine_id is not None:
            try:
                offers = self.vast.get_machine_bundles(inst.machine_id)
            except Exception as exc:
                LOG.warning("Bundle query failed for machine_id=%s: %s", inst.machine_id, exc)
        market = analyze_market(inst, offers, self.state, now)
        if inst.is_running() and market.live_host_min_bid is not None and market.live_host_min_bid > 0:
            prev_floor = self.state.observed_host_floor
            self.state.observed_host_floor = round(market.live_host_min_bid, 4)
            self.state.observed_host_floor_ts = now
            if abs(prev_floor - self.state.observed_host_floor) > 0.0005 or prev_floor <= 0:
                self._persist()
        return market

    def _is_reclaim_booting(self, inst: InstanceSnapshot, now: float) -> bool:
        """Return True during the 90s post-reclaim grace window while container restarts."""
        if inst.intended_status != "running":
            return False
        if inst.cur_state not in ("running", "loading", "starting", "created"):
            return False
        if self.state.last_reclaim_ts is None or (now - self.state.last_reclaim_ts) > 90.0:
            return False
        return inst.actual_status in ("exited", "loading", "created", "creating", "starting", None, "")

    def _check_pingpong_trip(self, now: float, competing_min_bid: float | None) -> float:
        """Trip anti-ping-pong circuit breaker if outbid occurred shortly after lowering.

        Locks learned_floor = max(target_bid, competing_min_bid + pingpong_buffer)
        (or prev_safe / lowered * 1.06 + 0.05 fallback when competing_min_bid is unavailable)
        for --pingpong-lock-sec (600s = 10 min) so post-recovery lowering drops straight to
        competing + $0.05 without triggering another immediate kick, then re-probes target_bid
        after 10 minutes.
        """
        if (
            self.state.last_stepdown_ts is not None
            and (now - self.state.last_stepdown_ts) <= self.cfg.pingpong_window_sec
        ):
            prev_safe = self.state.last_stepdown_prev_bid or 0.0
            lowered = self.state.last_stepdown_new_bid or 0.0
            if competing_min_bid is not None and competing_min_bid > 0:
                computed_floor = max(
                    self.cfg.target_bid,
                    _round_cents(competing_min_bid + self.cfg.pingpong_buffer),
                    self.state.active_learned_floor(now),
                )
            else:
                computed_floor = max(
                    self.cfg.target_bid,
                    prev_safe,
                    _round_cents(lowered * 1.06 + self.cfg.pingpong_buffer),
                    self.state.active_learned_floor(now),
                )
            locked_floor = min(self.cfg.reclaim_max_bid, _round_cents(computed_floor))
            self.state.learned_floor = locked_floor
            self.state.learned_floor_until = now + self.cfg.pingpong_lock_sec
            self.state.pingpong_trips += 1
            # Clear last_stepdown_ts so we don't re-trip twice for the same event
            self.state.last_stepdown_ts = None
            self._persist()
            LOG.warning(
                "PINGPONG_CIRCUIT_BREAKER_TRIPPED: outbid within %.0fs of lowering "
                "($%.2f -> $%.2f, competing=%s); locking learned_floor=$%.2f/hr for %.0fs (trips=%d)",
                self.cfg.pingpong_window_sec,
                prev_safe,
                lowered,
                f"${competing_min_bid:.3f}" if competing_min_bid else "none",
                locked_floor,
                self.cfg.pingpong_lock_sec,
                self.state.pingpong_trips,
            )
            return locked_floor
        return self.state.active_learned_floor(now)

    # -----------------------------------------------------------------------
    # Stage 2: Immediate Higher-Bid Reclaim
    # -----------------------------------------------------------------------

    def _stage2_reclaim(self, inst: InstanceSnapshot) -> tuple[bool, str, InstanceSnapshot]:
        now = self.clock()
        if self.state.ondemand_locked_until > now:
            rem = int(self.state.ondemand_locked_until - now)
            LOG.warning(
                "ON_DEMAND_LOCKED_BACKOFF: pod #%d machine_id=%s backing off %ds remaining.",
                inst.instance_id,
                inst.machine_id,
                rem,
            )
            return False, "ondemand_backoff", inst

        market = self._query_market(inst, now)
        if market.on_demand_locked:
            self.state.ondemand_locked_until = now + self.cfg.ondemand_backoff_sec
            self.state.healthy_since_ts = None
            self._persist()
            LOG.error(
                "ON_DEMAND_LOCKED: pod #%d machine_id=%s is not preemptible (rentable=False, "
                "rentable_offers=0); backing off %.0fs without API spam.",
                inst.instance_id,
                inst.machine_id,
                self.cfg.ondemand_backoff_sec,
            )
            return False, "on_demand_locked", inst

        # Record genuine non-self-shadow competing_min_bid into observed_host_floor
        # when we were NOT outbid above our own recent bid.
        if market.competing_min_bid is not None and market.competing_min_bid > 0:
            recent_own_max = max(
                (p[1] for p in self.state.recent_own_bids if len(p) == 2 and p[0] >= now - 900.0),
                default=0.0,
            )
            if (
                self.state.last_stepdown_ts is not None
                and (now - self.state.last_stepdown_ts) <= 900.0
                and self.state.last_stepdown_prev_bid
            ):
                recent_own_max = max(recent_own_max, self.state.last_stepdown_prev_bid)
            outbid_above_own_recent = (
                recent_own_max > 0 and market.competing_min_bid > recent_own_max + 0.01
            )
            active_obs = self.state.active_observed_host_floor(now)
            if (
                not outbid_above_own_recent
                and not self.state.is_recent_own_bid(now, market.competing_min_bid)
                and (active_obs <= 0 or market.competing_min_bid < active_obs)
            ):
                self.state.observed_host_floor = round(market.competing_min_bid, 4)
                self.state.observed_host_floor_ts = now
                self._persist()

        non_self_inst_min = inst.min_bid if inst.intended_status != "running" else None
        obs_floor_now = self.state.active_observed_host_floor(now)
        pre_reclaim_floor = (
            market.competing_min_bid
            if (market.competing_min_bid is not None and market.competing_min_bid > 0)
            else obs_floor_now
        )
        base_ref = (
            market.competing_min_bid
            or non_self_inst_min
            or (obs_floor_now if obs_floor_now > 0 else None)
            or inst.dph_base
            or self.cfg.target_bid
        )
        # Check anti-ping-pong circuit breaker using live competing_min_bid
        learned_floor = self._check_pingpong_trip(now, market.competing_min_bid or non_self_inst_min)

        if base_ref > self.cfg.reclaim_max_bid:
            self.state.ondemand_locked_until = now + self.cfg.ondemand_backoff_sec
            self.state.healthy_since_ts = None
            self._persist()
            LOG.error(
                "RECLAIM_CAP_EXCEEDED: pod #%d competing base_ref=$%.3f/hr > "
                "reclaim_max_bid=$%.2f/hr; refusing to exceed hard ceiling! Backing off %.0fs.",
                inst.instance_id,
                base_ref,
                self.cfg.reclaim_max_bid,
                self.cfg.ondemand_backoff_sec,
            )
            return False, "cap_exceeded", inst

        initial_raw = max(
            base_ref * (1.0 + self.cfg.reclaim_margin_pct) + self.cfg.reclaim_margin_abs,
            learned_floor,
        )
        bid = min(self.cfg.reclaim_max_bid, _round_cents(initial_raw))

        latest_inst = inst
        total_attempts = 1 + max(0, self.cfg.reclaim_max_retries)

        for attempt in range(1, total_attempts + 1):
            LOG.warning(
                "RECLAIM_ATTEMPT %d/%d: pod #%d base_ref=$%.3f learned_floor=$%.2f -> "
                "bidding $%.2f/hr (hard_cap=$%.2f/hr)",
                attempt,
                total_attempts,
                inst.instance_id,
                base_ref,
                learned_floor,
                bid,
                self.cfg.reclaim_max_bid,
            )

            if self.cfg.dry_run:
                LOG.info("[DRY-RUN] Would PUT bid_price=$%.2f/hr and PUT state=running", bid)
                return False, "dry_run_reclaim", latest_inst

            st_bid, res_bid = self.vast.set_bid_price(inst.instance_id, bid)
            LOG.info("PUT bid_price #%d ($%.2f): HTTP %d %s", inst.instance_id, bid, st_bid, str(res_bid)[:160])
            self.state.record_own_bid(self.clock(), bid)

            st_start, res_start = self.vast.start_instance(inst.instance_id)
            LOG.info("PUT state=running #%d: HTTP %d %s", inst.instance_id, st_start, str(res_start)[:160])

            if _is_resources_unavailable(st_start, res_start):
                refreshed = self.vast.get_instance(inst.instance_id) or latest_inst
                latest_inst = refreshed
                ref_market = self._query_market(refreshed, self.clock())
                if ref_market.on_demand_locked or not ref_market.rentable:
                    self.state.ondemand_locked_until = self.clock() + self.cfg.ondemand_backoff_sec
                    self.state.healthy_since_ts = None
                    self._persist()
                    LOG.error(
                        "ON_DEMAND_LOCKED: pod #%d start rejected with resources_unavailable "
                        "and machine_id=%s has no preemptible capacity; backing off %.0fs.",
                        inst.instance_id,
                        inst.machine_id,
                        self.cfg.ondemand_backoff_sec,
                    )
                    return False, "on_demand_locked", latest_inst
                # Otherwise escalate bid within hard cap
                ref_base = (
                    ref_market.competing_min_bid
                    or (refreshed.min_bid if refreshed.intended_status != "running" else None)
                    or base_ref
                )
                if ref_market.competing_min_bid is not None and ref_market.competing_min_bid > 0:
                    pre_reclaim_floor = max(pre_reclaim_floor, ref_market.competing_min_bid)
                next_bid = min(
                    self.cfg.reclaim_max_bid,
                    _round_cents(
                        max(
                            bid * (1.0 + self.cfg.reclaim_escalate_pct),
                            ref_base * (1.0 + self.cfg.reclaim_margin_pct),
                            bid + 0.05,
                        )
                    ),
                )
                if next_bid <= bid + 0.005 or attempt >= total_attempts:
                    self.state.ondemand_locked_until = self.clock() + self.cfg.ondemand_backoff_sec
                    self._persist()
                    LOG.error(
                        "RECLAIM_FAILED_AT_CAP: resources_unavailable at $%.2f/hr (cap $%.2f/hr).",
                        bid,
                        self.cfg.reclaim_max_bid,
                    )
                    return False, "reclaim_failed_at_cap", latest_inst
                bid = next_bid
                base_ref = ref_base
                continue

            # Poll up to reclaim_poll_sec (15s) to verify instance stays intended=running,
            # cur_state=running, and dph_base matches our reclaim bid (rejecting stale snapshots).
            deadline = self.clock() + self.cfg.reclaim_poll_sec
            won = False
            immediately_outbid = False
            first_poll = True
            while True:
                if first_poll:
                    first_poll = False
                    if not self.cfg.dry_run and self.cfg.poll_sec > 0 and self.cfg.reclaim_poll_sec > 0:
                        self.sleeper(max(4.0, self.cfg.reclaim_poll_step_sec))
                    elif self.cfg.reclaim_poll_sec > 0 and self.cfg.reclaim_poll_step_sec > 0:
                        self.sleeper(self.cfg.reclaim_poll_step_sec)
                else:
                    self.sleeper(self.cfg.reclaim_poll_step_sec)
                refreshed = self.vast.get_instance(inst.instance_id)
                if refreshed is not None:
                    latest_inst = refreshed
                    LOG.info(
                        "RECLAIM_POLL #%d: actual=%s intended=%s cur=%s dph=$%.2f min_bid=%s",
                        inst.instance_id,
                        refreshed.actual_status,
                        refreshed.intended_status,
                        refreshed.cur_state,
                        refreshed.dph_base,
                        refreshed.min_bid,
                    )
                    bid_confirmed = abs(refreshed.dph_base - bid) <= 0.03
                    state_confirmed = (
                        refreshed.intended_status == "running"
                        and refreshed.cur_state == "running"
                        and bid_confirmed
                    )
                    if state_confirmed and refreshed.is_starting_or_running():
                        won = True
                        break
                    if refreshed.intended_status == "stopped" or (
                        refreshed.cur_state == "stopped" and "outbid" in refreshed.status_msg.lower()
                    ):
                        immediately_outbid = True
                        break
                if self.clock() >= deadline:
                    # If intended_status & cur_state are running and dph_base matches our bid, accept
                    if (
                        latest_inst.intended_status == "running"
                        and latest_inst.cur_state == "running"
                        and abs(latest_inst.dph_base - bid) <= 0.03
                    ):
                        won = True
                    break

            if won:
                now_won = self.clock()
                self.state.last_reclaim_ts = now_won
                self.state.last_reclaim_bid = bid
                self.state.reclaim_count += 1
                self.state.healthy_since_ts = None
                self.state.ondemand_locked_until = 0.0
                self._persist()
                LOG.info(
                    "RECLAIM_WON: pod #%d reclaimed at $%.2f/hr (actual=%s intended=%s cur=%s dph=$%.2f)",
                    inst.instance_id,
                    bid,
                    latest_inst.actual_status,
                    latest_inst.intended_status,
                    latest_inst.cur_state,
                    latest_inst.dph_base,
                )
                # Instant post-win bid drop BEFORE Stage 3 boot (~2 min model load)
                if (
                    self.cfg.instant_lower_after_win
                    and latest_inst.intended_status == "running"
                    and latest_inst.cur_state == "running"
                    and abs(latest_inst.dph_base - bid) <= 0.02
                ):
                    active_learned = self.state.active_learned_floor(now_won)
                    floor_component = (
                        _round_cents(pre_reclaim_floor + self.cfg.floor_buffer)
                        if pre_reclaim_floor > 0
                        else 0.0
                    )
                    instant_low = min(
                        bid,
                        _round_cents(max(self.cfg.target_bid, floor_component, active_learned)),
                    )
                    if instant_low < bid - 0.005:
                        if not self.cfg.dry_run and self.cfg.poll_sec > 0 and self.cfg.reclaim_poll_sec > 0:
                            self.sleeper(3.0)
                        now_drop = self.clock()
                        try:
                            st_low, res_low = self.vast.set_bid_price(inst.instance_id, instant_low)
                        except Exception as exc:
                            LOG.warning(
                                "INSTANT_POST_WIN_LOWER_FAILED: pod #%d $%.2f -> $%.2f/hr raised %s; "
                                "continuing cleanly to Stage 3.",
                                inst.instance_id,
                                bid,
                                instant_low,
                                exc,
                            )
                        else:
                            if st_low >= 400 or (isinstance(res_low, dict) and res_low.get("success") is False):
                                LOG.warning(
                                    "INSTANT_POST_WIN_LOWER_FAILED: pod #%d $%.2f -> $%.2f/hr HTTP %d %s; "
                                    "continuing cleanly to Stage 3.",
                                    inst.instance_id,
                                    bid,
                                    instant_low,
                                    st_low,
                                    str(res_low)[:200],
                                )
                            else:
                                self.state.last_stepdown_ts = now_drop
                                self.state.last_stepdown_prev_bid = bid
                                self.state.last_stepdown_new_bid = instant_low
                                self.state.stepdown_count += 1
                                self.state.record_own_bid(now_drop, instant_low)
                                self._persist()
                                latest_inst.dph_base = instant_low
                                LOG.info(
                                    "INSTANT_POST_WIN_LOWER_APPLIED: pod #%d $%.2f -> $%.2f/hr immediately "
                                    "after winning bid (pre_reclaim_floor=$%.3f, floor_buffer=$%.2f, learned_floor=$%.2f)",
                                    inst.instance_id,
                                    bid,
                                    instant_low,
                                    pre_reclaim_floor,
                                    self.cfg.floor_buffer,
                                    active_learned,
                                )
                return True, "reclaimed", latest_inst

            # Immediately outbid -> escalate +6% within hard ceiling
            ref_min = (latest_inst.min_bid if latest_inst.intended_status != "running" else None) or base_ref
            if (
                latest_inst.intended_status == "stopped"
                and latest_inst.min_bid is not None
                and latest_inst.min_bid > 0
            ):
                pre_reclaim_floor = max(pre_reclaim_floor, latest_inst.min_bid)
            next_bid = min(
                self.cfg.reclaim_max_bid,
                _round_cents(
                    max(
                        bid * (1.0 + self.cfg.reclaim_escalate_pct),
                        ref_min * (1.0 + self.cfg.reclaim_margin_pct),
                        bid + 0.05,
                    )
                ),
            )
            if next_bid <= bid + 0.005 or attempt >= total_attempts:
                self.state.ondemand_locked_until = self.clock() + self.cfg.ondemand_backoff_sec
                self._persist()
                LOG.error(
                    "RECLAIM_EXHAUSTED: pod #%d still %s after attempt %d/%d at $%.2f/hr (cap $%.2f/hr).",
                    inst.instance_id,
                    "outbid" if immediately_outbid else latest_inst.intended_status,
                    attempt,
                    total_attempts,
                    bid,
                    self.cfg.reclaim_max_bid,
                )
                return False, "reclaim_exhausted", latest_inst

            LOG.warning(
                "RECLAIM_ESCALATING: pod #%d immediately outbid at $%.2f/hr -> escalating to $%.2f/hr",
                inst.instance_id,
                bid,
                next_bid,
            )
            bid = next_bid
            base_ref = ref_min

        return False, "reclaim_exhausted", latest_inst

    # -----------------------------------------------------------------------
    # Stage 3: Auto-Start 16/16 CUDA MPS Service + Dynamic SSH Discovery
    # -----------------------------------------------------------------------

    def _stage3_start_and_verify_service(
        self,
        inst: InstanceSnapshot,
        *,
        wait_for_boot: bool,
    ) -> tuple[bool, str]:
        latest_inst = inst
        if wait_for_boot and not latest_inst.is_running():
            boot_deadline = self.clock() + self.cfg.boot_wait_sec
            LOG.info(
                "STAGE3_WAIT_BOOT: waiting up to %.0fs for pod #%d actual_status=running...",
                self.cfg.boot_wait_sec,
                inst.instance_id,
            )
            while self.clock() < boot_deadline:
                self.sleeper(self.cfg.boot_poll_step_sec)
                refreshed = self.vast.get_instance(inst.instance_id)
                if refreshed is None:
                    continue
                latest_inst = refreshed
                if refreshed.intended_status == "stopped":
                    LOG.warning("STAGE3_ABORT_OUTBID: pod #%d stopped during boot wait.", inst.instance_id)
                    return False, "outbid_during_boot"
                if refreshed.is_running():
                    LOG.info(
                        "STAGE3_BOOTED: pod #%d actual_status=running (ip=%s ssh=%s:%s)",
                        inst.instance_id,
                        refreshed.public_ipaddr,
                        refreshed.ssh_host,
                        refreshed.ssh_port,
                    )
                    break
            if not latest_inst.is_running():
                LOG.error("STAGE3_BOOT_TIMEOUT: pod #%d did not reach running within %.0fs", inst.instance_id, self.cfg.boot_wait_sec)
                return False, "boot_timeout"

        # Refresh instance once more to ensure latest dynamic port mappings (22/tcp)
        refreshed = self.vast.get_instance(inst.instance_id)
        if refreshed is not None:
            latest_inst = refreshed

        if self.cfg.dry_run:
            LOG.info("[DRY-RUN] Would resolve SSH and kick %s", self.cfg.onstart_cmd)
            return False, "dry_run_service"

        candidates = resolve_ssh_candidates(latest_inst, self.cfg, tcp_probe=self.tcp_probe)
        if not candidates:
            LOG.error("STAGE3_NO_SSH_TARGET: pod #%d has no resolvable SSH endpoint!", inst.instance_id)
            return False, "no_ssh_target"

        remote_cmd = build_remote_kick_script(self.cfg.onstart_cmd, self.cfg.expected_backends)
        kicked = False
        used_target = ""
        for host, port, label in candidates:
            LOG.info("STAGE3_SSH_TRY: %s (%s:%d) on pod #%d", label, host, port, inst.instance_id)
            ok, output = self.ssh_runner(
                host,
                port,
                self.cfg.ssh_user,
                self.cfg.ssh_key,
                remote_cmd,
                self.cfg.ssh_timeout_sec,
            )
            if ok:
                kicked = True
                used_target = f"{label}({host}:{port})"
                LOG.info("STAGE3_SSH_OK via %s: %s", used_target, output)
                break
            LOG.warning("STAGE3_SSH_FAIL via %s(%s:%d): %s", label, host, port, output)

        if not kicked:
            LOG.error("STAGE3_SSH_ALL_FAILED: could not reach pod #%d on any SSH candidate.", inst.instance_id)
            return False, "ssh_failed"

        self.state.service_heal_count += 1
        self.state.last_service_heal_ts = self.clock()
        self._persist()

        # Wait up to service_ready_timeout_sec (240s) for VPS /proxy-stats >= expected_backends
        ready_deadline = self.clock() + self.cfg.service_ready_timeout_sec
        checks = 0
        while True:
            proxy = self.proxy_fetcher(self.cfg.proxy_stats_url, self.cfg.proxy_timeout_sec)
            if proxy.reachable and proxy.healthy_backends >= self.cfg.expected_backends:
                now_ok = self.clock()
                self.state.healthy_since_ts = now_ok
                self.state.service_unhealthy_streak = 0
                self._persist()
                LOG.info(
                    "SERVICE_RECOVERED: pod #%d healthy_backends=%d/%d (in_flight=%d) via %s",
                    inst.instance_id,
                    proxy.healthy_backends,
                    proxy.total_backends,
                    proxy.in_flight,
                    used_target,
                )
                return True, "service_ready"

            if self.clock() >= ready_deadline:
                LOG.error(
                    "STAGE3_READY_TIMEOUT: pod #%d only %d/%d healthy after %.0fs",
                    inst.instance_id,
                    proxy.healthy_backends,
                    self.cfg.expected_backends,
                    self.cfg.service_ready_timeout_sec,
                )
                return False, "service_ready_timeout"

            checks += 1
            # Every 4th check (~20s), ensure pod wasn't outbid again mid-boot
            if checks % 4 == 0:
                mid = self.vast.get_instance(inst.instance_id)
                if mid is not None and mid.is_outbid_or_stopped() and not self._is_reclaim_booting(mid, self.clock()):
                    LOG.warning("STAGE3_ABORT_OUTBID_MID_BOOT: pod #%d stopped while loading workers.", inst.instance_id)
                    return False, "outbid_during_service_boot"

            self.sleeper(self.cfg.service_ready_poll_sec)

    # -----------------------------------------------------------------------
    # Stage 4: Smart Safe Price Step-Down
    # -----------------------------------------------------------------------

    def _stage4_maybe_stepdown(
        self,
        inst: InstanceSnapshot,
        proxy: ProxySnapshot,
        now: float,
    ) -> str:
        if self.state.healthy_since_ts is None:
            self.state.healthy_since_ts = now
            self._persist()

        healthy_for = now - self.state.healthy_since_ts
        since_reclaim = (
            (now - self.state.last_reclaim_ts)
            if self.state.last_reclaim_ts is not None
            else self.cfg.stepdown_cooldown_sec + 1.0
        )
        since_stepdown = (
            (now - self.state.last_stepdown_ts)
            if self.state.last_stepdown_ts is not None
            else self.cfg.stepdown_interval_sec + 1.0
        )

        if healthy_for < self.cfg.stepdown_cooldown_sec:
            rem = int(self.cfg.stepdown_cooldown_sec - healthy_for)
            LOG.info(
                "STANDBY_COOLDOWN: pod #%d running %d/%d (in_flight=%d) bid=$%.2f/hr | "
                "stepdown cooldown %ds remaining",
                inst.instance_id,
                proxy.healthy_backends,
                proxy.total_backends,
                proxy.in_flight,
                inst.dph_base,
                rem,
            )
            return "cooldown"

        if since_reclaim < self.cfg.stepdown_cooldown_sec:
            rem = int(self.cfg.stepdown_cooldown_sec - since_reclaim)
            LOG.info(
                "STANDBY_POST_RECLAIM: pod #%d running %d/%d bid=$%.2f/hr | "
                "post-reclaim hold %ds remaining",
                inst.instance_id,
                proxy.healthy_backends,
                proxy.total_backends,
                inst.dph_base,
                rem,
            )
            return "post_reclaim_cooldown"

        if since_stepdown < self.cfg.stepdown_interval_sec:
            rem = int(self.cfg.stepdown_interval_sec - since_stepdown)
            LOG.info(
                "STANDBY_STEP_INTERVAL: pod #%d running %d/%d bid=$%.2f/hr | "
                "next stepdown check in %ds",
                inst.instance_id,
                proxy.healthy_backends,
                proxy.total_backends,
                inst.dph_base,
                rem,
            )
            return "step_interval"

        market = self._query_market(inst, now)
        learned_floor = self.state.active_learned_floor(now)
        active_obs_floor = self.state.active_observed_host_floor(now)
        if market.live_host_min_bid is not None and market.live_host_min_bid > 0:
            host_floor_bid = _round_cents(market.live_host_min_bid + self.cfg.floor_buffer)
        elif active_obs_floor > 0:
            host_floor_bid = _round_cents(active_obs_floor + self.cfg.floor_buffer)
        else:
            host_floor_bid = 0.0

        safe_low = min(
            self.cfg.reclaim_max_bid,
            _round_cents(max(self.cfg.target_bid, learned_floor, host_floor_bid)),
        )

        cur_bid = _round_cents(inst.dph_base)
        if cur_bid <= safe_low + 0.005:
            lock_rem = max(0, int(self.state.learned_floor_until - now)) if learned_floor > 0 else 0
            LOG.info(
                "STANDBY_OPTIMAL: pod #%d running %d/%d (in_flight=%d) bid=$%.2f/hr == "
                "safe_low=$%.2f/hr (target=$%.2f host_min=%s obs_floor=$%.3f host_floor_bid=$%.2f learned_floor=$%.2f[%ds])",
                inst.instance_id,
                proxy.healthy_backends,
                proxy.total_backends,
                proxy.in_flight,
                cur_bid,
                safe_low,
                self.cfg.target_bid,
                f"${market.live_host_min_bid:.3f}" if market.live_host_min_bid else "none",
                active_obs_floor,
                host_floor_bid,
                learned_floor,
                lock_rem,
            )
            return "optimal"

        if self.cfg.stepdown_step > 0:
            next_bid = _round_cents(max(safe_low, cur_bid - self.cfg.stepdown_step))
        else:
            # Immediate ONE clean step directly to safe_low = max(target_bid, learned_floor, host_floor_bid)
            next_bid = safe_low

        if self.cfg.dry_run:
            LOG.info(
                "[DRY-RUN] Would LOWER pod #%d immediately: $%.2f -> $%.2f/hr "
                "(safe_low=$%.2f, host_min=%s, obs_floor=$%.3f, host_floor_bid=$%.2f)",
                inst.instance_id,
                cur_bid,
                next_bid,
                safe_low,
                f"${market.live_host_min_bid:.3f}" if market.live_host_min_bid else "none",
                active_obs_floor,
                host_floor_bid,
            )
            return "dry_run_stepdown"

        st, res = self.vast.set_bid_price(inst.instance_id, next_bid)
        LOG.info(
            "LOWER_BID_API_RESPONSE pod #%d ($%.2f -> $%.2f): HTTP %d %s",
            inst.instance_id,
            cur_bid,
            next_bid,
            st,
            str(res)[:240],
        )
        if st >= 400 or (isinstance(res, dict) and res.get("success") is False):
            # If Vast rejected lowering below a hard host/competing floor, lock fallback floor cleanly
            inst_min_below = inst.min_bid if (inst.min_bid is not None and inst.min_bid < cur_bid) else 0.0
            fallback_base = max(market.live_host_min_bid or 0.0, inst_min_below, active_obs_floor)
            if fallback_base > 0 and fallback_base < cur_bid:
                fallback_bid = min(
                    self.cfg.reclaim_max_bid,
                    _round_cents(
                        max(
                            self.cfg.target_bid,
                            fallback_base + self.cfg.pingpong_buffer,
                            next_bid + self.cfg.pingpong_buffer,
                        )
                    ),
                )
                if fallback_bid < cur_bid - 0.005:
                    LOG.warning(
                        "LOWER_BID_REJECTED_FALLBACK: pod #%d $%.2f rejected; trying fallback $%.2f/hr (floor=$%.3f)",
                        inst.instance_id,
                        next_bid,
                        fallback_bid,
                        fallback_base,
                    )
                    st2, res2 = self.vast.set_bid_price(inst.instance_id, fallback_bid)
                    LOG.info(
                        "LOWER_BID_FALLBACK_RESPONSE pod #%d ($%.2f -> $%.2f): HTTP %d %s",
                        inst.instance_id,
                        cur_bid,
                        fallback_bid,
                        st2,
                        str(res2)[:240],
                    )
                    if st2 < 400 and not (isinstance(res2, dict) and res2.get("success") is False):
                        self.state.learned_floor = fallback_bid
                        self.state.learned_floor_until = now + self.cfg.pingpong_lock_sec
                        self.state.last_stepdown_ts = now
                        self.state.last_stepdown_prev_bid = cur_bid
                        self.state.last_stepdown_new_bid = fallback_bid
                        self.state.stepdown_count += 1
                        self.state.record_own_bid(now, fallback_bid)
                        self._persist()
                        return "stepdown_fallback"
            return "stepdown_failed"

        self.state.last_stepdown_ts = now
        self.state.last_stepdown_prev_bid = cur_bid
        self.state.last_stepdown_new_bid = next_bid
        self.state.stepdown_count += 1
        self.state.record_own_bid(now, next_bid)
        self._persist()
        LOG.info(
            "LOWER_BID_APPLIED: pod #%d $%.2f -> $%.2f/hr immediately (safe_low=$%.2f, "
            "host_min=%s, obs_floor=$%.3f, host_floor_bid=$%.2f, learned_floor=$%.2f, healthy=%d/%d)",
            inst.instance_id,
            cur_bid,
            next_bid,
            safe_low,
            f"${market.live_host_min_bid:.3f}" if market.live_host_min_bid else "none",
            active_obs_floor,
            host_floor_bid,
            learned_floor,
            proxy.healthy_backends,
            proxy.total_backends,
        )
        return "stepdown"

    # -----------------------------------------------------------------------
    # Stage 1: Single Poll Cycle
    # -----------------------------------------------------------------------

    def run_once(self) -> str:
        now = self.clock()
        self._maybe_log_credit(now)

        inst = self.vast.get_instance(self.cfg.instance_id)
        if inst is None:
            LOG.error("INSTANCE_NOT_FOUND: pod #%d missing from /api/v1/instances/!", self.cfg.instance_id)
            return "instance_not_found"

        proxy = self.proxy_fetcher(self.cfg.proxy_stats_url, self.cfg.proxy_timeout_sec)

        # Stage 1a-pre: Recent reclaim container restart/boot grace window (90s)
        # Prevents false OUTBID_DETECTED & self-shadow escalation when actual=exited
        # transiently while intended=running and cur_state is still active.
        if self._is_reclaim_booting(inst, now):
            LOG.info(
                "RECLAIM_BOOTING: pod #%d actual=%s intended=%s cur=%s dph=$%.2f "
                "(%.0fs since reclaim; waiting for container boot without re-bidding)",
                inst.instance_id,
                inst.actual_status,
                inst.intended_status,
                inst.cur_state,
                inst.dph_base,
                now - (self.state.last_reclaim_ts or now),
            )
            self.state.healthy_since_ts = None
            return "reclaim_booting"

        # Stage 1a: Outbid / stopped detection -> Stage 2 + Stage 3
        if inst.is_outbid_or_stopped():
            LOG.warning(
                "OUTBID_DETECTED: pod #%d actual=%s intended=%s cur=%s dph=$%.2f "
                "min_bid=%s proxy=%d/%d msg=%s",
                inst.instance_id,
                inst.actual_status,
                inst.intended_status,
                inst.cur_state,
                inst.dph_base,
                inst.min_bid,
                proxy.healthy_backends,
                proxy.total_backends,
                inst.status_msg[:100],
            )
            self.state.healthy_since_ts = None
            self.state.service_unhealthy_streak = 0
            won, reason, updated_inst = self._stage2_reclaim(inst)
            if not won:
                return reason
            ok_svc, svc_reason = self._stage3_start_and_verify_service(updated_inst, wait_for_boot=True)
            return "reclaimed_and_ready" if ok_svc else f"reclaimed_{svc_reason}"

        # Stage 1b: Transitioning (loading/creating/starting) -> wait peacefully
        if not inst.is_running():
            LOG.info(
                "TRANSITION: pod #%d actual=%s intended=%s cur=%s dph=$%.2f/hr",
                inst.instance_id,
                inst.actual_status,
                inst.intended_status,
                inst.cur_state,
                inst.dph_base,
            )
            self.state.healthy_since_ts = None
            return "transition"

        # Instance IS running -> clear any stale on-demand backoff
        if self.state.ondemand_locked_until > 0:
            self.state.ondemand_locked_until = 0.0
            self._persist()

        # Stage 1c: Running, check proxy backend health (16/16 expected)
        if not proxy.reachable or proxy.healthy_backends < self.cfg.expected_backends:
            self.state.healthy_since_ts = None
            self.state.service_unhealthy_streak += 1
            self._persist()
            LOG.warning(
                "SERVICE_DEGRADED: pod #%d running (bid=$%.2f/hr) but proxy healthy=%d/%d "
                "(reachable=%s, streak=%d/%d, err=%s)",
                inst.instance_id,
                inst.dph_base,
                proxy.healthy_backends,
                self.cfg.expected_backends,
                proxy.reachable,
                self.state.service_unhealthy_streak,
                self.cfg.service_fail_threshold,
                proxy.error[:80],
            )
            if self.state.service_unhealthy_streak >= self.cfg.service_fail_threshold:
                since_heal = (
                    (now - self.state.last_service_heal_ts)
                    if self.state.last_service_heal_ts is not None
                    else self.cfg.service_heal_cooldown_sec + 1.0
                )
                if since_heal >= self.cfg.service_heal_cooldown_sec:
                    LOG.warning(
                        "SERVICE_HEAL_TRIGGERED: pod #%d running with %d/%d healthy for %d consecutive polls.",
                        inst.instance_id,
                        proxy.healthy_backends,
                        self.cfg.expected_backends,
                        self.state.service_unhealthy_streak,
                    )
                    ok_svc, svc_reason = self._stage3_start_and_verify_service(inst, wait_for_boot=False)
                    return "service_healed" if ok_svc else f"service_heal_{svc_reason}"
                LOG.info(
                    "SERVICE_HEAL_COOLDOWN: waiting %ds before next SSH heal attempt.",
                    int(self.cfg.service_heal_cooldown_sec - since_heal),
                )
                return "service_heal_cooldown"
            return "service_degraded"

        # Healthy 16/16! Reset unhealthy streak and run Stage 4 step-down logic
        if self.state.service_unhealthy_streak != 0:
            self.state.service_unhealthy_streak = 0
            self._persist()
        return self._stage4_maybe_stepdown(inst, proxy, now)


# ---------------------------------------------------------------------------
# Built-in Comprehensive Self-Test Suite (--self-test)
# ---------------------------------------------------------------------------


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def sleep(self, sec: float) -> None:
        self.t += sec


class _MockVastClient(VastClient):
    def __init__(self) -> None:
        super().__init__(api_key="test-dummy-key")
        self.inst: InstanceSnapshot | None = None
        self.bundles: list[dict[str, Any]] = []
        self.credit: float = 75.0
        self.bid_calls: list[float] = []
        self.start_calls: int = 0
        self.start_response: tuple[int, Any] = (200, {"success": True})
        self.on_start: Callable[[_MockVastClient], None] | None = None
        self.on_get_instance: Callable[[_MockVastClient], None] | None = None

    def get_instance(self, instance_id: int) -> InstanceSnapshot | None:
        if self.on_get_instance is not None:
            self.on_get_instance(self)
        return self.inst

    def get_machine_bundles(self, machine_id: int) -> list[dict[str, Any]]:
        return list(self.bundles)

    def set_bid_price(self, instance_id: int, price: float) -> tuple[int, Any]:
        p = _round_cents(price)
        self.bid_calls.append(p)
        if self.inst is not None:
            self.inst.dph_base = p
            self.inst.dph_total = round(p + 0.106, 3)
        return 200, {"success": True}

    def start_instance(self, instance_id: int) -> tuple[int, Any]:
        self.start_calls += 1
        if self.on_start is not None:
            self.on_start(self)
        return self.start_response

    def get_credit(self) -> float | None:
        return self.credit


def _make_inst(**overrides: Any) -> InstanceSnapshot:
    base = dict(
        instance_id=10000001,
        machine_id=100001,
        num_gpus=8,
        actual_status="running",
        intended_status="running",
        cur_state="running",
        status_msg="success, running",
        dph_base=4.35,
        dph_total=4.456,
        min_bid=4.57,
        is_bid=True,
        rentable=True,
        public_ipaddr="198.51.100.58",
        ports={"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "45022"}]},
        ssh_host="ssh.example.vast.ai",
        ssh_port=16022,
    )
    base.update(overrides)
    return InstanceSnapshot(**base)


def run_self_tests() -> int:
    print("Running vast_outbid_reclaimer --self-test suite...")
    tmpdir = tempfile.mkdtemp(prefix="vast_reclaimer_test_")

    # 1. Normal standby (running, 16/16 healthy, at target_bid -> optimal)
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(dph_base=4.35, min_bid=4.57)
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.57, "rented": True, "rentable": True}]
    cfg = ReclaimerConfig(instance_id=10000001, state_file=os.path.join(tmpdir, "t1.json"))
    st = ReclaimerState(healthy_since_ts=clk.now() - 500)
    rec = OutbidReclaimer(
        cfg,
        vast,
        st,
        proxy_fetcher=lambda u, t: ProxySnapshot(True, 16, 16, 42),
        clock=clk.now,
        sleeper=clk.sleep,
    )
    res = rec.run_once()
    assert res == "optimal", f"T1 expected optimal, got {res}"
    assert not vast.bid_calls, "T1 should not mutate bid"
    print("  [PASS] 1. Normal standby at target floor")

    # 2. Outbid -> escalate (+6%) -> reclaim -> dynamic SSH port (new port 51234!) -> 16/16 ready
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(
        actual_status="exited",
        intended_status="stopped",
        cur_state="stopped",
        status_msg="Outbid by higher bidder",
        dph_base=4.42,
        min_bid=4.907,
        ports={"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "51234"}]},
    )
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.907, "rented": True, "rentable": True}]
    # First start attempt gets outbid (competing hidden bid 5.45), second attempt wins!
    def _on_start_escalate(v: _MockVastClient) -> None:
        assert v.inst is not None
        if v.start_calls == 1:
            v.inst.intended_status = "stopped"
            v.inst.actual_status = "exited"
            v.inst.min_bid = 5.45
            v.inst.status_msg = "Outbid immediately"
        else:
            v.inst.intended_status = "running"
            v.inst.cur_state = "running"
            v.inst.actual_status = "loading"
            v.inst.status_msg = "loading container"
            v.inst.ports = {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "51234"}]}

    get_count = {"n": 0}
    def _on_get_boot(v: _MockVastClient) -> None:
        assert v.inst is not None
        if v.start_calls >= 2 and v.inst.actual_status == "loading":
            get_count["n"] += 1
            if get_count["n"] >= 2:
                v.inst.actual_status = "running"

    vast.on_start = _on_start_escalate
    vast.on_get_instance = _on_get_boot
    ssh_calls: list[tuple[str, int]] = []
    proxy_polls = {"n": 0}

    def _mock_ssh(host: str, port: int, user: str, key: str, cmd: str, timeout: float) -> tuple[bool, str]:
        ssh_calls.append((host, port))
        return True, "ONSTART_LAUNCHED pid=999"

    def _mock_proxy_boot(url: str, timeout: float) -> ProxySnapshot:
        proxy_polls["n"] += 1
        # Initial Stage 1 poll = 0/16, then 8/16, then 16/16!
        if proxy_polls["n"] <= 1:
            return ProxySnapshot(True, 0, 16, 0)
        if proxy_polls["n"] == 2:
            return ProxySnapshot(True, 8, 16, 10)
        return ProxySnapshot(True, 16, 16, 55)

    cfg2 = ReclaimerConfig(
        instance_id=10000001,
        instant_lower_after_win=False,
        state_file=os.path.join(tmpdir, "t2.json"),
    )
    st2 = ReclaimerState()
    rec2 = OutbidReclaimer(
        cfg2,
        vast,
        st2,
        proxy_fetcher=_mock_proxy_boot,
        ssh_runner=_mock_ssh,
        tcp_probe=lambda h, p, t: False,  # FRP not up yet -> must use dynamic direct port 51234!
        clock=clk.now,
        sleeper=clk.sleep,
    )
    res2 = rec2.run_once()
    assert res2 == "reclaimed_and_ready", f"T2 expected reclaimed_and_ready, got {res2}"
    assert len(vast.bid_calls) == 2, f"T2 expected 2 bid attempts, got {vast.bid_calls}"
    assert vast.bid_calls[0] == 5.30, f"T2 bid1 expected 5.30 (4.907*1.06+0.10), got {vast.bid_calls[0]}"
    assert vast.bid_calls[1] == 5.78, f"T2 bid2 expected 5.78 (5.45*1.06), got {vast.bid_calls[1]}"
    assert ssh_calls == [("198.51.100.58", 51234)], f"T2 expected dynamic port 51234, got {ssh_calls}"
    assert st2.reclaim_count == 1 and st2.healthy_since_ts is not None
    print("  [PASS] 2. Outbid -> escalate +6% -> reclaim -> dynamic SSH port -> 16/16 ready")

    # 3. Hard --reclaim-max-bid cap ($7.50) NEVER exceeded
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(actual_status="exited", intended_status="stopped", min_bid=8.10)
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 8.10, "rented": True, "rentable": True}]
    cfg3 = ReclaimerConfig(instance_id=10000001, reclaim_max_bid=7.50, state_file=os.path.join(tmpdir, "t3.json"))
    st3 = ReclaimerState()
    rec3 = OutbidReclaimer(cfg3, vast, st3, proxy_fetcher=lambda u, t: ProxySnapshot(True, 0, 16, 0), clock=clk.now, sleeper=clk.sleep)
    res3 = rec3.run_once()
    assert res3 == "cap_exceeded", f"T3 expected cap_exceeded, got {res3}"
    assert not vast.bid_calls, "T3 must never bid above hard cap"
    # Also test clamping when competing min_bid=7.30 (7.30 * 1.06 + 0.10 = 7.84 -> clamped to 7.50!)
    vast.inst = _make_inst(actual_status="exited", intended_status="stopped", min_bid=7.30)
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 7.30, "rented": True, "rentable": True}]
    vast.on_start = (
        lambda v: setattr(v.inst, "intended_status", "running")
        or setattr(v.inst, "cur_state", "running")
        or setattr(v.inst, "actual_status", "running")
    )
    st3b = ReclaimerState()
    rec3b = OutbidReclaimer(
        cfg3,
        vast,
        st3b,
        proxy_fetcher=lambda u, t: ProxySnapshot(True, 16, 16, 5),
        ssh_runner=lambda *a: (True, "WORKERS_ALREADY_UP"),
        tcp_probe=lambda h, p, t: True,
        clock=clk.now,
        sleeper=clk.sleep,
    )
    res3b = rec3b.run_once()
    assert res3b == "reclaimed_and_ready" and vast.bid_calls == [7.50, 7.32], (
        f"T3b clamp + instant lower failed: {res3b}, {vast.bid_calls}"
    )
    print("  [PASS] 3. Hard --reclaim-max-bid ($7.50) strictly enforced & clamped")

    # 4. Immediate ONE-STEP drop after 15s cooldown ($5.55 -> $4.35 in one clean step!)
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(dph_base=5.55, dph_total=5.656, min_bid=5.83)
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 5.83, "rented": True, "rentable": True}]
    cfg4 = ReclaimerConfig(instance_id=10000001, target_bid=4.35, state_file=os.path.join(tmpdir, "t4.json"))
    st4 = ReclaimerState(healthy_since_ts=clk.now())
    rec4 = OutbidReclaimer(cfg4, vast, st4, proxy_fetcher=lambda u, t: ProxySnapshot(True, 16, 16, 20), clock=clk.now, sleeper=clk.sleep)
    # Before 15s cooldown -> must hold!
    assert rec4.run_once() == "cooldown"
    assert not vast.bid_calls
    clk.sleep(16)
    assert rec4.run_once() == "stepdown"
    assert vast.bid_calls == [4.35], f"T4 expected immediate one-step drop to [4.35], got {vast.bid_calls}"
    print("  [PASS] 4. Immediate 15s drop ($5.55 -> $4.35 in one clean step)")

    # 5. Smart Anti-Ping-Pong Floor: immediate drop to $4.35 gets outbid by parked $4.91 competitor ->
    #    reclaims at $5.30 (4.91*1.06+0.10), instantly drops to $4.96 (competing+$0.05) before boot,
    #    locks $4.96 for 10m (600s), holds $4.93 while floor=4.91, then drops to $4.35 when floor clears!
    clk.sleep(25)  # outbid 25s after lowering to $4.35 (inside 180s pingpong window!)
    vast.inst.actual_status = "exited"
    vast.inst.intended_status = "stopped"
    vast.inst.cur_state = "stopped"
    vast.inst.min_bid = 4.91
    vast.bundles[0]["min_bid"] = 4.91
    vast.on_start = (
        lambda v: setattr(v.inst, "intended_status", "running")
        or setattr(v.inst, "cur_state", "running")
        or setattr(v.inst, "actual_status", "running")
    )
    rec4.ssh_runner = lambda *a: (True, "ONSTART_LAUNCHED")
    rec4.tcp_probe = lambda h, p, t: True
    res5 = rec4.run_once()
    assert res5 == "reclaimed_and_ready", f"T5 expected reclaimed_and_ready, got {res5}"
    # Reclaim bid = round(4.91 * 1.06 + 0.10, 2) = 5.30; learned_floor = round(4.91 + 0.05, 2) = 4.96!
    # With instant_lower_after_win=True (default), drops immediately from $5.30 -> $4.96 right after win!
    assert st4.pingpong_trips == 1
    assert st4.learned_floor == 4.96, f"T5 expected learned_floor 4.96 (4.91+0.05), got {st4.learned_floor}"
    assert vast.bid_calls[-2:] == [5.30, 4.96], f"T5 expected [5.30, 4.96], got {vast.bid_calls}"
    # Inside 600s (10 min) lock -> holds $4.96 without triggering another kick!
    clk.sleep(300)
    res5_hold = rec4.run_once()
    assert res5_hold == "optimal", f"T5 expected optimal under 10m lock, got {res5_hold}"
    # After 600s (10 min) lock expires while floor is STILL $4.91 -> drops only to $4.93 (NOT $4.35!)
    clk.sleep(320)
    res5_floor = rec4.run_once()
    assert res5_floor == "stepdown" and vast.bid_calls[-1] == 4.93, (
        f"T5 post-10m lock should respect live floor 4.91 -> 4.93, got {res5_floor}, {vast.bid_calls[-1]}"
    )
    # Once host/competitor floor clears down to $4.25 -> immediately drops to $4.35 target_bid!
    clk.sleep(20)
    vast.inst.min_bid = 4.25
    vast.bundles[0]["min_bid"] = 4.25
    res5_reprobe = rec4.run_once()
    assert res5_reprobe == "stepdown" and vast.bid_calls[-1] == 4.35, (
        f"T5 floor-cleared drop failed: {res5_reprobe}, {vast.bid_calls[-1]}"
    )
    # Verify persistent state round-trip
    reloaded = load_state(cfg4.state_file)
    assert reloaded.pingpong_trips == 1 and reloaded.last_stepdown_new_bid == 4.35
    assert abs(reloaded.observed_host_floor - 4.25) < 1e-4
    print("  [PASS] 5. Anti-ping-pong floor: reclaim $5.30 -> instant $4.96 -> 10m lock -> floor $4.93 -> $4.35")

    # 6. On-Demand Lock Detection (rentable=False + no rentable offers -> clean backoff, zero PUT spam)
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(actual_status="exited", intended_status="stopped", rentable=False, min_bid=13.76)
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 13.76, "rented": True, "rentable": False}]
    cfg6 = ReclaimerConfig(instance_id=10000001, state_file=os.path.join(tmpdir, "t6.json"))
    st6 = ReclaimerState()
    rec6 = OutbidReclaimer(cfg6, vast, st6, proxy_fetcher=lambda u, t: ProxySnapshot(True, 0, 16, 0), clock=clk.now, sleeper=clk.sleep)
    assert rec6.run_once() == "on_demand_locked"
    assert not vast.bid_calls and vast.start_calls == 0
    assert rec6.run_once() == "ondemand_backoff"  # Immediate second poll backs off without API spam
    print("  [PASS] 6. On-Demand lock detection & clean backoff (zero API spam)")

    # 7. Service-Only Heal (pod running, healthy_backends < 16 for 3 consecutive polls -> SSH kick)
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(actual_status="running", intended_status="running", dph_base=5.55)
    heal_ssh: list[tuple[str, int]] = []
    heal_stage = {"healed": False}

    def _heal_proxy(url: str, timeout: float) -> ProxySnapshot:
        return ProxySnapshot(True, 16 if heal_stage["healed"] else 8, 16, 10)

    def _heal_ssh(host: str, port: int, user: str, key: str, cmd: str, timeout: float) -> tuple[bool, str]:
        heal_ssh.append((host, port))
        heal_stage["healed"] = True
        return True, "ONSTART_LAUNCHED pid=777"

    cfg7 = ReclaimerConfig(instance_id=10000001, state_file=os.path.join(tmpdir, "t7.json"))
    st7 = ReclaimerState()
    rec7 = OutbidReclaimer(
        cfg7,
        vast,
        st7,
        proxy_fetcher=_heal_proxy,
        ssh_runner=_heal_ssh,
        tcp_probe=lambda h, p, t: True,  # FRP SSH available on 127.0.0.1:30025
        clock=clk.now,
        sleeper=clk.sleep,
    )
    assert rec7.run_once() == "service_degraded"  # streak 1/3
    assert rec7.run_once() == "service_degraded"  # streak 2/3
    assert not heal_ssh
    assert rec7.run_once() == "service_healed"    # streak 3/3 -> SSH heal + 16/16 verified!
    assert heal_ssh == [("127.0.0.1", 30025)]
    assert st7.service_heal_count == 1 and st7.service_unhealthy_streak == 0
    print("  [PASS] 7. Service-only heal after 3 consecutive degraded polls (FRP SSH -> 16/16)")

    # 8. Vast API rejects bid below hard floor -> clean fallback to floor + $0.05 + lock
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(dph_base=5.55, dph_total=5.656, min_bid=4.91)
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.91, "rented": True, "rentable": True}]
    orig_set_bid = vast.set_bid_price

    def _reject_below_495(inst_id: int, price: float) -> tuple[int, Any]:
        if price < 4.95:
            return 400, {"success": False, "error": "invalid_args", "msg": "bid below min_bid 4.95"}
        return orig_set_bid(inst_id, price)

    vast.set_bid_price = _reject_below_495  # type: ignore[method-assign]
    cfg8 = ReclaimerConfig(instance_id=10000001, target_bid=4.35, state_file=os.path.join(tmpdir, "t8.json"))
    st8 = ReclaimerState(healthy_since_ts=clk.now() - 20)
    rec8 = OutbidReclaimer(cfg8, vast, st8, proxy_fetcher=lambda u, t: ProxySnapshot(True, 16, 16, 15), clock=clk.now, sleeper=clk.sleep)
    res8 = rec8.run_once()
    assert res8 == "stepdown_fallback", f"T8 expected stepdown_fallback, got {res8}"
    assert vast.bid_calls == [4.98] and st8.learned_floor == 4.98, f"T8 fallback mismatch: {vast.bid_calls}, {st8.learned_floor}"
    print("  [PASS] 8. Vast API floor rejection -> clean fallback to $4.98 + 10m lock")

    # 9. Instant post-win price drop ($5.30 win -> immediate $4.93 drop BEFORE Stage 3 boot finishes!)
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(
        actual_status="exited",
        intended_status="stopped",
        cur_state="stopped",
        status_msg="Outbid by host floor",
        dph_base=4.35,
        min_bid=4.907,
    )
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.907, "rented": True, "rentable": True}]

    def _on_start_t9(v: _MockVastClient) -> None:
        assert v.inst is not None
        v.inst.intended_status = "running"
        v.inst.cur_state = "running"
        v.inst.actual_status = "loading"
        v.inst.status_msg = "loading container"

    t9_gets = {"n": 0}
    def _on_get_t9(v: _MockVastClient) -> None:
        assert v.inst is not None
        if v.start_calls >= 1 and v.inst.actual_status == "loading":
            t9_gets["n"] += 1
            if t9_gets["n"] >= 2:
                v.inst.actual_status = "running"

    vast.on_start = _on_start_t9
    vast.on_get_instance = _on_get_t9
    bids_seen_at_ssh: list[float] = []

    def _ssh_t9(host: str, port: int, user: str, key: str, cmd: str, timeout: float) -> tuple[bool, str]:
        bids_seen_at_ssh.extend(vast.bid_calls)
        return True, "ONSTART_LAUNCHED pid=1234"

    cfg9 = ReclaimerConfig(
        instance_id=10000001,
        target_bid=4.35,
        floor_buffer=0.02,
        instant_lower_after_win=True,
        state_file=os.path.join(tmpdir, "t9.json"),
    )
    st9 = ReclaimerState()
    rec9 = OutbidReclaimer(
        cfg9,
        vast,
        st9,
        proxy_fetcher=lambda u, t: ProxySnapshot(True, 16, 16, 10),
        ssh_runner=_ssh_t9,
        tcp_probe=lambda h, p, t: True,
        clock=clk.now,
        sleeper=clk.sleep,
    )
    res9 = rec9.run_once()
    assert res9 == "reclaimed_and_ready", f"T9 expected reclaimed_and_ready, got {res9}"
    # Both 5.30 (win) and 4.93 (instant lower) MUST have occurred BEFORE Stage 3 SSH ran!
    assert bids_seen_at_ssh == [5.30, 4.93], f"T9 instant lower did not run before Stage 3: {bids_seen_at_ssh}"
    assert vast.bid_calls == [5.30, 4.93], f"T9 unexpected bid_calls: {vast.bid_calls}"
    assert st9.stepdown_count == 1 and st9.last_stepdown_prev_bid == 5.30 and st9.last_stepdown_new_bid == 4.93
    assert abs(st9.observed_host_floor - 4.907) < 1e-4

    # 9b. If instant post-win set_bid_price returns HTTP 400, reclaim still succeeds cleanly into Stage 3
    clk9b = _FakeClock()
    vast9b = _MockVastClient()
    vast9b.inst = _make_inst(actual_status="exited", intended_status="stopped", cur_state="stopped", dph_base=4.35, min_bid=4.907)
    vast9b.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.907, "rented": True, "rentable": True}]
    vast9b.on_start = lambda v: (
        setattr(v.inst, "intended_status", "running")
        or setattr(v.inst, "cur_state", "running")
        or setattr(v.inst, "actual_status", "running")
    )
    orig_bid_9b = vast9b.set_bid_price

    def _fail_instant_low(inst_id: int, price: float) -> tuple[int, Any]:
        if price < 5.00:
            return 400, {"success": False, "msg": "rate limited"}
        return orig_bid_9b(inst_id, price)

    vast9b.set_bid_price = _fail_instant_low  # type: ignore[method-assign]
    st9b = ReclaimerState()
    rec9b = OutbidReclaimer(
        cfg9,
        vast9b,
        st9b,
        proxy_fetcher=lambda u, t: ProxySnapshot(True, 16, 16, 10),
        ssh_runner=lambda *a: (True, "WORKERS_ALREADY_UP"),
        tcp_probe=lambda h, p, t: True,
        clock=clk9b.now,
        sleeper=clk9b.sleep,
    )
    res9b = rec9b.run_once()
    assert res9b == "reclaimed_and_ready" and vast9b.bid_calls == [5.30] and st9b.stepdown_count == 0
    print("  [PASS] 9. Instant post-win lower ($5.30 -> $4.93 BEFORE Stage 3 boot; clean HTTP 400 handling)")

    # 10. Stage 4 refuses to dive below live_host_min_bid ($4.907) after learned_floor expires,
    #     holds $4.93 even when Vast self-masks min_bid, AND drops to $4.35 when floor drops to $4.25!
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(dph_base=4.96, dph_total=5.066, min_bid=4.907)
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.907, "rented": True, "rentable": True}]
    cfg10 = ReclaimerConfig(
        instance_id=10000001,
        target_bid=4.35,
        floor_buffer=0.02,
        state_file=os.path.join(tmpdir, "t10.json"),
    )
    st10 = ReclaimerState(
        healthy_since_ts=clk.now() - 700,
        learned_floor=4.96,
        learned_floor_until=clk.now() - 10,  # 10m ping-pong lock just expired!
    )
    rec10 = OutbidReclaimer(
        cfg10,
        vast,
        st10,
        proxy_fetcher=lambda u, t: ProxySnapshot(True, 16, 16, 30),
        clock=clk.now,
        sleeper=clk.sleep,
    )
    res10a = rec10.run_once()
    assert res10a == "stepdown" and vast.bid_calls == [4.93], (
        f"T10a must step down to $4.93 (NOT $4.35!), got {res10a}, {vast.bid_calls}"
    )
    assert abs(st10.observed_host_floor - 4.907) < 1e-4
    # Next poll: still at $4.93 -> optimal
    clk.sleep(20)
    assert rec10.run_once() == "optimal"
    # Now Vast self-masks min_bid as our own shadow (5.18 = 4.93*1.05+0.005) -> must STILL hold $4.93!
    clk.sleep(20)
    vast.inst.min_bid = 5.18
    vast.bundles[0]["min_bid"] = 5.18
    res10b = rec10.run_once()
    assert res10b == "optimal" and vast.bid_calls == [4.93], (
        f"T10b must hold $4.93 via observed_host_floor when Vast self-masks, got {res10b}, {vast.bid_calls}"
    )
    # Now host drops reserve floor from $4.907 -> $4.25 -> must IMMEDIATELY follow down to $4.35!
    clk.sleep(20)
    vast.inst.min_bid = 4.25
    vast.bundles[0]["min_bid"] = 4.25
    res10c = rec10.run_once()
    assert res10c == "stepdown" and vast.bid_calls == [4.93, 4.35], (
        f"T10c must drop to $4.35 when live_host_min_bid drops to $4.25, got {res10c}, {vast.bid_calls}"
    )
    assert abs(st10.observed_host_floor - 4.25) < 1e-4
    print("  [PASS] 10. Stage 4 holds $4.93 over live/observed $4.907 floor, drops to $4.35 when floor -> $4.25")

    # 11. Transient container restart (actual=exited, intended=running, cur=running within 90s of reclaim)
    #     must NOT trigger false OUTBID_DETECTED or self-shadow escalation ($5.30 -> $6.00);
    #     genuine eviction (intended=stopped or cur=stopped) DOES trigger immediate reclaim;
    #     stale pre-bid snapshot in RECLAIM_POLL cannot falsely pass!
    clk = _FakeClock()
    vast = _MockVastClient()
    vast.inst = _make_inst(
        actual_status="exited",
        intended_status="running",
        cur_state="running",
        status_msg="container restarting",
        dph_base=5.30,
        dph_total=5.406,
        min_bid=5.57,
    )
    vast.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 5.57, "rented": True, "rentable": True}]
    cfg11 = ReclaimerConfig(instance_id=10000001, state_file=os.path.join(tmpdir, "t11.json"))
    st11 = ReclaimerState(
        last_reclaim_ts=clk.now() - 23.0,
        last_reclaim_bid=5.30,
        recent_own_bids=[[clk.now() - 23.0, 5.30]],
    )
    rec11 = OutbidReclaimer(
        cfg11,
        vast,
        st11,
        proxy_fetcher=lambda u, t: ProxySnapshot(True, 0, 16, 0),
        clock=clk.now,
        sleeper=clk.sleep,
    )
    res11a = rec11.run_once()
    assert res11a == "reclaim_booting", f"T11a expected reclaim_booting, got {res11a}"
    assert not vast.bid_calls and vast.start_calls == 0, (
        f"T11a must not re-bid during transient restart! bids={vast.bid_calls} starts={vast.start_calls}"
    )

    # 11b. Real eviction (intended=stopped, cur=stopped) 23s after reclaim MUST trigger reclaim immediately,
    #      AND RECLAIM_POLL must reject a stale pre-bid snapshot (dph_base=4.35 != 5.30)!
    vast11b = _MockVastClient()
    vast11b.inst = _make_inst(
        actual_status="exited",
        intended_status="stopped",
        cur_state="stopped",
        status_msg="Outbid",
        dph_base=4.35,
        min_bid=4.907,
    )
    vast11b.bundles = [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.907, "rented": True, "rentable": True}]
    poll_stage = {"n": 0}
    orig_bid_11b = vast11b.set_bid_price

    def _delayed_bid_apply(inst_id: int, price: float) -> tuple[int, Any]:
        # Simulate Vast API lag: bid_calls records 5.30, but first get_instance still returns stale dph=4.35!
        p = _round_cents(price)
        if p == 5.30:
            vast11b.bid_calls.append(p)
            return 200, {"success": True}
        return orig_bid_11b(inst_id, price)

    def _on_get_11b(v: _MockVastClient) -> None:
        assert v.inst is not None
        if v.start_calls >= 1:
            poll_stage["n"] += 1
            if poll_stage["n"] == 1:
                # Stale pre-bid snapshot! actual=running, intended=running, cur=running, BUT old dph_base=4.35!
                v.inst.actual_status = "running"
                v.inst.intended_status = "running"
                v.inst.cur_state = "running"
                v.inst.dph_base = 4.35
            else:
                # Real updated snapshot matching bid 5.30!
                v.inst.actual_status = "running"
                v.inst.intended_status = "running"
                v.inst.cur_state = "running"
                v.inst.dph_base = 5.30

    vast11b.set_bid_price = _delayed_bid_apply  # type: ignore[method-assign]
    vast11b.on_get_instance = _on_get_11b
    st11b = ReclaimerState(last_reclaim_ts=clk.now() - 23.0)
    rec11b = OutbidReclaimer(
        cfg11,
        vast11b,
        st11b,
        proxy_fetcher=lambda u, t: ProxySnapshot(True, 16, 16, 10),
        ssh_runner=lambda *a: (True, "WORKERS_ALREADY_UP"),
        tcp_probe=lambda h, p, t: True,
        clock=clk.now,
        sleeper=clk.sleep,
    )
    res11b = rec11b.run_once()
    assert res11b == "reclaimed_and_ready", f"T11b expected reclaimed_and_ready, got {res11b}"
    assert poll_stage["n"] >= 2, f"T11b stale pre-bid snapshot falsely passed RECLAIM_POLL! polls={poll_stage['n']}"
    assert vast11b.bid_calls == [5.30, 4.93], f"T11b unexpected bids: {vast11b.bid_calls}"
    print("  [PASS] 11. Transient restart -> RECLAIM_BOOTING (no false outbid); real eviction + stale poll rejection verified")

    # 12. analyze_market() self-shadow filtering when intended=running vs genuine outbid when intended=stopped
    #     + backward-compatible state load + CLI flags (--instant-lower-after-win / --no-instant-lower-after-win / --floor-buffer)
    now12 = clk.now()
    st12 = ReclaimerState(recent_own_bids=[[now12 - 15.0, 5.30], [now12 - 5.0, 4.93]])
    # 12a: Transient restart with intended=running -> own 5.30 shadow (5.57) MUST be filtered!
    inst12a = _make_inst(actual_status="exited", intended_status="running", cur_state="running", dph_base=5.30, min_bid=5.57)
    mkt12a = analyze_market(
        inst12a,
        [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 5.57, "rented": True, "rentable": True}],
        st12,
        now12,
    )
    assert mkt12a.competing_min_bid is None and mkt12a.live_host_min_bid is None, (
        f"T12a failed to filter own 5.57 shadow when intended=running: {mkt12a}"
    )
    # 12b: Running at $4.93 with host floor $4.907 -> $4.907 MUST NOT be mistaken for $4.93 shadow!
    inst12b = _make_inst(actual_status="running", intended_status="running", cur_state="running", dph_base=4.93, min_bid=4.907)
    mkt12b = analyze_market(
        inst12b,
        [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.907, "rented": True, "rentable": True}],
        st12,
        now12,
    )
    assert mkt12b.live_host_min_bid == 4.907, f"T12b wrongly filtered live host floor 4.907: {mkt12b}"
    # 12c: Genuine outbid with intended=stopped and dph=4.35 -> competing 4.906667 MUST be kept!
    inst12c = _make_inst(actual_status="exited", intended_status="stopped", cur_state="stopped", dph_base=4.35, min_bid=4.906667)
    mkt12c = analyze_market(
        inst12c,
        [{"id": 1, "machine_id": 100001, "num_gpus": 8, "min_bid": 4.906667, "rented": True, "rentable": True}],
        st12,
        now12,
    )
    assert mkt12c.competing_min_bid == 4.9067, f"T12c lost genuine competing bid: {mkt12c}"
    # 12d: Backward-compatible state deserialization (legacy JSON without observed_host_floor keys)
    legacy_st = ReclaimerState.from_dict({"pingpong_trips": 2, "learned_floor": 4.96})
    assert legacy_st.observed_host_floor == 0.0 and legacy_st.observed_host_floor_ts == 0.0
    # 12e: CLI parser defaults and toggles
    p_def = build_parser().parse_args([])
    assert p_def.instant_lower_after_win is True and abs(p_def.floor_buffer - 0.02) < 1e-9
    p_no = build_parser().parse_args(["--no-instant-lower-after-win", "--floor-buffer", "0.03"])
    assert p_no.instant_lower_after_win is False and abs(p_no.floor_buffer - 0.03) < 1e-9
    print("  [PASS] 12. analyze_market() self-shadow vs genuine outbid + state compat + CLI flags")

    print("ALL 12 SELF-TESTS PASSED!")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="24/7 Vast.ai Outbid Reclaimer, Service Healer & Safe Step-Down Controller"
    )
    p.add_argument("--instance-id", type=int, default=0, help="Vast.ai instance ID to protect")
    p.add_argument("--api-key-env", default="VAST_API_KEY", help="Environment variable holding Vast API key")
    p.add_argument("--vast-api-base", default=DEFAULT_VAST_API_BASE)
    p.add_argument("--poll-sec", type=float, default=10.0)
    p.add_argument("--proxy-stats-url", default=DEFAULT_PROXY_STATS_URL)
    p.add_argument("--expected-backends", type=int, default=16)
    p.add_argument("--service-fail-threshold", type=int, default=3)
    p.add_argument("--service-heal-cooldown", type=float, default=120.0)

    p.add_argument("--reclaim-max-bid", type=float, default=7.50)
    p.add_argument("--reclaim-margin-pct", type=float, default=0.06)
    p.add_argument("--reclaim-margin-abs", type=float, default=0.10)
    p.add_argument("--reclaim-escalate-pct", type=float, default=0.06)
    p.add_argument("--reclaim-max-retries", type=int, default=3)
    p.add_argument("--reclaim-poll-sec", type=float, default=15.0)
    p.add_argument("--ondemand-backoff-sec", type=float, default=60.0)

    p.add_argument("--boot-wait-sec", type=float, default=90.0)
    p.add_argument("--service-ready-timeout", type=float, default=240.0)
    p.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    p.add_argument("--ssh-user", default="root")
    p.add_argument("--frp-ssh-host", default=DEFAULT_FRP_SSH_HOST)
    p.add_argument("--frp-ssh-port", type=int, default=DEFAULT_FRP_SSH_PORT)
    p.add_argument("--onstart-cmd", default=DEFAULT_ONSTART_CMD)

    p.add_argument("--target-bid", type=float, default=4.35)
    p.add_argument(
        "--instant-lower-after-win",
        dest="instant_lower_after_win",
        action="store_true",
        default=True,
        help="Immediately drop bid to safe floor right after winning reclaim (before Stage 3 boot)",
    )
    p.add_argument(
        "--no-instant-lower-after-win",
        dest="instant_lower_after_win",
        action="store_false",
        help="Disable instant post-win bid drop; wait for Stage 4 healthy cooldown instead",
    )
    p.add_argument("--floor-buffer", type=float, default=0.02, help="Buffer above live/observed host floor")
    p.add_argument("--pingpong-buffer", type=float, default=0.05)
    p.add_argument("--stepdown-cooldown", type=float, default=15.0)
    p.add_argument("--stepdown-interval", type=float, default=15.0)
    p.add_argument("--stepdown-step", type=float, default=0.0, help="0 = immediate one-step drop to safe_low")
    p.add_argument("--pingpong-window", type=float, default=180.0)
    p.add_argument("--pingpong-lock-sec", type=float, default=600.0)

    p.add_argument("--low-credit-warn", type=float, default=10.0)
    p.add_argument("--state-file", default=DEFAULT_STATE_FILE)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--once", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    if args.self_test:
        return run_self_tests()

    if args.instance_id <= 0:
        LOG.error("--instance-id is required (must be > 0).")
        return 2

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        LOG.error("Missing Vast API key in environment variable %s.", args.api_key_env)
        return 2

    if args.reclaim_max_bid <= 0 or args.target_bid <= 0 or args.target_bid > args.reclaim_max_bid:
        LOG.error("Invalid bid parameters: target_bid=$%.2f reclaim_max_bid=$%.2f", args.target_bid, args.reclaim_max_bid)
        return 2

    cfg = ReclaimerConfig(
        instance_id=args.instance_id,
        poll_sec=max(2.0, args.poll_sec),
        proxy_stats_url=args.proxy_stats_url,
        expected_backends=max(1, args.expected_backends),
        service_fail_threshold=max(1, args.service_fail_threshold),
        service_heal_cooldown_sec=max(10.0, args.service_heal_cooldown),
        reclaim_max_bid=args.reclaim_max_bid,
        reclaim_margin_pct=max(0.01, args.reclaim_margin_pct),
        reclaim_margin_abs=max(0.01, args.reclaim_margin_abs),
        reclaim_escalate_pct=max(0.01, args.reclaim_escalate_pct),
        reclaim_max_retries=max(0, args.reclaim_max_retries),
        reclaim_poll_sec=max(3.0, args.reclaim_poll_sec),
        ondemand_backoff_sec=max(10.0, args.ondemand_backoff_sec),
        boot_wait_sec=max(10.0, args.boot_wait_sec),
        service_ready_timeout_sec=max(15.0, args.service_ready_timeout),
        ssh_key=args.ssh_key,
        ssh_user=args.ssh_user,
        frp_ssh_host=args.frp_ssh_host,
        frp_ssh_port=args.frp_ssh_port,
        onstart_cmd=args.onstart_cmd,
        target_bid=args.target_bid,
        instant_lower_after_win=bool(args.instant_lower_after_win),
        floor_buffer=max(0.0, args.floor_buffer),
        pingpong_buffer=max(0.0, args.pingpong_buffer),
        stepdown_cooldown_sec=max(5.0, args.stepdown_cooldown),
        stepdown_interval_sec=max(5.0, args.stepdown_interval),
        stepdown_step=max(0.0, args.stepdown_step),
        pingpong_window_sec=max(10.0, args.pingpong_window),
        pingpong_lock_sec=max(60.0, args.pingpong_lock_sec),
        low_credit_warn=args.low_credit_warn,
        state_file=args.state_file,
        vast_api_base=args.vast_api_base,
        dry_run=bool(args.dry_run),
    )

    state = load_state(cfg.state_file)
    vast = VastClient(api_key=api_key, base_url=cfg.vast_api_base)
    reclaimer = OutbidReclaimer(cfg, vast, state)

    stop_flag = {"stop": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        LOG.info("Received signal %d; shutting down cleanly.", signum)
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    LOG.info(
        "Starting vast_outbid_reclaimer: instance=#%d poll=%.0fs expected_backends=%d "
        "target_bid=$%.2f reclaim_max_bid=$%.2f instant_lower=%s floor_buffer=$%.2f "
        "stepdown(%s every %.0fs after %.0fs) pingpong(win=%.0fs lock=%.0fs buf=$%.2f) dry_run=%s",
        cfg.instance_id,
        cfg.poll_sec,
        cfg.expected_backends,
        cfg.target_bid,
        cfg.reclaim_max_bid,
        cfg.instant_lower_after_win,
        cfg.floor_buffer,
        "immediate" if cfg.stepdown_step <= 0 else f"${cfg.stepdown_step:.2f}",
        cfg.stepdown_interval_sec,
        cfg.stepdown_cooldown_sec,
        cfg.pingpong_window_sec,
        cfg.pingpong_lock_sec,
        cfg.pingpong_buffer,
        cfg.dry_run,
    )

    if args.once:
        reclaimer.run_once()
        return 0

    while not stop_flag["stop"]:
        cycle_start = time.time()
        try:
            reclaimer.run_once()
        except Exception as exc:
            LOG.exception("Unhandled error in poll cycle: %s", exc)
        elapsed = time.time() - cycle_start
        sleep_for = max(1.0, cfg.poll_sec - elapsed)
        # Interruptible sleep in 1s slices for clean SIGTERM exit
        slept = 0.0
        while slept < sleep_for and not stop_flag["stop"]:
            chunk = min(1.0, sleep_for - slept)
            time.sleep(chunk)
            slept += chunk

    return 0


if __name__ == "__main__":
    sys.exit(main())
