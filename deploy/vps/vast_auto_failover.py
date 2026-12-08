#!/usr/bin/env python3
"""
24/7 Vast.ai Automated GPU Failover Daemon (vast-auto-failover.service).

Monitors the local sticky proxy (:30000/healthz) and Vast.ai primary instance
state every 30s. Never false-triggers while either >=1 proxy backend is healthy
OR the primary instance is running in Vast API.

When a confirmed full outage persists (0 healthy backends AND primary is
stopped/exited/missing for >= trigger_outage_seconds, outside cooldown):
  - Tier 1 (Multi-Backup Warm Chain ~90s per candidate):
      Iterates ordered `backup_instance_ids` (also backwards-compatible with
      single `backup_instance_id`). For each candidate backup ID: checks live
      host min_bid via POST /api/v0/bundles/, raises bid to
      min(backup_max_bid, round(host_min + 0.15, 2)), calls PUT state=running,
      and polls up to 90s for running + SSH ready. If `resources_unavailable`
      or SSH/startup fails, immediately sets that backup back to state=stopped
      (preventing delayed queue-starts) and advances to the next backup ID.
      The first backup that wakes cleanly runs /opt/frp/run_frpc.sh +
      `bash /root/onstart.sh`, waits up to 120s for backup_ports readiness
      (>=1/8, targeting 8/8), runs cutover_gizlang_dp8.sh --allow-partial,
      updates vast-dynamic-bidder-pod4.service, swaps primary_instance_id, and
      moves the old primary to the end of backup_instance_ids.
  - Tier 2 (VRAM-Aware & Max-TPS Auto-Rent Fallback ~4-6m):
      Only if backup_instance_ids is empty OR ALL backups in the chain fail
      (e.g. resources_unavailable/timeout), queries Vast /api/v0/bundles/ for
      cheapest verified unrented 8x GPU matching price (<= $2.99/hr,
      strictly < $3.00/hr), disk, RAM, and reliability constraints while
      excluding blocked_machine_ids (e.g. 59247), bids with safe outbid margin
      min(max_price, round(max(min_bid * 1.06, min_bid + 0.16), 2)), verifies
      `success is True` and not `intended_status == "stopped"` (immediately
      DELETEing any outbid orphan `new_contract` before advancing to the next
      candidate!), probes live GPU VRAM, and bootstraps GizLang Max-TPS:
        * 32 GB GPUs (<75000 MiB, e.g. RTX 5090): DP=8 (1 worker/GPU),
          --kv nv4 --rows 1024 --fuse conv,nv --slots 32 --queue 32 --context 262144
          (NO --drafts 64), GIZ_AI_API_KEY env-only, numactl -> taskset pinning,
          dynamic GIZLANG_AI_GB (~76% / 8, clamped 8..36), frpc poolCount=48,
          cutover via cutover_gizlang_dp8.sh (8 ports, --overload-delta 5).
        * >=80 GB GPUs (>=75000 MiB, e.g. RTX PRO 6000 WS / H100 / H200):
          Full DP=16 (2 workers/GPU) + Multi-GPU CUDA MPS (with graceful fallback),
          Slot a (--reserve 51539607552, 30001..30008 -> base..base+7) +
          Slot b (--reserve 1073741824, 30051..30058 -> 30051..30058),
          --kv 8 --rows 1024 --fuse conv,nv --slots 16 --queue 16, GIZLANG_AI_GB=18,
          12-core disjoint numactl -> taskset, two-stage ordered onstart.sh
          (Slot A 8/8 ready -> Slot B 8/8 ready), frpc poolCount=24 (384 <= 512),
          cutover via cutover_gizlang_dp8.sh with all 16 ports (--overload-delta 5).

Standby Readiness Telemetry:
  - Every 5 minutes during STANDBY, read-only checks each ID in
    backup_instance_ids (GET /api/v1/instances/ + POST /api/v0/bundles/ for its
    machine_id) and writes `backups_readiness` into state.json with unbiased
    live visibility into free GPUs, host rentability, host min bid, and
    `ready_for_fast_wake`.

Security & Dependency Guarantees:
  - Python 3.10+ stdlib ONLY (zero external pip packages).
  - ZERO hardcoded secrets: reads VAST_API_KEY from os.environ (systemd
    EnvironmentFile=/opt/vast-bidder/.env), FRP token from /opt/frp/token.txt,
    Gizlang API key from /opt/sglang/api_key.txt, and SSH key from config
    ssh_key_path strictly at runtime in memory.
  - Built-in `--self-test` verifies trigger logic, offer filter (confirming
    59247 is blocked), multi-backup chain failover with explicit stop on failed
    backups, Tier 1 -> Tier 2 fallback, and standby backup readiness telemetry
    completely offline.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import datetime as dt
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request


# =============================================================================
# Constants & Defaults
# =============================================================================

DEFAULT_CONFIG_PATH = "/opt/vast-failover/config.json"
DEFAULT_STATE_PATH = "/opt/vast-failover/state.json"
DEFAULT_VAST_API_BASE = "https://console.vast.ai"

DEFAULT_FRP_TOKEN_PATH = "/opt/frp/token.txt"
DEFAULT_FRP_BIN_PATH = "/opt/frp/frpc"
DEFAULT_FRP_SERVER_PORT = 7000
DEFAULT_API_KEY_PATH = "/opt/sglang/api_key.txt"
DEFAULT_NEWAPI_DB = "/opt/new-api/data/one-api.db"
DEFAULT_BIDDER_STATE = "/opt/vast-bidder/state_pod4.json"

DEFAULT_DOCKER_IMAGE = "nvidia/cuda:12.8.1-base-ubuntu24.04"
DEFAULT_MODEL_REPO = "gizai/Qwen4-35B-A3B-Gizlang-NV4"
DEFAULT_MODELS_ROOT = "/opt/giz-models"
DEFAULT_MODEL_DIR = "/opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4"
DEFAULT_GIZ_INSTALL_DIR = "/opt/giz-ai"
DEFAULT_GIZ_INSTALL_URL = "https://gizlang.com/install.sh"
DEFAULT_PERSISTENT_TUNE_DIR = "/opt/giz-ai/tune"
DEFAULT_POD_API_KEY_PATH = "/opt/giz-ai/api_key.txt"
DEFAULT_SHM_CACHE_ROOT = "/dev/shm/giz-cache"
DEFAULT_LOCAL_BASE_PORT = 30001
DEFAULT_SLOT_B_LOCAL_BASE_PORT = 30051
DEFAULT_SLOT_B_REMOTE_BASE_PORT = 30051
DEFAULT_CONTEXT = 262144
DEFAULT_POOL_COUNT = 48
DEFAULT_POOL_COUNT_DP8 = 48
DEFAULT_POOL_COUNT_DP16 = 24
HIGH_VRAM_MIB_THRESHOLD = 75000
DEFAULT_DP16_SLOT_A_RESERVE_BYTES = 51539607552  # 48 GiB exact integer bytes
DEFAULT_DP16_SLOT_B_RESERVE_BYTES = 1073741824   #  1 GiB exact integer bytes
DEFAULT_CUDA_MPS_PIPE_DIR = "/tmp/nvidia-mps"
DEFAULT_CUDA_MPS_LOG_DIR = "/tmp/nvidia-mps-log"
DEFAULT_GIZLANG_ROWS = 1024
DEFAULT_GIZLANG_FUSE = "conv,nv"
DEFAULT_GIZLANG_SLOTS_DP8 = 32
DEFAULT_GIZLANG_QUEUE_DP8 = 32
DEFAULT_GIZLANG_SLOTS_DP16 = 16
DEFAULT_GIZLANG_QUEUE_DP16 = 16
DEFAULT_GIZLANG_DRAFTS = 0
DEFAULT_GIZLANG_CACHE_GB_DP16 = 18
DEFAULT_OVERLOAD_DELTA = 5

DOWN_STATES = frozenset({"stopped", "exited", "offline", "inactive", ""})

LOG = logging.getLogger("vast_auto_failover")


# =============================================================================
# Secret Redaction & Logging
# =============================================================================


class SecretRedactor(logging.Filter):
    """Scrubs registered runtime secret values from every log record."""

    def __init__(self) -> None:
        super().__init__()
        self._secrets: list[str] = []

    def add(self, value: str | None) -> None:
        if not value:
            return
        cleaned = value.strip()
        if len(cleaned) >= 6 and cleaned not in self._secrets:
            self._secrets.append(cleaned)

    def redact(self, text: str) -> str:
        out = text
        for secret in self._secrets:
            if secret in out:
                out = out.replace(secret, "***REDACTED***")
        return out

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self.redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self.redact(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self.redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


REDACTOR = SecretRedactor()


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
    )
    logging.Formatter.converter = time.gmtime
    handler.addFilter(REDACTOR)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


# =============================================================================
# Exceptions & Data Models
# =============================================================================


class FailoverError(RuntimeError):
    """Operational failure during failover or provisioning."""


class VastApiError(FailoverError):
    """Raised when a Vast.ai REST API request fails."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _to_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _to_int_opt(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_float_opt(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class FailoverConfig:
    primary_instance_id: int
    primary_ports: tuple[int, ...]
    backup_instance_ids: tuple[int, ...]
    backup_instance_id: int | None
    backup_ports: tuple[int, ...]
    backup_ssh_port: int
    backup_max_bid: float
    auto_rent_enabled: bool
    auto_rent_gpu_name: str
    auto_rent_num_gpus: int
    auto_rent_max_price: float
    auto_rent_disk_gb: int
    auto_rent_min_ram_gb: int
    auto_rent_min_reliability: float
    blocked_machine_ids: tuple[int, ...]
    trigger_outage_seconds: int
    poll_interval_seconds: int
    cooldown_after_failover_seconds: int
    gizlang_kv: str
    gizlang_drafts: int
    gizlang_slots_5090: int
    gizlang_slots_pro6000: int
    cutover_script: str
    bidder_service: str
    ssh_key_path: str
    proxy_healthz_url: str
    backup_readiness_interval_seconds: int = 300
    vps_public_ip: str = ""
    frp_server_port: int = DEFAULT_FRP_SERVER_PORT
    frp_token_path: str = DEFAULT_FRP_TOKEN_PATH
    frp_bin_path: str = DEFAULT_FRP_BIN_PATH
    api_key_path: str = DEFAULT_API_KEY_PATH
    vast_api_base: str = DEFAULT_VAST_API_BASE
    gizlang_rows: int = DEFAULT_GIZLANG_ROWS
    gizlang_fuse: str = DEFAULT_GIZLANG_FUSE
    gizlang_queue_5090: int = DEFAULT_GIZLANG_QUEUE_DP8
    gizlang_slots_dp16: int = DEFAULT_GIZLANG_SLOTS_DP16
    gizlang_queue_dp16: int = DEFAULT_GIZLANG_QUEUE_DP16
    gizlang_kv_high_vram: str = "8"
    overload_delta: int = DEFAULT_OVERLOAD_DELTA

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FailoverConfig:
        primary_id = _to_int(raw.get("primary_instance_id"), 0)
        primary_ports = tuple(
            int(p) for p in raw.get("primary_ports", [30031, 30032, 30033, 30034, 30035, 30036, 30037, 30038])
        )
        backup_ports = tuple(
            int(p) for p in raw.get("backup_ports", [30011, 30012, 30013, 30014, 30015, 30016, 30017, 30018])
        )
        blocked = tuple(
            sorted({int(m) for m in raw.get("blocked_machine_ids", [59247]) if _to_int_opt(m) is not None})
        )

        # Support ordered `backup_instance_ids` list AND backwards-compatible `backup_instance_id`
        raw_backup_ids = raw.get("backup_instance_ids")
        single_backup_id = _to_int_opt(raw.get("backup_instance_id"))
        backup_chain: list[int] = []
        if isinstance(raw_backup_ids, list) and len(raw_backup_ids) > 0:
            for item in raw_backup_ids:
                bid = _to_int_opt(item)
                if bid is not None and bid > 0 and bid != primary_id and bid not in backup_chain:
                    backup_chain.append(bid)
        elif single_backup_id is not None and single_backup_id > 0 and single_backup_id != primary_id:
            backup_chain.append(single_backup_id)

        return cls(
            primary_instance_id=primary_id,
            primary_ports=primary_ports,
            backup_instance_ids=tuple(backup_chain),
            backup_instance_id=backup_chain[0] if backup_chain else None,
            backup_ports=backup_ports,
            backup_ssh_port=_to_int(raw.get("backup_ssh_port"), 30023),
            backup_max_bid=_to_float(raw.get("backup_max_bid"), 2.95),
            auto_rent_enabled=bool(raw.get("auto_rent_enabled", True)),
            auto_rent_gpu_name=str(raw.get("auto_rent_gpu_name", "RTX 5090")).strip(),
            auto_rent_num_gpus=max(1, _to_int(raw.get("auto_rent_num_gpus"), 8)),
            auto_rent_max_price=_to_float(raw.get("auto_rent_max_price"), 2.99),
            auto_rent_disk_gb=max(50, _to_int(raw.get("auto_rent_disk_gb"), 100)),
            auto_rent_min_ram_gb=max(16, _to_int(raw.get("auto_rent_min_ram_gb"), 350)),
            auto_rent_min_reliability=_to_float(raw.get("auto_rent_min_reliability"), 0.97),
            blocked_machine_ids=blocked,
            trigger_outage_seconds=max(10, _to_int(raw.get("trigger_outage_seconds"), 90)),
            poll_interval_seconds=max(5, _to_int(raw.get("poll_interval_seconds"), 30)),
            cooldown_after_failover_seconds=max(
                0, _to_int(raw.get("cooldown_after_failover_seconds"), 600)
            ),
            gizlang_kv=str(raw.get("gizlang_kv", "nv4")).strip().lower() or "nv4",
            gizlang_drafts=max(0, _to_int(raw.get("gizlang_drafts"), DEFAULT_GIZLANG_DRAFTS)),
            gizlang_slots_5090=max(1, _to_int(raw.get("gizlang_slots_5090"), DEFAULT_GIZLANG_SLOTS_DP8)),
            gizlang_slots_pro6000=max(1, _to_int(raw.get("gizlang_slots_pro6000"), DEFAULT_GIZLANG_SLOTS_DP16)),
            cutover_script=str(raw.get("cutover_script", "/opt/sglang/cutover_gizlang_dp8.sh")).strip(),
            bidder_service=str(raw.get("bidder_service", "vast-dynamic-bidder-pod4.service")).strip(),
            ssh_key_path=str(raw.get("ssh_key_path", "/root/.ssh/id_ed25519_vast")).strip(),
            proxy_healthz_url=str(raw.get("proxy_healthz_url", "http://127.0.0.1:30000/healthz")).strip(),
            backup_readiness_interval_seconds=max(
                30, _to_int(raw.get("backup_readiness_interval_seconds"), 300)
            ),
            vps_public_ip=str(raw.get("vps_public_ip", "")).strip(),
            frp_server_port=_to_int(raw.get("frp_server_port"), DEFAULT_FRP_SERVER_PORT),
            frp_token_path=str(raw.get("frp_token_path", DEFAULT_FRP_TOKEN_PATH)).strip(),
            frp_bin_path=str(raw.get("frp_bin_path", DEFAULT_FRP_BIN_PATH)).strip(),
            api_key_path=str(raw.get("api_key_path", DEFAULT_API_KEY_PATH)).strip(),
            vast_api_base=str(raw.get("vast_api_base", DEFAULT_VAST_API_BASE)).strip().rstrip("/"),
            gizlang_rows=max(256, _to_int(raw.get("gizlang_rows"), DEFAULT_GIZLANG_ROWS)),
            gizlang_fuse=str(raw.get("gizlang_fuse", DEFAULT_GIZLANG_FUSE)).strip() or DEFAULT_GIZLANG_FUSE,
            gizlang_queue_5090=max(1, _to_int(raw.get("gizlang_queue_5090"), DEFAULT_GIZLANG_QUEUE_DP8)),
            gizlang_slots_dp16=max(1, _to_int(raw.get("gizlang_slots_dp16"), DEFAULT_GIZLANG_SLOTS_DP16)),
            gizlang_queue_dp16=max(1, _to_int(raw.get("gizlang_queue_dp16"), DEFAULT_GIZLANG_QUEUE_DP16)),
            gizlang_kv_high_vram=str(raw.get("gizlang_kv_high_vram", "8")).strip().lower() or "8",
            overload_delta=max(1, _to_int(raw.get("overload_delta"), DEFAULT_OVERLOAD_DELTA)),
        )


@dataclass(frozen=True)
class VastInstanceInfo:
    instance_id: int
    actual_status: str
    cur_state: str
    intended_status: str
    gpu_name: str
    num_gpus: int
    machine_id: int | None
    dph_base: float
    dph_total: float
    min_bid: float | None
    is_bid: bool
    public_ipaddr: str
    direct_ssh_port: int | None
    ssh_host: str
    ssh_port: int | None
    geolocation: str = ""
    status_msg: str = ""
    gpu_ram_mib: int | None = None


@dataclass(frozen=True)
class GpuDeployProfile:
    """VRAM-aware Max-TPS GizLang deployment profile (DP=8 for 32 GB vs DP=16+MPS for >=80 GB)."""

    dp16: bool
    num_gpus: int
    workers_per_gpu: int
    total_workers: int
    kv: str
    rows: int
    fuse: str
    slots: int
    queue: int
    drafts: int
    context: int
    use_mps: bool
    pool_count: int
    cache_gb_target: int
    slot_a_reserve_bytes: int | None
    slot_b_reserve_bytes: int | None


@dataclass(frozen=True)
class ProxyHealth:
    healthy_backends: int
    total_backends: int
    status: str
    reachable: bool
    error: str = ""


@dataclass
class FailoverState:
    outage_started_ts: float | None = None
    last_failover_ts: float | None = None
    last_failover_tier: str | None = None
    last_failover_from_id: int | None = None
    last_failover_to_id: int | None = None
    last_action: str = "INIT"
    last_poll_ts: float = 0.0
    last_proxy_healthy: int = 0
    last_proxy_total: int = 0
    last_primary_status: str = "unknown"
    backups_readiness: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_backups_readiness_ts: float | None = None
    failover_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "outage_started_ts": self.outage_started_ts,
            "last_failover_ts": self.last_failover_ts,
            "last_failover_tier": self.last_failover_tier,
            "last_failover_from_id": self.last_failover_from_id,
            "last_failover_to_id": self.last_failover_to_id,
            "last_action": self.last_action,
            "last_poll_ts": self.last_poll_ts,
            "last_proxy_healthy": self.last_proxy_healthy,
            "last_proxy_total": self.last_proxy_total,
            "last_primary_status": self.last_primary_status,
            "backups_readiness": self.backups_readiness,
            "last_backups_readiness_ts": self.last_backups_readiness_ts,
            "failover_history": self.failover_history[-20:],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FailoverState:
        hist = raw.get("failover_history", [])
        if not isinstance(hist, list):
            hist = []
        raw_br = raw.get("backups_readiness", {})
        clean_br: dict[str, dict[str, Any]] = {}
        if isinstance(raw_br, Mapping):
            for k, v in raw_br.items():
                if isinstance(v, Mapping):
                    clean_br[str(k)] = dict(v)
        return cls(
            outage_started_ts=_to_float_opt(raw.get("outage_started_ts")),
            last_failover_ts=_to_float_opt(raw.get("last_failover_ts")),
            last_failover_tier=(
                str(raw["last_failover_tier"])
                if raw.get("last_failover_tier") is not None
                else None
            ),
            last_failover_from_id=_to_int_opt(raw.get("last_failover_from_id")),
            last_failover_to_id=_to_int_opt(raw.get("last_failover_to_id")),
            last_action=str(raw.get("last_action", "INIT")),
            last_poll_ts=_to_float(raw.get("last_poll_ts"), 0.0),
            last_proxy_healthy=_to_int(raw.get("last_proxy_healthy"), 0),
            last_proxy_total=_to_int(raw.get("last_proxy_total"), 0),
            last_primary_status=str(raw.get("last_primary_status", "unknown")),
            backups_readiness=clean_br,
            last_backups_readiness_ts=_to_float_opt(raw.get("last_backups_readiness_ts")),
            failover_history=[h for h in hist if isinstance(h, dict)][-20:],
        )


@dataclass(frozen=True)
class PollEvaluation:
    action: str  # STANDBY | WAIT_TRANSITION | OUTAGE_WAITING | COOLDOWN | TRIGGER_FAILOVER | API_ERROR
    primary_status_label: str
    outage_elapsed: float
    cooldown_remaining: float
    message: str


@dataclass(frozen=True)
class FailoverResult:
    success: bool
    tier: str
    new_instance_id: int | None
    new_ports: tuple[int, ...]
    reason: str
    healthy_ports_count: int = 0


# =============================================================================
# Atomic File Persistence Helpers
# =============================================================================


def atomic_write_text(path: Path, content: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content.replace("\r\n", "\n"))
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_config_file(path: Path) -> tuple[FailoverConfig, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a JSON object.")
    return FailoverConfig.from_dict(raw), raw


def build_post_failover_backup_ids(
    *,
    existing_backup_ids: Sequence[int],
    promoted_id: int,
    old_primary_id: int,
    old_primary_exists: bool,
) -> list[int]:
    """
    Rotate ordered backup_instance_ids after failover:
    - Remove newly promoted primary from the backup chain
    - Preserve priority order of remaining backups
    - Append old primary to the end if it still exists on Vast
    """
    out: list[int] = []
    for bid in existing_backup_ids:
        b = _to_int_opt(bid)
        if b is not None and b > 0 and b != promoted_id and b not in out:
            out.append(b)
    if (
        old_primary_exists
        and old_primary_id > 0
        and old_primary_id != promoted_id
        and old_primary_id not in out
    ):
        out.append(int(old_primary_id))
    return out


def save_swapped_config(
    config_path: Path,
    new_primary_id: int,
    new_primary_ports: Sequence[int],
    new_backup_ids: Sequence[int],
    new_backup_ports: Sequence[int],
) -> None:
    """Atomically update primary/backup IDs and ports in config.json preserving all other keys."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config {config_path} must be a JSON object.")
    clean_backups: list[int] = []
    for bid in new_backup_ids:
        b = _to_int_opt(bid)
        if b is not None and b > 0 and b != int(new_primary_id) and b not in clean_backups:
            clean_backups.append(b)
    raw["primary_instance_id"] = int(new_primary_id)
    raw["primary_ports"] = [int(p) for p in new_primary_ports]
    raw["backup_instance_ids"] = clean_backups
    raw["backup_instance_id"] = clean_backups[0] if clean_backups else None
    raw["backup_ports"] = [int(p) for p in new_backup_ports]
    atomic_write_text(config_path, json.dumps(raw, indent=2) + "\n", mode=0o644)


def load_state_file(path: Path) -> FailoverState:
    if not path.is_file():
        return FailoverState()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return FailoverState.from_dict(raw)
    except Exception as exc:
        LOG.warning("Failed to parse state file %s (%s); starting fresh state.", path, exc)
    return FailoverState()


def save_state_file(path: Path, state: FailoverState) -> None:
    atomic_write_text(path, json.dumps(state.to_dict(), indent=2) + "\n", mode=0o644)


# =============================================================================
# Pure State Machine & Offer / Bid Logic (Offline Unit-Testable)
# =============================================================================


def is_primary_down(inst: VastInstanceInfo | None) -> bool:
    """Return True strictly when primary instance is missing or definitively stopped/exited."""
    if inst is None:
        return True
    actual = inst.actual_status.strip().lower()
    cur = inst.cur_state.strip().lower()
    return actual in DOWN_STATES and cur in DOWN_STATES


def evaluate_failover_state(
    *,
    cfg: FailoverConfig,
    state: FailoverState,
    proxy: ProxyHealth,
    primary: VastInstanceInfo | None,
    vast_api_ok: bool,
    now_ts: float,
) -> PollEvaluation:
    """
    Pure zero-false-positive failover state machine transition.

    Mutates `state.outage_started_ts` and last-poll telemetry in place and returns
    the exact action for this poll cycle.
    """
    state.last_poll_ts = now_ts
    state.last_proxy_healthy = proxy.healthy_backends
    state.last_proxy_total = proxy.total_backends or len(cfg.primary_ports)

    if not vast_api_ok:
        state.last_action = "API_ERROR"
        msg = (
            f"API_ERROR: primary #{cfg.primary_instance_id} status unknown (Vast API error), "
            f"proxy={proxy.healthy_backends}/{state.last_proxy_total}, holding without failover"
        )
        return PollEvaluation(
            action="API_ERROR",
            primary_status_label="api_error",
            outage_elapsed=0.0,
            cooldown_remaining=0.0,
            message=msg,
        )

    primary_status = (
        "missing"
        if primary is None
        else (primary.actual_status or primary.cur_state or "unknown")
    )
    state.last_primary_status = primary_status
    primary_running = primary is not None and primary.actual_status == "running"

    # Rule 1: Normal / Healthy -> NEVER touch backup while primary is running OR proxy >= 1
    if proxy.healthy_backends >= 1 or primary_running:
        state.outage_started_ts = None
        state.last_action = "STANDBY"
        msg = (
            f"STANDBY: primary #{cfg.primary_instance_id} {primary_status}, "
            f"proxy={proxy.healthy_backends}/{state.last_proxy_total}, "
            f"backup_ids={list(cfg.backup_instance_ids)}"
        )
        return PollEvaluation(
            action="STANDBY",
            primary_status_label=primary_status,
            outage_elapsed=0.0,
            cooldown_remaining=0.0,
            message=msg,
        )

    # Rule 2: Proxy is 0/N, but Vast says instance is transitioning (e.g. loading/creating)
    if not is_primary_down(primary):
        state.last_action = "WAIT_TRANSITION"
        cur_label = primary.cur_state if primary else "missing"
        msg = (
            f"WAITING: primary #{cfg.primary_instance_id} {primary_status}/{cur_label} "
            f"(transitioning), proxy=0/{state.last_proxy_total}, backup_ids={list(cfg.backup_instance_ids)}"
        )
        return PollEvaluation(
            action="WAIT_TRANSITION",
            primary_status_label=primary_status,
            outage_elapsed=0.0,
            cooldown_remaining=0.0,
            message=msg,
        )

    # Rule 3: Proxy == 0 AND primary is confirmed stopped/exited/missing
    if state.outage_started_ts is None:
        state.outage_started_ts = now_ts
    outage_elapsed = max(0.0, now_ts - state.outage_started_ts)

    cooldown_remaining = 0.0
    if state.last_failover_ts is not None and cfg.cooldown_after_failover_seconds > 0:
        since_last = now_ts - state.last_failover_ts
        if since_last < cfg.cooldown_after_failover_seconds:
            cooldown_remaining = cfg.cooldown_after_failover_seconds - since_last

    if cooldown_remaining > 0.0:
        state.last_action = "COOLDOWN"
        msg = (
            f"COOLDOWN: primary #{cfg.primary_instance_id} {primary_status}, "
            f"proxy=0/{state.last_proxy_total}, outage={outage_elapsed:.0f}s, "
            f"cooldown_left={cooldown_remaining:.0f}s"
        )
        return PollEvaluation(
            action="COOLDOWN",
            primary_status_label=primary_status,
            outage_elapsed=outage_elapsed,
            cooldown_remaining=cooldown_remaining,
            message=msg,
        )

    if outage_elapsed < cfg.trigger_outage_seconds:
        state.last_action = "OUTAGE_WAITING"
        msg = (
            f"OUTAGE_DETECTED: primary #{cfg.primary_instance_id} {primary_status}, "
            f"proxy=0/{state.last_proxy_total}, elapsed={outage_elapsed:.0f}s/"
            f"{cfg.trigger_outage_seconds}s (giving dynamic bidder time to recover)"
        )
        return PollEvaluation(
            action="OUTAGE_WAITING",
            primary_status_label=primary_status,
            outage_elapsed=outage_elapsed,
            cooldown_remaining=0.0,
            message=msg,
        )

    state.last_action = "TRIGGER_FAILOVER"
    msg = (
        f"OUTAGE_CONFIRMED: primary #{cfg.primary_instance_id} {primary_status}, "
        f"proxy=0/{state.last_proxy_total}, elapsed={outage_elapsed:.0f}s>="
        f"{cfg.trigger_outage_seconds}s -> triggering failover!"
    )
    return PollEvaluation(
        action="TRIGGER_FAILOVER",
        primary_status_label=primary_status,
        outage_elapsed=outage_elapsed,
        cooldown_remaining=0.0,
        message=msg,
    )


def compute_backup_wakeup_bid(host_min: float | None, max_bid: float) -> float:
    """Compute backup wakeup bid: min(backup_max_bid, round(host_min + 0.15, 2))."""
    cap = round(max(0.01, float(max_bid)), 2)
    if host_min is None or host_min <= 0:
        return cap
    return min(cap, round(float(host_min) + 0.15, 2))


def compute_auto_rent_bid(min_bid: float | None, max_price: float) -> float:
    """Compute Tier 2 auto-rent bid with safe outbid margin: min(max_price, round(max(min_bid*1.06, min_bid+0.16), 2))."""
    cap = round(max(0.01, float(max_price)), 2)
    if min_bid is None or min_bid <= 0:
        return cap
    bid = round(max(float(min_bid) * 1.06, float(min_bid) + 0.16), 2)
    return min(cap, bid)


def evaluate_backup_readiness_entry(
    *,
    inst: VastInstanceInfo | None,
    machine_offers: Sequence[Mapping[str, Any]],
    max_bid: float,
) -> dict[str, Any]:
    """
    Compute unbiased readiness telemetry for one warm backup instance from live
    Vast /api/v1/instances/ + /api/v0/bundles/ data.
    """
    if inst is None:
        return {
            "state": "missing",
            "machine_id": None,
            "host_free_gpus": 0,
            "host_rentable": False,
            "host_min_bid": None,
            "ready_for_fast_wake": False,
        }

    state_label = inst.actual_status or inst.cur_state or "unknown"
    matching_offers: list[Mapping[str, Any]] = []
    for o in machine_offers:
        if not isinstance(o, Mapping):
            continue
        mid = _to_int_opt(o.get("machine_id"))
        if inst.machine_id is not None and mid is not None and mid != inst.machine_id:
            continue
        matching_offers.append(o)

    host_rentable = any(o.get("rentable") is True for o in matching_offers)

    # Free GPUs = strictly offers that are BOTH rentable=True AND rented=False
    free_gpu_ids: set[Any] = set()
    max_free_bundle_gpus = 0
    for o in matching_offers:
        if o.get("rentable") is not True or bool(o.get("rented", False)):
            continue
        ng = _to_int(o.get("num_gpus"), 0)
        if ng > max_free_bundle_gpus:
            max_free_bundle_gpus = ng
        gids = o.get("gpu_ids")
        if isinstance(gids, list):
            for gid in gids:
                if gid is not None:
                    free_gpu_ids.add(gid)
    host_free_gpus = max(len(free_gpu_ids), max_free_bundle_gpus)

    # Compute live host_min_bid for inst.num_gpus
    exact_bids: list[float] = []
    scaled_bids: list[float] = []
    for o in matching_offers:
        mb = _to_float_opt(o.get("min_bid"))
        if mb is None or mb <= 0:
            continue
        ng = _to_int(o.get("num_gpus"), 0)
        if ng == inst.num_gpus:
            exact_bids.append(mb)
        elif ng > 0:
            scaled_bids.append(mb * (float(inst.num_gpus) / float(ng)))

    if exact_bids:
        host_min_bid: float | None = round(min(exact_bids), 4)
    elif scaled_bids:
        host_min_bid = round(min(scaled_bids), 4)
    elif inst.min_bid is not None and inst.min_bid > 0:
        host_min_bid = round(inst.min_bid, 4)
    elif inst.dph_base > 0:
        host_min_bid = round(inst.dph_base, 4)
    else:
        host_min_bid = None

    is_stopped_clean = inst.actual_status in DOWN_STATES and inst.cur_state in DOWN_STATES
    bid_within_cap = host_min_bid is None or host_min_bid <= float(max_bid)
    ready_for_fast_wake = bool(
        (is_stopped_clean and host_rentable and host_free_gpus >= inst.num_gpus and bid_within_cap)
        or (inst.actual_status == "running")
    )

    return {
        "state": state_label,
        "machine_id": inst.machine_id,
        "host_free_gpus": host_free_gpus,
        "host_rentable": host_rentable,
        "host_min_bid": host_min_bid,
        "ready_for_fast_wake": ready_for_fast_wake,
    }


def compute_offer_hourly_price(offer: Mapping[str, Any], disk_gb: int) -> float:
    """Compute effective hourly bid price in USD including storage where available."""
    dph_total = _to_float_opt(offer.get("dph_total"))
    dph_base = _to_float_opt(offer.get("dph_base"))
    min_bid = _to_float_opt(offer.get("min_bid"))
    storage_cost = _to_float_opt(offer.get("storage_cost"))
    storage_dph = (
        (storage_cost * float(disk_gb) / 730.0)
        if (storage_cost is not None and storage_cost > 0)
        else 0.0
    )

    if dph_total is not None and dph_total > 0:
        if min_bid is not None and min_bid > dph_total:
            return round(min_bid + storage_dph, 4)
        return round(dph_total, 4)
    if min_bid is not None and min_bid > 0:
        return round(min_bid + storage_dph, 4)
    if dph_base is not None and dph_base > 0:
        return round(dph_base + storage_dph, 4)
    return float("inf")


def build_auto_rent_search_payload(cfg: FailoverConfig) -> dict[str, Any]:
    """Build Vast.ai POST /api/v0/bundles/ search filter for Tier 2 auto-rent."""
    return {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": cfg.auto_rent_num_gpus},
        "gpu_name": {"eq": cfg.auto_rent_gpu_name},
        "disk_space": {"gte": cfg.auto_rent_disk_gb},
        "cpu_ram": {"gte": cfg.auto_rent_min_ram_gb * 1024},
        "reliability2": {"gte": cfg.auto_rent_min_reliability},
        "type": "bid",
        "allocated_storage": float(cfg.auto_rent_disk_gb),
        "order": [["dph_total", "asc"]],
        "limit": 100,
    }


def filter_and_rank_offers(
    offers: Sequence[Mapping[str, Any]],
    cfg: FailoverConfig,
) -> list[dict[str, Any]]:
    """
    Strictly filter Vast.ai bundle offers client-side and sort cheapest-first.
    Always excludes every machine_id in `cfg.blocked_machine_ids` (e.g. 59247).
    """
    blocked = set(cfg.blocked_machine_ids)
    required_ram_mb = float(cfg.auto_rent_min_ram_gb * 1024)
    target_gpu = cfg.auto_rent_gpu_name.strip().lower()
    qualified: list[dict[str, Any]] = []

    for raw in offers:
        if not isinstance(raw, Mapping):
            continue

        machine_id = _to_int_opt(raw.get("machine_id"))
        if machine_id is not None and machine_id in blocked:
            continue

        verified_flag = raw.get("verified")
        verification_str = str(raw.get("verification") or "").strip().lower()
        if verified_flag is not True and verification_str != "verified":
            continue

        if raw.get("rentable") is not True:
            continue
        if bool(raw.get("rented", False)):
            continue

        if _to_int(raw.get("num_gpus"), -1) != cfg.auto_rent_num_gpus:
            continue
        offer_gpu = str(raw.get("gpu_name") or "").strip().lower()
        if target_gpu and offer_gpu != target_gpu:
            continue

        if _to_float(raw.get("disk_space"), 0.0) < float(cfg.auto_rent_disk_gb):
            continue
        if _to_float(raw.get("cpu_ram"), 0.0) < required_ram_mb:
            continue

        rel = _to_float_opt(raw.get("reliability2"))
        if rel is None:
            rel = _to_float(raw.get("reliability"), 0.0)
        if rel < cfg.auto_rent_min_reliability:
            continue

        cuda_max = _to_float_opt(raw.get("cuda_max_good"))
        if cuda_max is not None and cuda_max > 0 and cuda_max < 12.8:
            continue

        eff_price = compute_offer_hourly_price(raw, cfg.auto_rent_disk_gb)
        if eff_price > cfg.auto_rent_max_price:
            continue
        min_bid = _to_float_opt(raw.get("min_bid"))
        if min_bid is not None and min_bid > cfg.auto_rent_max_price:
            continue

        enriched = dict(raw)
        enriched["_effective_price"] = eff_price
        enriched["_reliability"] = rel
        enriched["_inet_down"] = _to_float(raw.get("inet_down"), 0.0)
        qualified.append(enriched)

    qualified.sort(
        key=lambda o: (
            o["_effective_price"],
            -o["_reliability"],
            -o["_inet_down"],
        )
    )
    return qualified


def compute_bidder_bounds(
    min_bid: float | None,
    dph_base: float | None,
    max_price: float,
) -> dict[str, float]:
    """Compute monotonic idle/active/peak/max bid bounds for vast_dynamic_bidder.py."""
    if min_bid is not None and min_bid > 0:
        floor = float(min_bid)
    elif dph_base is not None and dph_base > 0:
        floor = float(dph_base)
    else:
        floor = max(0.50, round(max_price * 0.75, 2))

    cap = round(max(max_price, floor + 0.20), 2)
    idle = round(min(cap, max(floor + 0.11, floor * 1.04)), 2)
    active = round(min(cap, max(idle + 0.10, floor + 0.23)), 2)
    peak = round(min(cap, max(active + 0.15, floor + 0.43)), 2)

    idle = min(idle, cap)
    active = min(max(active, idle), cap)
    peak = min(max(peak, active), cap)
    return {
        "floor": round(floor, 3),
        "idle_bid": idle,
        "active_bid": active,
        "peak_bid": peak,
        "max_bid": cap,
    }


def is_high_vram_gpu(memory_mib: int | None, gpu_name: str = "") -> bool:
    """Return True for >=80 GB VRAM class GPUs (threshold 75000 MiB, e.g. RTX PRO 6000 WS / H100 / H200)."""
    if memory_mib is not None and memory_mib > 0:
        return int(memory_mib) >= HIGH_VRAM_MIB_THRESHOLD
    name = (gpu_name or "").strip().lower()
    if not name:
        return False
    return any(
        tok in name
        for tok in (
            "pro 6000",
            "rtx pro 6000",
            "h100",
            "h200",
            "b200",
            "a100 80",
            "a100-80",
            "a100_80",
            "a100 sxm",
        )
    )


def select_slots_for_gpu(gpu_name: str, cfg: FailoverConfig, memory_mib: int | None = None) -> int:
    if is_high_vram_gpu(memory_mib, gpu_name):
        return cfg.gizlang_slots_dp16
    return cfg.gizlang_slots_5090


def select_gpu_deploy_profile(
    *,
    cfg: FailoverConfig,
    gpu_name: str = "",
    memory_mib: int | None = None,
    num_gpus: int = 8,
) -> GpuDeployProfile:
    """
    Select VRAM-aware Max-TPS GizLang deployment profile:
      - < 75000 MiB (32 GB GPUs, e.g. RTX 5090):
          DP=8 (1 worker/GPU), --kv nv4 --rows 1024 --fuse conv,nv --slots 32 --queue 32
          --context 262144 (NO --drafts 64), dynamic GIZLANG_AI_GB (~76% / 8, clamped 8..36),
          frpc poolCount=48.
      - >= 75000 MiB (>=80 GB GPUs, e.g. RTX PRO 6000 WS / H100 / H200):
          DP=16 (2 workers/GPU) + Multi-GPU CUDA MPS (with graceful fallback),
          Slot a (--reserve 51539607552) + Slot b (--reserve 1073741824),
          --kv 8 --rows 1024 --fuse conv,nv --slots 16 --queue 16 --context 262144
          (NO --drafts 64), GIZLANG_AI_GB=18, frpc poolCount=24 (384 <= 512).
    """
    ng = max(1, int(num_gpus))
    dp16 = is_high_vram_gpu(memory_mib, gpu_name)
    if dp16:
        return GpuDeployProfile(
            dp16=True,
            num_gpus=ng,
            workers_per_gpu=2,
            total_workers=ng * 2,
            kv=cfg.gizlang_kv_high_vram or "8",
            rows=cfg.gizlang_rows or DEFAULT_GIZLANG_ROWS,
            fuse=cfg.gizlang_fuse or DEFAULT_GIZLANG_FUSE,
            slots=cfg.gizlang_slots_dp16 or DEFAULT_GIZLANG_SLOTS_DP16,
            queue=cfg.gizlang_queue_dp16 or DEFAULT_GIZLANG_QUEUE_DP16,
            drafts=0,
            context=DEFAULT_CONTEXT,
            use_mps=True,
            pool_count=DEFAULT_POOL_COUNT_DP16,
            cache_gb_target=DEFAULT_GIZLANG_CACHE_GB_DP16,
            slot_a_reserve_bytes=DEFAULT_DP16_SLOT_A_RESERVE_BYTES,
            slot_b_reserve_bytes=DEFAULT_DP16_SLOT_B_RESERVE_BYTES,
        )
    return GpuDeployProfile(
        dp16=False,
        num_gpus=ng,
        workers_per_gpu=1,
        total_workers=ng,
        kv=cfg.gizlang_kv or "nv4",
        rows=cfg.gizlang_rows or DEFAULT_GIZLANG_ROWS,
        fuse=cfg.gizlang_fuse or DEFAULT_GIZLANG_FUSE,
        slots=cfg.gizlang_slots_5090 or DEFAULT_GIZLANG_SLOTS_DP8,
        queue=cfg.gizlang_queue_5090 or DEFAULT_GIZLANG_QUEUE_DP8,
        drafts=0,
        context=DEFAULT_CONTEXT,
        use_mps=False,
        pool_count=DEFAULT_POOL_COUNT_DP8,
        cache_gb_target=18,
        slot_a_reserve_bytes=None,
        slot_b_reserve_bytes=None,
    )


def build_worker_remote_ports(
    base_ports: Sequence[int],
    *,
    num_gpus: int,
    dp16: bool,
    slot_b_remote_base: int = DEFAULT_SLOT_B_REMOTE_BASE_PORT,
) -> tuple[int, ...]:
    """Build 8-port (DP=8) or 16-port (DP=16: Slot A base..base+7 + Slot B 30051..30058) remote port list."""
    ng = max(1, int(num_gpus))
    clean = [int(p) for p in base_ports]
    if len(clean) < ng:
        start_port = clean[0] if clean else 30011
        clean = [start_port + i for i in range(ng)]
    slot_a = tuple(clean[:ng])
    if not dp16:
        return slot_a
    if len(clean) >= ng * 2:
        slot_b = tuple(clean[ng : ng * 2])
    else:
        slot_b = tuple(int(slot_b_remote_base) + i for i in range(ng))
    return slot_a + slot_b


def generate_frpc_toml(
    *,
    vps_public_ip: str,
    frp_server_port: int,
    frp_token: str,
    proxy_prefix: str,
    remote_ports: Sequence[int],
    ssh_remote_port: int,
    dp16: bool = False,
    num_gpus: int | None = None,
    pool_count: int | None = None,
    slot_b_local_base: int = DEFAULT_SLOT_B_LOCAL_BASE_PORT,
    slot_b_remote_base: int = DEFAULT_SLOT_B_REMOTE_BASE_PORT,
) -> str:
    """
    Generate Direct-TLS frpc.toml for DP=8 (poolCount=48, 8 GPU proxies + SSH)
    or DP=16 (poolCount=24 -> 384<=512, 8 Slot-a + 8 Slot-b GPU proxies + SSH = 17 proxies).
    """
    inferred_dp16 = dp16 or (num_gpus is not None and len(remote_ports) == int(num_gpus) * 2)
    if inferred_dp16:
        ng = int(num_gpus) if num_gpus is not None else max(1, len(remote_ports) // 2 if len(remote_ports) >= 16 else len(remote_ports))
        all_ports = build_worker_remote_ports(
            remote_ports,
            num_gpus=ng,
            dp16=True,
            slot_b_remote_base=slot_b_remote_base,
        )
        slot_a_ports = all_ports[:ng]
        slot_b_ports = all_ports[ng : ng * 2]
        eff_pool_count = int(pool_count) if pool_count is not None else DEFAULT_POOL_COUNT_DP16
    else:
        ng = int(num_gpus) if num_gpus is not None else len(remote_ports)
        slot_a_ports = tuple(int(p) for p in remote_ports[:ng])
        slot_b_ports = ()
        eff_pool_count = int(pool_count) if pool_count is not None else DEFAULT_POOL_COUNT_DP8

    lines: list[str] = [
        f'serverAddr = "{vps_public_ip}"',
        f"serverPort = {frp_server_port}",
        "",
        'auth.method = "token"',
        f'auth.token = "{frp_token}"',
        "",
        "transport.tcpMux = false",
        "transport.tls.enable = true",
        f"transport.poolCount = {eff_pool_count}",
        "",
        "loginFailExit = false",
        "",
    ]
    for idx, rport in enumerate(slot_a_ports):
        lines.extend(
            [
                "[[proxies]]",
                f'name = "{proxy_prefix}-gpu{idx}"',
                'type = "tcp"',
                'localIP = "127.0.0.1"',
                f"localPort = {DEFAULT_LOCAL_BASE_PORT + idx}",
                f"remotePort = {rport}",
                "",
            ]
        )
    for idx, rport in enumerate(slot_b_ports):
        lines.extend(
            [
                "[[proxies]]",
                f'name = "{proxy_prefix}-gpu{idx}b"',
                'type = "tcp"',
                'localIP = "127.0.0.1"',
                f"localPort = {int(slot_b_local_base) + idx}",
                f"remotePort = {rport}",
                "",
            ]
        )
    lines.extend(
        [
            "[[proxies]]",
            f'name = "{proxy_prefix}-ssh"',
            'type = "tcp"',
            'localIP = "127.0.0.1"',
            "localPort = 22",
            f"remotePort = {ssh_remote_port}",
            "",
        ]
    )
    return "\n".join(lines)


def generate_run_frpc_sh() -> str:
    return textwrap.dedent(
        """\
        #!/usr/bin/env bash
        set -u
        LOCK_FILE="/var/run/frpc.lock"
        LOG_FILE="/var/log/frpc.log"
        mkdir -p /var/run /var/log

        exec 9>"${LOCK_FILE}"
        if ! flock -n 9; then
            exit 0
        fi

        while true; do
            echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting frpc supervisor..." >> "${LOG_FILE}"
            /opt/frp/frpc -c /opt/frp/frpc.toml >> "${LOG_FILE}" 2>&1
            rc=$?
            echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] frpc exited (rc=${rc}); restarting in 2s..." >> "${LOG_FILE}"
            sleep 2
        done
        """
    ).replace("\r\n", "\n")


_WARM_BACKUP_FLAG_UPGRADE_PY = """\
import os, re, shutil, subprocess, sys
from pathlib import Path

for raw_path in sys.argv[1:]:
    p = Path(raw_path)
    if not p.is_file():
        continue
    orig = p.read_text(encoding="utf-8", errors="replace")
    txt = orig.replace("\\r\\n", "\\n")

    # 1. Remove legacy --drafts 64 / disable DRAFTS=64 variable
    txt = re.sub(r"(?m)^([ \\t]*DRAFTS=)[1-9][0-9]*\\b", r"\\g<1>0", txt)
    txt = re.sub(r"[ \\t]+--drafts[ \\t]+64\\b", "", txt)
    txt = re.sub(r"(?m)^[ \\t]*--drafts[ \\t]+64[ \\t]*\\\\?[ \\t]*\\n", "", txt)

    # 2. Upgrade legacy --queue 0 -> --queue 32 (preserve explicit non-zero --queue 16 / --queue 32)
    txt = re.sub(r"--queue[ \\t]+0\\b", "--queue 32", txt)

    # 3. Ensure --rows 1024 and --fuse conv,nv are present on `ai serve` lines
    if "ai serve" in txt:
        has_rows = "--rows" in txt
        has_fuse = "--fuse" in txt
        if not has_rows or not has_fuse:
            lines = txt.splitlines(keepends=True)
            out_lines = []
            injected = False
            for line in lines:
                if not injected and "--kv" in line and not line.lstrip().startswith("#"):
                    if line.rstrip().endswith("\\\\"):
                        indent = line[: len(line) - len(line.lstrip())]
                        out_lines.append(line)
                        if not has_rows:
                            out_lines.append(f"{indent}--rows 1024 \\\\\\n")
                        if not has_fuse:
                            out_lines.append(f"{indent}--fuse conv,nv \\\\\\n")
                        injected = True
                        continue
                    else:
                        extra = []
                        if not has_rows:
                            extra.append("--rows 1024")
                        if not has_fuse:
                            extra.append("--fuse conv,nv")
                        extra_str = " ".join(extra)
                        line = re.sub(r"(--kv[ \\t]+\\S+)", rf"\\1 {extra_str}", line, count=1)
                        out_lines.append(line)
                        injected = True
                        continue
                out_lines.append(line)
            if injected:
                txt = "".join(out_lines)

    # 4. Upgrade legacy kill -0 stale-PID checks in launch_gpu.sh (prevents container-restart PID reuse skipping workers)
    legacy_pid_re = re.compile(
        r'(?m)^([ \\t]*)if \\[ -f "\\$?\\{?PID_FILE\\}?" \\] && kill -0 "\\$\\(cat "\\$?\\{?PID_FILE\\}?"\\)" 2>/dev/null; then\\n'
        r'[ \\t]*echo[^\\n]*\\n'
        r'[ \\t]*exit 0\\n'
        r'[ \\t]*fi\\n?'
    )
    if legacy_pid_re.search(txt):
        sq = chr(39)
        bs = chr(92)
        safe_pid_block = "\\n".join([
            'if [ -f "${PID_FILE}" ]; then',
            f'    OLD_PID="$(tr -dc {sq}0-9{sq} < "${{PID_FILE}}" 2>/dev/null || true)"',
            f'    if [ -n "${{OLD_PID}}" ] && [ "${{OLD_PID}}" != "$$" ] && [ -r "/proc/${{OLD_PID}}/cmdline" ] && tr {sq}{bs}0{sq} {sq} {sq} < "/proc/${{OLD_PID}}/cmdline" 2>/dev/null | grep -qE "giz.*--port[[:space:]]+${{PORT}}([[:space:]]|$)"; then',
            '        echo "[launch_gpu] port ${PORT} already running (verified pid=${OLD_PID}); skipping."',
            '        exit 0',
            '    else',
            '        echo "[launch_gpu] Removing stale PID file ${PID_FILE} (pid=${OLD_PID:-empty} dead or not giz --port ${PORT})."',
            '        rm -f "${PID_FILE}"',
            '    fi',
            'fi',
            'EXISTING_PID="$(pgrep -f "giz.*--port[[:space:]]+${PORT}([[:space:]]|$)" 2>/dev/null | grep -vx "$$" | head -n 1 || true)"',
            'if [ -n "${EXISTING_PID}" ]; then',
            f'    printf {sq}%s{bs}n{sq} "${{EXISTING_PID}}" > "${{PID_FILE}}"',
            '    echo "[launch_gpu] port ${PORT} already running (pgrep pid=${EXISTING_PID}); skipping."',
            '    exit 0',
            'fi',
            '',
        ])
        txt = legacy_pid_re.sub(lambda m: "".join((m.group(1) + ln if ln.strip() else ln) for ln in safe_pid_block.splitlines(keepends=True)), txt)

    if txt != orig:
        bak = p.with_name(p.name + ".bak.pre_maxtps_heal")
        if not bak.exists():
            shutil.copy2(p, bak)
        tmp = p.with_name(p.name + ".tmp.heal")
        tmp.write_text(txt, encoding="utf-8", newline="\\n")
        os.chmod(tmp, os.stat(p).st_mode & 0o777)
        chk = subprocess.run(["bash", "-n", str(tmp)], capture_output=True, text=True)
        if chk.returncode == 0:
            os.replace(tmp, p)
        else:
            try:
                tmp.unlink()
            except OSError:
                pass
"""


def build_giz_yes_heal_command() -> str:
    """
    Idempotent SSH self-heal & Max-TPS flag upgrade command for warm backups (e.g. #10000002):
    - Ensures /opt/giz-ai/bin/giz <-> /opt/giz-ai/bin/gizlang symlink
    - Injects `export GIZ_YES=1`, `export HOME=/root`, `unset PROFILE` into /opt/giz-ai/launch_gpu.sh & /root/onstart.sh if missing
    - Automatically strips legacy `--drafts 64` / `DRAFTS=64`, upgrades `--queue 0` -> `--queue 32`,
      and injects `--rows 1024 --fuse conv,nv` cleanly (validated with `bash -n` before replace!)
    - Runs non-interactive `GIZ_YES=1 HOME=/root /opt/giz-ai/bin/giz component add llm || true`
    - Ensures /opt/frp/run_frpc.sh is running and launches /root/onstart.sh -> /var/log/onstart-heal.log
    """
    head = textwrap.dedent(
        """\
        export GIZ_YES=1
        export HOME=/root
        unset PROFILE
        if [ -x /opt/giz-ai/bin/gizlang ] && [ ! -e /opt/giz-ai/bin/giz ]; then
            ln -sfn /opt/giz-ai/bin/gizlang /opt/giz-ai/bin/giz
        elif [ -x /opt/giz-ai/bin/giz ] && [ ! -e /opt/giz-ai/bin/gizlang ]; then
            ln -sfn /opt/giz-ai/bin/giz /opt/giz-ai/bin/gizlang
        fi
        for f in /opt/giz-ai/launch_gpu.sh /root/onstart.sh; do
            if [ -f "$f" ]; then
                grep -q 'GIZ_YES=1' "$f" || sed -i '2a export GIZ_YES=1\\nexport HOME=/root\\nunset PROFILE' "$f"
            fi
        done
        if command -v python3 >/dev/null 2>&1; then
            python3 - /opt/giz-ai/launch_gpu.sh /root/onstart.sh <<'PY_MAXTPS_HEAL'
        """
    ).replace("\r\n", "\n")
    tail = textwrap.dedent(
        """\
        PY_MAXTPS_HEAL
        fi
        if [ -x /opt/giz-ai/bin/giz ]; then
            GIZ_YES=1 HOME=/root /opt/giz-ai/bin/giz component add llm || true
        elif [ -x /opt/giz-ai/bin/gizlang ]; then
            GIZ_YES=1 HOME=/root /opt/giz-ai/bin/gizlang component add llm || true
        fi
        if [ -x /opt/frp/run_frpc.sh ] && [ -f /opt/frp/frpc.toml ] && ! pgrep -x frpc >/dev/null 2>&1; then
            (setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)
        fi
        for _pidf in /var/run/giz-gpu*.pid; do
            [ -f "${_pidf}" ] || continue
            _old_pid="$(tr -dc '0-9' < "${_pidf}" 2>/dev/null || true)"
            if [ -z "${_old_pid}" ] || [ ! -r "/proc/${_old_pid}/cmdline" ] || ! tr '\\0' ' ' < "/proc/${_old_pid}/cmdline" 2>/dev/null | grep -qE 'giz'; then
                echo "[heal] Removing stale PID file ${_pidf} (pid=${_old_pid:-empty} not a live giz process)."
                rm -f "${_pidf}"
            fi
        done
        (setsid env GIZ_YES=1 HOME=/root bash /root/onstart.sh </dev/null >/var/log/onstart-heal.log 2>&1 &)
        """
    ).replace("\r\n", "\n")
    return head + _WARM_BACKUP_FLAG_UPGRADE_PY + tail


_NUMA_TASKSET_PY_HELPER = """\
import os, subprocess, sys

gpu_idx = int(sys.argv[1])
slot = sys.argv[2].strip().lower()
workers_per_gpu = max(1, int(sys.argv[3]))
num_gpus = max(1, int(sys.argv[4]))
slot_ord = 1 if (workers_per_gpu > 1 and slot == "b") else 0

def parse_cpulist(spec: str) -> list[int]:
    out = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out

def format_cpulist(cpus: list[int]) -> str:
    if not cpus:
        return ""
    cpus = sorted(set(cpus))
    ranges = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)

gpu_numa = {}
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=5,
    )
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        g = int(parts[0])
        raw_bdf = parts[1].lower()
        bdf = raw_bdf[4:] if raw_bdf.startswith("00000000:") else raw_bdf
        node = 0
        for cand in (f"/sys/bus/pci/devices/{bdf}/numa_node", f"/sys/bus/pci/devices/{raw_bdf}/numa_node"):
            if os.path.isfile(cand):
                try:
                    val = int(open(cand).read().strip())
                    if val >= 0:
                        node = val
                        break
                except Exception:
                    pass
        gpu_numa[g] = node
except Exception:
    pass

if not gpu_numa:
    for g in range(num_gpus):
        gpu_numa[g] = 0

node = gpu_numa.get(gpu_idx, 0)
same_node_gpus = sorted(g for g, n in gpu_numa.items() if n == node)
if gpu_idx not in same_node_gpus:
    same_node_gpus.append(gpu_idx)
    same_node_gpus.sort()

rank_in_node = same_node_gpus.index(gpu_idx) * workers_per_gpu + slot_ord
workers_on_node = max(1, len(same_node_gpus) * workers_per_gpu)

try:
    allowed = sorted(os.sched_getaffinity(0))
except Exception:
    allowed = list(range(os.cpu_count() or 1))
allowed_set = set(allowed)

node_cpus = []
cpulist_path = f"/sys/devices/system/node/node{node}/cpulist"
if os.path.isfile(cpulist_path):
    try:
        node_cpus = [c for c in parse_cpulist(open(cpulist_path).read()) if c in allowed_set]
    except Exception:
        node_cpus = []
if not node_cpus:
    node_cpus = allowed

per_worker = min(12, max(1, len(node_cpus) // workers_on_node))
start = (rank_in_node * per_worker) % max(1, len(node_cpus))
chosen = [node_cpus[(start + i) % len(node_cpus)] for i in range(min(per_worker, len(node_cpus)))]
print(f"{node} {format_cpulist(chosen)}")
"""


def generate_launch_gpu_sh(
    *,
    num_gpus: int = 8,
    slots: int | None = None,
    queue: int | None = None,
    kv: str | None = None,
    rows: int = DEFAULT_GIZLANG_ROWS,
    fuse: str = DEFAULT_GIZLANG_FUSE,
    drafts: int = DEFAULT_GIZLANG_DRAFTS,
    context: int = DEFAULT_CONTEXT,
    memory_mib: int | None = None,
    gpu_name: str = "",
    dp16: bool | None = None,
    cache_gb: int | None = None,
) -> str:
    """
    Generate permanent, zero-secret, VRAM-aware Max-TPS /opt/giz-ai/launch_gpu.sh:
      - 32 GB GPUs (dp16=False / memory_mib < 75000):
          DP=8 (1 worker/GPU), --kv nv4 --rows 1024 --fuse conv,nv --slots 32 --queue 32
          --context 262144 (NO --drafts 64), GIZ_AI_API_KEY env-only, dynamic GIZLANG_AI_GB
          (~76% / 8, clamped 8..36), numactl --cpunodebind=$NODE taskset -c "$CPU_LIST".
      - >=80 GB GPUs (dp16=True / memory_mib >= 75000):
          DP=16 (2 workers/GPU) + Multi-GPU CUDA MPS (with graceful fallback),
          Slot a (--reserve 51539607552, :30001..08) + Slot b (--reserve 1073741824, :30051..58),
          --kv 8 --rows 1024 --fuse conv,nv --slots 16 --queue 16 --context 262144
          (NO --drafts 64), GIZLANG_AI_GB=18, 12-core disjoint numactl -> taskset.
    """
    use_dp16 = bool(dp16) if dp16 is not None else is_high_vram_gpu(memory_mib, gpu_name)
    eff_kv = (kv or ("8" if use_dp16 else "nv4")).strip()
    eff_slots = int(slots) if slots is not None else (DEFAULT_GIZLANG_SLOTS_DP16 if use_dp16 else DEFAULT_GIZLANG_SLOTS_DP8)
    eff_queue = int(queue) if queue is not None else (DEFAULT_GIZLANG_QUEUE_DP16 if use_dp16 else DEFAULT_GIZLANG_QUEUE_DP8)
    eff_rows = max(256, int(rows))
    eff_fuse = (fuse or DEFAULT_GIZLANG_FUSE).strip()
    eff_drafts = max(0, int(drafts))
    eff_context = max(4096, int(context))
    workers_per_gpu = 2 if use_dp16 else 1
    dp_label = num_gpus * workers_per_gpu
    eff_cache_gb = int(cache_gb) if cache_gb is not None else DEFAULT_GIZLANG_CACHE_GB_DP16

    if use_dp16:
        slot_and_port_block = textwrap.dedent(
            f"""\
            GPU_IDX="${{1:-0}}"
            SLOT="${{2:-a}}"
            NUM_GPUS={num_gpus}
            WORKERS_PER_GPU=2
            BASE_PORT_A={DEFAULT_LOCAL_BASE_PORT}
            BASE_PORT_B={DEFAULT_SLOT_B_LOCAL_BASE_PORT}
            RESERVE_A={DEFAULT_DP16_SLOT_A_RESERVE_BYTES}
            RESERVE_B={DEFAULT_DP16_SLOT_B_RESERVE_BYTES}
            case "${{SLOT}}" in
                a|A)
                    SLOT="a"
                    PORT=$(( BASE_PORT_A + GPU_IDX ))
                    RESERVE="${{RESERVE_A}}"
                    ;;
                b|B)
                    SLOT="b"
                    PORT=$(( BASE_PORT_B + GPU_IDX ))
                    RESERVE="${{RESERVE_B}}"
                    ;;
                *)
                    echo "[launch_gpu] ERROR: invalid slot '${{SLOT}}' (expected 'a' or 'b')" >&2
                    exit 2
                    ;;
            esac
            GPU_CACHE="${{CACHE_ROOT}}/gpu${{GPU_IDX}}${{SLOT}}"
            SLOT_TAG="${{SLOT}}"
            PID_FILE="/var/run/giz-gpu${{GPU_IDX}}${{SLOT}}.pid"
            """
        )
        cache_budget_block = textwrap.dedent(
            f"""\
            CACHE_GB={eff_cache_gb}
            SHM_GB="$(df -BG --output=size /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9')"
            if [ -n "${{SHM_GB}}" ] && [ "${{SHM_GB}}" -gt 0 ]; then
                SAFE_CAP=$(( (SHM_GB * 78) / (100 * NUM_GPUS * 2) ))
                [ "${{SAFE_CAP}}" -lt 4 ] && SAFE_CAP=4
                [ "${{CACHE_GB}}" -gt "${{SAFE_CAP}}" ] && CACHE_GB="${{SAFE_CAP}}"
            fi
            """
        )
        mps_block = textwrap.dedent(
            f"""\
            # Multi-GPU CUDA MPS attach with graceful fallback if MPS daemon is unavailable
            MPS_ENV=()
            MPS_PIPE_DIR="${{CUDA_MPS_PIPE_DIRECTORY:-{DEFAULT_CUDA_MPS_PIPE_DIR}}}"
            MPS_LOG_DIR="${{CUDA_MPS_LOG_DIRECTORY:-{DEFAULT_CUDA_MPS_LOG_DIR}}}"
            if pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1 && [ -d "${{MPS_PIPE_DIR}}" ]; then
                MPS_ENV=(CUDA_MPS_PIPE_DIRECTORY="${{MPS_PIPE_DIR}}" CUDA_MPS_LOG_DIRECTORY="${{MPS_LOG_DIR}}")
            else
                unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
            fi
            """
        )
        reserve_arg_line = '    --reserve "${RESERVE}" \\\n'
        mps_env_line = '    ${MPS_ENV[@]+"${MPS_ENV[@]}"} \\\n'
    else:
        slot_and_port_block = textwrap.dedent(
            f"""\
            GPU_IDX="${{1:-0}}"
            SLOT="a"
            NUM_GPUS={num_gpus}
            WORKERS_PER_GPU=1
            BASE_PORT={DEFAULT_LOCAL_BASE_PORT}
            PORT=$(( BASE_PORT + GPU_IDX ))
            GPU_CACHE="${{CACHE_ROOT}}/gpu${{GPU_IDX}}"
            SLOT_TAG=""
            PID_FILE="/var/run/giz-gpu${{GPU_IDX}}.pid"
            """
        )
        cache_budget_block = textwrap.dedent(
            """\
            # Dynamic GIZLANG_AI_GB (~76% of /dev/shm divided across NUM_GPUS, clamped 8..36)
            CACHE_GB=18
            SHM_GB="$(df -BG --output=size /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9')"
            if [ -n "${SHM_GB}" ] && [ "${SHM_GB}" -gt 0 ]; then
                CACHE_GB=$(( (SHM_GB * 76 + 50 * NUM_GPUS) / (100 * NUM_GPUS) ))
                [ "${CACHE_GB}" -lt 8 ] && CACHE_GB=8
                [ "${CACHE_GB}" -gt 36 ] && CACHE_GB=36
            fi
            """
        )
        mps_block = ""
        reserve_arg_line = ""
        mps_env_line = ""

    draft_block = ""
    draft_arg_line = ""
    if eff_drafts > 0:
        draft_block = f"DRAFTS={eff_drafts}\n"
        draft_arg_line = '    --drafts "${DRAFTS}" \\\n'

    header = textwrap.dedent(
        f"""\
        #!/usr/bin/env bash
        # Permanent VRAM-aware Max-TPS GizLang worker launcher (DP={dp_label}, non-interactive GIZ_YES=1)
        set -u
        export GIZ_YES=1
        export HOME=/root
        unset PROFILE

        MODEL_ALIAS="{DEFAULT_MODEL_REPO}"
        MODELS_ROOT="{DEFAULT_MODELS_ROOT}"
        MODEL_DIR="{DEFAULT_MODEL_DIR}"
        API_KEY_FILE="{DEFAULT_POD_API_KEY_PATH}"
        CACHE_ROOT="{DEFAULT_SHM_CACHE_ROOT}"
        PERSISTENT_TUNE_DIR="{DEFAULT_PERSISTENT_TUNE_DIR}"
        SLOTS={eff_slots}
        QUEUE={eff_queue}
        KV="{eff_kv}"
        ROWS={eff_rows}
        FUSE="{eff_fuse}"
        CONTEXT={eff_context}
        """
    )

    body = (
        header
        + draft_block
        + "\n"
        + slot_and_port_block
        + "\n"
        + textwrap.dedent(
            f"""\
            mkdir -p "${{CACHE_ROOT}}/weights" "${{CACHE_ROOT}}/tune" "${{PERSISTENT_TUNE_DIR}}" "${{GPU_CACHE}}" /var/run
            ln -sfn "${{CACHE_ROOT}}/weights" "${{GPU_CACHE}}/weights"
            ln -sfn "${{CACHE_ROOT}}/tune" "${{GPU_CACHE}}/tune"

            # Guard against stale PID reuse across container restarts:
            # verify /proc/<pid>/cmdline matches this exact giz worker AND --port before trusting PID_FILE.
            if [ -f "${{PID_FILE}}" ]; then
                OLD_PID="$(tr -dc '0-9' < "${{PID_FILE}}" 2>/dev/null || true)"
                if [ -n "${{OLD_PID}}" ] && [ "${{OLD_PID}}" != "$$" ] && [ -r "/proc/${{OLD_PID}}/cmdline" ] \\
                    && tr '\\0' ' ' < "/proc/${{OLD_PID}}/cmdline" 2>/dev/null | grep -qE "giz.*--port[[:space:]]+${{PORT}}([[:space:]]|$)"; then
                    echo "[launch_gpu] GPU ${{GPU_IDX}}${{SLOT_TAG}} (:${{PORT}}) already running (verified pid=${{OLD_PID}}); skipping."
                    exit 0
                else
                    echo "[launch_gpu] Removing stale PID file ${{PID_FILE}} (pid=${{OLD_PID:-empty}} is dead or does not match giz --port ${{PORT}})."
                    rm -f "${{PID_FILE}}"
                fi
            fi

            # Fallback pgrep guard so a live worker on this exact port is never double-launched even if PID_FILE is missing
            EXISTING_PID="$(pgrep -f "giz.*--port[[:space:]]+${{PORT}}([[:space:]]|$)" 2>/dev/null | grep -vx "$$" | head -n 1 || true)"
            if [ -n "${{EXISTING_PID}}" ]; then
                printf '%s\\n' "${{EXISTING_PID}}" > "${{PID_FILE}}"
                echo "[launch_gpu] GPU ${{GPU_IDX}}${{SLOT_TAG}} (:${{PORT}}) already running (pgrep pid=${{EXISTING_PID}}); skipping."
                exit 0
            fi

            if [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" ] && [ ! -e "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ]; then
                ln -sfn "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz"
            elif [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ] && [ ! -e "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" ]; then
                ln -sfn "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang"
            fi

            GIZ_BIN="{DEFAULT_GIZ_INSTALL_DIR}/bin/giz"
            if [ ! -x "${{GIZ_BIN}}" ] && [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" ]; then
                GIZ_BIN="{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang"
            elif [ ! -x "${{GIZ_BIN}}" ] && [ -x "{DEFAULT_GIZ_INSTALL_DIR}/giz" ]; then
                GIZ_BIN="{DEFAULT_GIZ_INSTALL_DIR}/giz"
            fi

            GIZ_YES=1 HOME=/root "${{GIZ_BIN}}" component add llm || true

            API_KEY="$(tr -d '\\r\\n' < "${{API_KEY_FILE}}")"

            """
        )
        + cache_budget_block
        + "\n"
        + mps_block
        + textwrap.dedent(
            """\
            # Compute GPU NUMA node + disjoint physical CPU slice (up to 12 cores/worker)
            NODE="0"
            CPU_LIST=""
            if command -v python3 >/dev/null 2>&1; then
                read -r NODE CPU_LIST < <(
                    python3 - "${GPU_IDX}" "${SLOT}" "${WORKERS_PER_GPU}" "${NUM_GPUS}" <<'PY_NUMA_PIN' 2>/dev/null || echo "0 "
            """
        )
        + _NUMA_TASKSET_PY_HELPER
        + textwrap.dedent(
            """\
            PY_NUMA_PIN
                )
            fi
            NODE="${NODE:-0}"

            # CRITICAL: taskset MUST come AFTER numactl so numactl does not overwrite CPU_LIST!
            PIN_CMD=()
            if command -v numactl >/dev/null 2>&1 && numactl --cpunodebind="${NODE}" true >/dev/null 2>&1; then
                PIN_CMD=(numactl --cpunodebind="${NODE}")
            fi
            if [ -n "${CPU_LIST}" ] && command -v taskset >/dev/null 2>&1; then
                if ${PIN_CMD[@]+"${PIN_CMD[@]}"} taskset -c "${CPU_LIST}" true >/dev/null 2>&1; then
                    PIN_CMD+=(taskset -c "${CPU_LIST}")
                fi
            fi

            printf '%s\\n' "$$" > "${PID_FILE}"

            exec env \\
                GIZ_YES=1 \\
                HOME=/root \\
                CUDA_VISIBLE_DEVICES="${GPU_IDX}" \\
                GIZ_AI_API_KEY="${API_KEY}" \\
                GIZLANG_MODELS="${MODELS_ROOT}" \\
                GIZLANG_CACHE="${GPU_CACHE}" \\
                GIZLANG_AI_GB="${CACHE_GB}" \\
            """
        )
        + mps_env_line
        + textwrap.dedent(
            """\
                ${PIN_CMD[@]+"${PIN_CMD[@]}"} \\
                "${GIZ_BIN}" ai serve \\
                --host 127.0.0.1 \\
                --port "${PORT}" \\
            """
        )
        + reserve_arg_line
        + textwrap.dedent(
            """\
                --slots "${SLOTS}" \\
                --queue "${QUEUE}" \\
                --kv "${KV}" \\
                --rows "${ROWS}" \\
                --fuse "${FUSE}" \\
            """
        )
        + draft_arg_line
        + textwrap.dedent(
            """\
                --context "${CONTEXT}" \\
                "${MODEL_ALIAS}=${MODEL_DIR}"
            """
        )
    )
    return body.replace("\r\n", "\n")


def generate_onstart_sh(
    *,
    num_gpus: int = 8,
    slots: int | None = None,
    queue: int | None = None,
    kv: str | None = None,
    rows: int = DEFAULT_GIZLANG_ROWS,
    fuse: str = DEFAULT_GIZLANG_FUSE,
    drafts: int = DEFAULT_GIZLANG_DRAFTS,
    context: int = DEFAULT_CONTEXT,
    memory_mib: int | None = None,
    gpu_name: str = "",
    dp16: bool | None = None,
    cache_gb: int | None = None,
) -> str:
    """
    Generate permanent, zero-secret, idempotent VRAM-aware /root/onstart.sh:
      - Delegates worker execution to /opt/giz-ai/launch_gpu.sh (single source of truth).
      - DP=8 (32 GB GPUs): warms GPU 0 if .tune missing -> persists .tune -> launches GPUs 1..7.
      - DP=16 (>=80 GB GPUs): starts Multi-GPU CUDA MPS (nvidia-cuda-mps-control -d with
        graceful fallback) -> two-stage ordered boot: Stage 1 Slot A 8/8 ready:true ->
        Stage 2 Slot B 8/8 ready:true (strictly preventing concurrent VRAM races).
    """
    use_dp16 = bool(dp16) if dp16 is not None else is_high_vram_gpu(memory_mib, gpu_name)
    eff_kv = (kv or ("8" if use_dp16 else "nv4")).strip()
    eff_slots = int(slots) if slots is not None else (DEFAULT_GIZLANG_SLOTS_DP16 if use_dp16 else DEFAULT_GIZLANG_SLOTS_DP8)
    eff_queue = int(queue) if queue is not None else (DEFAULT_GIZLANG_QUEUE_DP16 if use_dp16 else DEFAULT_GIZLANG_QUEUE_DP8)
    eff_rows = max(256, int(rows))
    eff_fuse = (fuse or DEFAULT_GIZLANG_FUSE).strip()
    eff_context = max(4096, int(context))
    dp_label = num_gpus * (2 if use_dp16 else 1)

    common_header = textwrap.dedent(
        f"""\
        #!/usr/bin/env bash
        # Permanent idempotent VRAM-aware Max-TPS GizLang DP={dp_label} + Direct TLS FRP recovery script
        set -u
        export GIZ_YES=1
        export HOME=/root
        unset PROFILE

        NUM_GPUS={num_gpus}
        MODEL_ALIAS="{DEFAULT_MODEL_REPO}"
        MODELS_ROOT="{DEFAULT_MODELS_ROOT}"
        MODEL_DIR="{DEFAULT_MODEL_DIR}"
        API_KEY_FILE="{DEFAULT_POD_API_KEY_PATH}"
        CACHE_ROOT="{DEFAULT_SHM_CACHE_ROOT}"
        PERSISTENT_TUNE_DIR="{DEFAULT_PERSISTENT_TUNE_DIR}"
        LAUNCH_GPU="{DEFAULT_GIZ_INSTALL_DIR}/launch_gpu.sh"
        LOG_DIR="/var/log/giz"
        BASE_PORT_A={DEFAULT_LOCAL_BASE_PORT}
        BASE_PORT_B={DEFAULT_SLOT_B_LOCAL_BASE_PORT}
        SLOTS={eff_slots}
        QUEUE={eff_queue}
        KV="{eff_kv}"
        ROWS={eff_rows}
        FUSE="{eff_fuse}"
        CONTEXT={eff_context}

        mkdir -p "${{LOG_DIR}}" "${{CACHE_ROOT}}/weights" "${{CACHE_ROOT}}/tune" "${{PERSISTENT_TUNE_DIR}}" /var/log /var/run

        # Belt-and-suspenders: clean stale /var/run/giz-gpu*.pid files left on container overlay across restarts
        # (Docker reuses low PIDs; never keep a PID file unless /proc/<pid>/cmdline matches a live giz worker)
        for _pidf in /var/run/giz-gpu*.pid; do
            [ -f "${{_pidf}}" ] || continue
            _old_pid="$(tr -dc '0-9' < "${{_pidf}}" 2>/dev/null || true)"
            _expected_pat='giz'
            _bname="$(basename "${{_pidf}}")"
            if [[ "${{_bname}}" =~ ^giz-gpu([0-9]+)([ab]?)\\.pid$ ]]; then
                _gidx="${{BASH_REMATCH[1]}}"
                _gslot="${{BASH_REMATCH[2]}}"
                if [ "${{_gslot}}" = "b" ]; then
                    _exp_port=$(( BASE_PORT_B + 10#${{_gidx}} ))
                else
                    _exp_port=$(( BASE_PORT_A + 10#${{_gidx}} ))
                fi
                _expected_pat="giz.*--port[[:space:]]+${{_exp_port}}([[:space:]]|$)"
            fi
            if [ -z "${{_old_pid}}" ] || [ ! -r "/proc/${{_old_pid}}/cmdline" ] \\
                || ! tr '\\0' ' ' < "/proc/${{_old_pid}}/cmdline" 2>/dev/null | grep -qE "${{_expected_pat}}"; then
                echo "[onstart] Removing stale PID file ${{_pidf}} (pid=${{_old_pid:-empty}} not matching ${{_expected_pat}})."
                rm -f "${{_pidf}}"
            fi
        done

        if [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" ] && [ ! -e "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ]; then
            ln -sfn "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz"
        elif [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ] && [ ! -e "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" ]; then
            ln -sfn "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang"
        fi

        GIZ_BIN=""
        if [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ]; then
            GIZ_BIN="{DEFAULT_GIZ_INSTALL_DIR}/bin/giz"
        elif [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" ]; then
            GIZ_BIN="{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang"
        elif [ -x "{DEFAULT_GIZ_INSTALL_DIR}/giz" ]; then
            GIZ_BIN="{DEFAULT_GIZ_INSTALL_DIR}/giz"
        elif command -v giz >/dev/null 2>&1; then
            GIZ_BIN="$(command -v giz)"
        else
            echo "[onstart] ERROR: giz/gizlang binary not found" >&2
            exit 1
        fi

        GIZ_YES=1 HOME=/root "${{GIZ_BIN}}" component add llm || true

        if [ ! -f "${{API_KEY_FILE}}" ]; then
            echo "[onstart] ERROR: missing ${{API_KEY_FILE}}" >&2
            exit 1
        fi
        API_KEY="$(tr -d '\\r\\n' < "${{API_KEY_FILE}}")"

        if [ ! -x "${{LAUNCH_GPU}}" ]; then
            echo "[onstart] ERROR: missing executable ${{LAUNCH_GPU}}" >&2
            exit 1
        fi

        # Ensure sshd and flock-guarded FRP supervisor are alive immediately (detached via setsid!)
        if ! pgrep -x sshd >/dev/null 2>&1; then
            (service ssh start || /usr/sbin/sshd) >/dev/null 2>&1 || true
        fi
        if [ -x /opt/frp/run_frpc.sh ] && [ -f /opt/frp/frpc.toml ]; then
            (setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)
        fi

        # Restore persistent kernel .tune files into /dev/shm cache after container restart
        if compgen -G "${{PERSISTENT_TUNE_DIR}}/*.tune" >/dev/null 2>&1; then
            cp -au "${{PERSISTENT_TUNE_DIR}}"/*.tune "${{CACHE_ROOT}}/tune/" 2>/dev/null || true
        fi

        persist_tune_files() {{
            mkdir -p "${{PERSISTENT_TUNE_DIR}}" "${{CACHE_ROOT}}/tune"
            local f bname
            for search_dir in "${{MODEL_DIR}}/tune" "${{CACHE_ROOT}}/tune" "${{CACHE_ROOT}}/gpu0" "${{CACHE_ROOT}}/gpu0a" "${{MODEL_DIR}}"; do
                [ -d "${{search_dir}}" ] || continue
                while IFS= read -r -d '' f; do
                    bname="$(basename "${{f}}")"
                    [ "${{f}}" != "${{PERSISTENT_TUNE_DIR}}/${{bname}}" ] && cp -au "${{f}}" "${{PERSISTENT_TUNE_DIR}}/${{bname}}" 2>/dev/null || true
                    [ "${{f}}" != "${{CACHE_ROOT}}/tune/${{bname}}" ] && cp -au "${{f}}" "${{CACHE_ROOT}}/tune/${{bname}}" 2>/dev/null || true
                done < <(find "${{search_dir}}" -maxdepth 3 -type f -name '*.tune' -print0 2>/dev/null || true)
            done
        }}

        port_is_ready() {{
            local port="$1"
            local body
            body="$(curl -fsS --max-time 3 "http://127.0.0.1:${{port}}/health" 2>/dev/null || true)"
            if [ -n "${{body}}" ]; then
                if printf '%s' "${{body}}" | grep -Eq '"ready"[[:space:]]*:[[:space:]]*true'; then
                    return 0
                fi
                if printf '%s' "${{body}}" | grep -Eq '"ready"[[:space:]]*:[[:space:]]*false'; then
                    return 1
                fi
                return 0
            fi
            curl -fsS --max-time 3 -H "Authorization: Bearer ${{API_KEY}}" "http://127.0.0.1:${{port}}/v1/models" >/dev/null 2>&1 && return 0
            return 1
        }}

        port_is_listening() {{
            local port="$1"
            pgrep -f "giz.*--port[[:space:]]+${{port}}([[:space:]]|$)" 2>/dev/null | grep -vx "$$" | grep -q . && return 0
            if command -v ss >/dev/null 2>&1; then
                ss -H -ltn "sport = :${{port}}" 2>/dev/null | grep -q . && return 0
            fi
            port_is_ready "${{port}}"
        }}

        wait_for_port_ready() {{
            local port="$1"
            local timeout_sec="${{2:-240}}"
            local deadline=$(( $(date +%s) + timeout_sec ))
            while [ "$(date +%s)" -lt "${{deadline}}" ]; do
                if port_is_ready "${{port}}"; then
                    return 0
                fi
                sleep 2
            done
            return 1
        }}

        persist_tune_files
        HAS_TUNE=0
        if compgen -G "${{PERSISTENT_TUNE_DIR}}/*.tune" >/dev/null 2>&1 \\
           || compgen -G "${{MODEL_DIR}}/tune/*.tune" >/dev/null 2>&1 \\
           || compgen -G "${{CACHE_ROOT}}/tune/*.tune" >/dev/null 2>&1; then
            HAS_TUNE=1
        fi
        """
    )

    if use_dp16:
        boot_body = textwrap.dedent(
            f"""\
            # Start Multi-GPU CUDA MPS daemon (check live process, NEVER stale socket file alone!)
            export CUDA_MPS_PIPE_DIRECTORY="{DEFAULT_CUDA_MPS_PIPE_DIR}"
            export CUDA_MPS_LOG_DIRECTORY="{DEFAULT_CUDA_MPS_LOG_DIR}"
            MPS_ENABLED=0
            if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
                if ! pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1; then
                    rm -rf "${{CUDA_MPS_PIPE_DIRECTORY}}" "${{CUDA_MPS_LOG_DIRECTORY}}"
                    mkdir -p "${{CUDA_MPS_PIPE_DIRECTORY}}" "${{CUDA_MPS_LOG_DIRECTORY}}"
                    env CUDA_MPS_PIPE_DIRECTORY="${{CUDA_MPS_PIPE_DIRECTORY}}" \\
                        CUDA_MPS_LOG_DIRECTORY="${{CUDA_MPS_LOG_DIRECTORY}}" \\
                        nvidia-cuda-mps-control -d >/dev/null 2>&1 || true
                    sleep 1
                fi
                if pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1; then
                    MPS_ENABLED=1
                    echo "[onstart] Multi-GPU CUDA MPS daemon active (${{CUDA_MPS_PIPE_DIRECTORY}})."
                fi
            fi
            if [ "${{MPS_ENABLED}}" -eq 0 ]; then
                echo "[onstart] WARNING: Multi-GPU CUDA MPS unavailable; falling back gracefully to standard CUDA sharing." >&2
                unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
            fi

            start_dp16_worker() {{
                local idx="$1"
                local slot="$2"
                local port
                if [ "${{slot}}" = "a" ]; then
                    port=$(( BASE_PORT_A + idx ))
                else
                    port=$(( BASE_PORT_B + idx ))
                fi
                local log_file="${{LOG_DIR}}/gpu${{idx}}${{slot}}.log"
                if port_is_listening "${{port}}"; then
                    echo "[onstart] GPU ${{idx}}${{slot}} (:${{port}}) already running; skipping."
                    return 0
                fi
                echo "[onstart] Launching GPU ${{idx}}${{slot}} on 127.0.0.1:${{port}} (DP={dp_label} kv=${{KV}} rows=${{ROWS}} fuse=${{FUSE}} slots=${{SLOTS}} queue=${{QUEUE}} MPS=${{MPS_ENABLED}})..."
                (setsid "${{LAUNCH_GPU}}" "${{idx}}" "${{slot}}" </dev/null >>"${{log_file}}" 2>&1 &)
            }}

            # Stage 1 (Ordered Boot): Boot ALL Slot A workers (30001..30008, --reserve 51539607552)
            # and wait via explicit PIDs (NEVER bare wait!) until Slot A finishes BEFORE launching Slot B!
            echo "[onstart] Stage 1/2: Booting Slot A workers (0..$((NUM_GPUS - 1)))..."
            start_dp16_worker 0 a
            if [ "${{HAS_TUNE}}" -eq 0 ] && [ "${{NUM_GPUS}}" -gt 1 ]; then
                echo "[onstart] Waiting for GPU 0a warmup so fused .tune cache is compiled once..."
                wait_for_port_ready "${{BASE_PORT_A}}" 300 || echo "[onstart] WARNING: GPU 0a warmup timed out; continuing." >&2
                persist_tune_files
            fi
            for (( i=1; i<NUM_GPUS; i++ )); do
                start_dp16_worker "${{i}}" a
            done

            PIDS=()
            for (( i=0; i<NUM_GPUS; i++ )); do
                (wait_for_port_ready "$(( BASE_PORT_A + i ))" 300) &
                PIDS+=($!)
            done
            if [ "${{#PIDS[@]}}" -gt 0 ]; then
                wait "${{PIDS[@]}}" || true
            fi

            READY_A=0
            for (( i=0; i<NUM_GPUS; i++ )); do
                p=$(( BASE_PORT_A + i ))
                if port_is_ready "${{p}}"; then
                    READY_A=$(( READY_A + 1 ))
                else
                    echo "[onstart] WARNING: Slot A GPU ${{i}} (:${{p}}) did not reach ready:true within 300s." >&2
                fi
            done
            persist_tune_files
            echo "[onstart] Stage 1/2 complete: Slot A ready ${{READY_A}}/${{NUM_GPUS}}."

            # Stage 2 (Ordered Boot): Launch Slot B workers (30051..30058, --reserve 1073741824)
            # strictly on GPUs whose Slot A is already ready:true (zero VRAM reservation race!)
            echo "[onstart] Stage 2/2: Booting Slot B workers (0..$((NUM_GPUS - 1)))..."
            for (( i=0; i<NUM_GPUS; i++ )); do
                pa=$(( BASE_PORT_A + i ))
                if port_is_ready "${{pa}}"; then
                    start_dp16_worker "${{i}}" b
                else
                    echo "[onstart] Skipping Slot B on GPU ${{i}}: Slot A (:${{pa}}) not ready." >&2
                fi
            done

            PIDS=()
            for (( i=0; i<NUM_GPUS; i++ )); do
                (wait_for_port_ready "$(( BASE_PORT_B + i ))" 300) &
                PIDS+=($!)
            done
            if [ "${{#PIDS[@]}}" -gt 0 ]; then
                wait "${{PIDS[@]}}" || true
            fi

            READY_B=0
            for (( i=0; i<NUM_GPUS; i++ )); do
                pb=$(( BASE_PORT_B + i ))
                if port_is_ready "${{pb}}"; then
                    READY_B=$(( READY_B + 1 ))
                else
                    echo "[onstart] WARNING: Slot B GPU ${{i}} (:${{pb}}) did not reach ready:true within 300s." >&2
                fi
            done
            persist_tune_files
            echo "[onstart] Gizlang DP={dp_label} workers ready: Slot A=${{READY_A}}/${{NUM_GPUS}}, Slot B=${{READY_B}}/${{NUM_GPUS}}, Total=$(( READY_A + READY_B ))/{dp_label} (MPS=${{MPS_ENABLED}})"
            """
        )
    else:
        boot_body = textwrap.dedent(
            f"""\
            start_gpu_worker() {{
                local idx="$1"
                local port=$(( BASE_PORT_A + idx ))
                local log_file="${{LOG_DIR}}/gpu${{idx}}.log"
                if port_is_listening "${{port}}"; then
                    echo "[onstart] GPU ${{idx}} (:${{port}}) already running; skipping."
                    return 0
                fi
                echo "[onstart] Launching GPU ${{idx}} on 127.0.0.1:${{port}} (DP={dp_label} kv=${{KV}} rows=${{ROWS}} fuse=${{FUSE}} slots=${{SLOTS}} queue=${{QUEUE}})..."
                (setsid "${{LAUNCH_GPU}}" "${{idx}}" </dev/null >>"${{log_file}}" 2>&1 &)
            }}

            start_gpu_worker 0
            if [ "${{HAS_TUNE}}" -eq 0 ] && [ "${{NUM_GPUS}}" -gt 1 ]; then
                echo "[onstart] Waiting for GPU 0 warmup so fused .tune cache is created once..."
                wait_for_port_ready "${{BASE_PORT_A}}" 300 || echo "[onstart] WARNING: GPU 0 health wait timed out; continuing." >&2
                persist_tune_files
            fi

            for (( i=1; i<NUM_GPUS; i++ )); do
                start_gpu_worker "${{i}}"
            done

            PIDS=()
            for (( i=0; i<NUM_GPUS; i++ )); do
                (wait_for_port_ready "$(( BASE_PORT_A + i ))" 240) &
                PIDS+=($!)
            done
            if [ "${{#PIDS[@]}}" -gt 0 ]; then
                wait "${{PIDS[@]}}" || true
            fi

            HEALTHY=0
            for (( i=0; i<NUM_GPUS; i++ )); do
                p=$(( BASE_PORT_A + i ))
                if port_is_ready "${{p}}"; then
                    HEALTHY=$(( HEALTHY + 1 ))
                fi
            done
            persist_tune_files
            echo "[onstart] Gizlang DP={dp_label} workers ready: ${{HEALTHY}}/${{NUM_GPUS}}"
            """
        )

    return (common_header + "\n" + boot_body).replace("\r\n", "\n")


def patch_bidder_unit_content(
    existing_unit: str | None,
    *,
    instance_id: int,
    gpu_name: str,
    remote_ports: Sequence[int],
    ssh_remote_port: int,
    direct_host: str | None,
    direct_port: int | None,
    proxy_host: str | None,
    proxy_port: int | None,
    bounds: Mapping[str, float],
    ssh_key_path: str,
    api_key_path: str = DEFAULT_API_KEY_PATH,
    state_file: str = DEFAULT_BIDDER_STATE,
    num_gpus: int | None = None,
) -> str:
    """Generate clean updated vast-dynamic-bidder-pod4.service content."""
    urls_csv = ",".join(f"http://127.0.0.1:{p}" for p in remote_ports)

    working_dir = "/opt/vast-bidder"
    env_file = "/opt/vast-bidder/.env"
    if existing_unit:
        m_wd = re.search(r"^WorkingDirectory=(.+)$", existing_unit, flags=re.M)
        if m_wd:
            working_dir = m_wd.group(1).strip()
        m_ef = re.search(r"^EnvironmentFile=(.+)$", existing_unit, flags=re.M)
        if m_ef:
            env_file = m_ef.group(1).strip()

    base_ssh = (
        f"ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=no "
        f"-i {ssh_key_path}"
    )
    tunnel_cmd = f"{base_ssh} -p {ssh_remote_port} root@127.0.0.1 'bash /root/onstart.sh'"
    fb_host, fb_port = (
        (direct_host, direct_port)
        if (direct_host and direct_port)
        else (proxy_host, proxy_port)
    )
    if fb_host and fb_port:
        fb_cmd = (
            f"ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no "
            f"-i {ssh_key_path} -p {fb_port} root@{fb_host} 'bash /root/onstart.sh'"
        )
        recovery_cmd = f"{tunnel_cmd} || {fb_cmd}"
    else:
        recovery_cmd = tunnel_cmd

    escaped_recovery = recovery_cmd.replace('"', '\\"')
    exec_start = (
        f"/usr/bin/python3 /opt/vast-bidder/vast_dynamic_bidder.py "
        f"--instance-id {instance_id} "
        f"--sglang-urls {urls_csv} "
        f"--sglang-health-urls {urls_csv} "
        f"--sglang-api-key-file {api_key_path} "
        f"--sglang-timeout 5.0 "
        f"--sglang-health-timeout 15.0 "
        f"--recovery-fail-threshold 3 "
        f"--newapi-db {DEFAULT_NEWAPI_DB} "
        f"--idle-bid {bounds['idle_bid']:.2f} "
        f"--active-bid {bounds['active_bid']:.2f} "
        f"--peak-bid {bounds['peak_bid']:.2f} "
        f"--max-bid {bounds['max_bid']:.2f} "
        f"--hold-cap-in-office-hours "
        f"--office-idle-minutes 20 "
        f"--low-credit-warn 10.0 "
        f"--state-file {state_file} "
        f'--recovery-ssh-cmd "{escaped_recovery}"'
    )

    desc_gpu = gpu_name or "GPU"
    gpu_count_label = int(num_gpus) if num_gpus else len(remote_ports)
    return textwrap.dedent(
        f"""\
        [Unit]
        Description=Vast.ai Dynamic Interruptible Bid Controller (#{instance_id}, {gpu_count_label}x {desc_gpu} DP={len(remote_ports)})
        After=network-online.target sglang-sticky-proxy.service
        Wants=network-online.target

        [Service]
        Type=simple
        WorkingDirectory={working_dir}
        EnvironmentFile={env_file}
        ExecStart={exec_start}
        Restart=always
        RestartSec=10
        StandardOutput=journal
        StandardError=journal

        [Install]
        WantedBy=multi-user.target
        """
    ).replace("\r\n", "\n")


# =============================================================================
# Live Infrastructure Clients (Vast API, Proxy Probe, SSH/SCP, Systemd)
# =============================================================================


class VastApiClient:
    """Stdlib-only Vast.ai REST API client."""

    def __init__(
        self,
        api_key: str,
        api_base: str = DEFAULT_VAST_API_BASE,
        timeout: float = 20.0,
    ) -> None:
        if not api_key:
            raise ValueError("VAST_API_KEY must be provided via environment.")
        self._api_key = api_key
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        retries: int = 2,
    ) -> Any:
        url = f"{self._api_base}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "vast-auto-failover/1.0",
        }
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        attempt = 0
        while True:
            req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace").strip()
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                if exc.code in (429, 502, 503, 504) and attempt < retries:
                    attempt += 1
                    time.sleep(min(6.0, float(2 ** attempt)))
                    continue
                raise VastApiError(
                    f"Vast API {method} {path} HTTP {exc.code}: {err_body}",
                    status_code=exc.code,
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                if attempt < retries:
                    attempt += 1
                    time.sleep(min(6.0, float(2 ** attempt)))
                    continue
                raise VastApiError(f"Vast API {method} {path} failed: {exc}") from None

    @staticmethod
    def parse_instance_item(item: Mapping[str, Any]) -> VastInstanceInfo:
        direct_port: int | None = None
        ports = item.get("ports")
        if isinstance(ports, Mapping):
            tcp22 = ports.get("22/tcp")
            if isinstance(tcp22, list) and tcp22 and isinstance(tcp22[0], Mapping):
                direct_port = _to_int_opt(tcp22[0].get("HostPort"))
        if direct_port is None:
            direct_port = _to_int_opt(item.get("direct_port_start"))

        actual = str(item.get("actual_status") or "").strip().lower()
        cur = str(item.get("cur_state") or actual or "").strip().lower()
        raw_gpu_ram = _to_float_opt(item.get("gpu_ram"))
        gpu_ram_mib: int | None = None
        if raw_gpu_ram is not None and raw_gpu_ram > 0:
            gpu_ram_mib = int(round(raw_gpu_ram * 1024.0)) if raw_gpu_ram < 1024.0 else int(round(raw_gpu_ram))
        return VastInstanceInfo(
            instance_id=_to_int(item.get("id"), 0),
            actual_status=actual,
            cur_state=cur,
            intended_status=str(item.get("intended_status") or "").strip().lower(),
            gpu_name=str(item.get("gpu_name") or "").strip(),
            num_gpus=max(1, _to_int(item.get("num_gpus"), 1)),
            machine_id=_to_int_opt(item.get("machine_id")),
            dph_base=_to_float(item.get("dph_base"), 0.0),
            dph_total=_to_float(item.get("dph_total"), 0.0),
            min_bid=_to_float_opt(item.get("min_bid")),
            is_bid=bool(item.get("is_bid", True)),
            public_ipaddr=str(item.get("public_ipaddr") or "").strip(),
            direct_ssh_port=direct_port,
            ssh_host=str(item.get("ssh_host") or "").strip(),
            ssh_port=_to_int_opt(item.get("ssh_port")),
            geolocation=str(item.get("geolocation") or "").strip(),
            status_msg=str(item.get("status_msg") or "").strip(),
            gpu_ram_mib=gpu_ram_mib,
        )

    def list_instances(self) -> dict[int, VastInstanceInfo]:
        data = self._request_json("GET", "/api/v1/instances/", retries=2)
        items = (
            data.get("instances", [])
            if isinstance(data, dict)
            else (data if isinstance(data, list) else [])
        )
        out: dict[int, VastInstanceInfo] = {}
        for item in items:
            if isinstance(item, Mapping):
                info = self.parse_instance_item(item)
                if info.instance_id > 0:
                    out[info.instance_id] = info
        return out

    def get_instance(self, instance_id: int) -> VastInstanceInfo | None:
        return self.list_instances().get(instance_id)

    def get_machine_bundles(self, machine_id: int) -> list[dict[str, Any]]:
        """Query all current bid offers for a specific machine_id via POST /api/v0/bundles/."""
        payload = {
            "machine_id": {"eq": int(machine_id)},
            "type": "bid",
            "order": [["min_bid", "asc"]],
            "limit": 64,
        }
        data = self._request_json("POST", "/api/v0/bundles/", payload=payload, retries=1)
        raw_offers = (
            data.get("offers", [])
            if isinstance(data, dict)
            else (data if isinstance(data, list) else [])
        )
        return [o for o in raw_offers if isinstance(o, dict)]

    def get_machine_host_min(self, inst: VastInstanceInfo) -> float | None:
        """Query live host min_bid for an instance's machine via POST /api/v0/bundles/."""
        if inst.machine_id is not None:
            try:
                raw_offers = self.get_machine_bundles(inst.machine_id)
                rentable_candidates: list[float] = []
                any_candidates: list[float] = []
                for o in raw_offers:
                    if not isinstance(o, Mapping):
                        continue
                    if _to_int_opt(o.get("machine_id")) not in (None, inst.machine_id):
                        continue
                    if _to_int(o.get("num_gpus"), 0) == inst.num_gpus:
                        mb = _to_float_opt(o.get("min_bid"))
                        if mb is not None and mb > 0:
                            any_candidates.append(mb)
                            if o.get("rentable") is True:
                                rentable_candidates.append(mb)
                if rentable_candidates:
                    return min(rentable_candidates)
                if any_candidates:
                    return min(any_candidates)
            except VastApiError as exc:
                LOG.warning("Failed to query machine #%s host_min: %s", inst.machine_id, exc)

        if inst.min_bid is not None and inst.min_bid > 0:
            return inst.min_bid
        if inst.dph_base > 0:
            return inst.dph_base
        return None

    def set_bid_price(self, instance_id: int, price: float) -> Any:
        return self._request_json(
            "PUT",
            f"/api/v0/instances/bid_price/{instance_id}/",
            payload={"price": round(price, 3)},
            retries=1,
        )

    def start_instance(self, instance_id: int) -> dict[str, Any]:
        resp = self._request_json(
            "PUT",
            f"/api/v0/instances/{instance_id}/",
            payload={"state": "running"},
            retries=0,
        )
        return resp if isinstance(resp, dict) else {"raw": resp}

    def stop_instance(self, instance_id: int) -> dict[str, Any]:
        resp = self._request_json(
            "PUT",
            f"/api/v0/instances/{instance_id}/",
            payload={"state": "stopped"},
            retries=1,
        )
        return resp if isinstance(resp, dict) else {"raw": resp}

    def delete_instance(self, instance_id: int) -> dict[str, Any]:
        resp = self._request_json(
            "DELETE",
            f"/api/v0/instances/{instance_id}/",
            retries=1,
        )
        return resp if isinstance(resp, dict) else {"raw": resp}

    def search_bundles(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        data = self._request_json("POST", "/api/v0/bundles/", payload=payload, retries=2)
        raw = (
            data.get("offers", [])
            if isinstance(data, dict)
            else (data if isinstance(data, list) else [])
        )
        return [o for o in raw if isinstance(o, dict)]

    def rent_offer(self, offer_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        data = self._request_json("PUT", f"/api/v0/asks/{offer_id}/", payload=payload, retries=0)
        if not isinstance(data, dict):
            raise VastApiError(f"Unexpected rent response for offer {offer_id}: {data!r}")
        return data

    def attach_ssh_key(self, instance_id: int, public_key_text: str) -> None:
        self._request_json(
            "POST",
            f"/api/v0/instances/{instance_id}/ssh/",
            payload={"ssh_key": public_key_text.strip()},
            retries=1,
        )


def query_proxy_healthz(url: str, fallback_total: int = 8, timeout: float = 5.0) -> ProxyHealth:
    req = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "vast-auto-failover/1.0"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            data = json.loads(raw) if raw else {}
            healthy = _to_int(data.get("healthy_backends", data.get("healthy", 0)), 0)
            total = _to_int(data.get("total_backends", data.get("total", fallback_total)), fallback_total)
            status = str(data.get("status", "ok" if healthy > 0 else "down"))
            return ProxyHealth(
                healthy_backends=healthy,
                total_backends=total,
                status=status,
                reachable=True,
            )
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", errors="replace").strip()
            data = json.loads(raw) if raw else {}
            if isinstance(data, dict) and ("healthy_backends" in data or "total_backends" in data):
                healthy = _to_int(data.get("healthy_backends", data.get("healthy", 0)), 0)
                total = _to_int(data.get("total_backends", data.get("total", fallback_total)), fallback_total)
                status = str(data.get("status", f"http_{exc.code}"))
                return ProxyHealth(
                    healthy_backends=healthy,
                    total_backends=total,
                    status=status,
                    reachable=True,
                    error=f"HTTP {exc.code}",
                )
        except Exception:
            pass
        return ProxyHealth(
            healthy_backends=0,
            total_backends=fallback_total,
            status=f"http_{exc.code}",
            reachable=True,
            error=str(exc),
        )
    except Exception as exc:
        return ProxyHealth(
            healthy_backends=0,
            total_backends=fallback_total,
            status="unreachable",
            reachable=False,
            error=str(exc),
        )


def probe_local_backend_port(port: int, api_key: str, timeout: float = 4.0) -> bool:
    """Return True if http://127.0.0.1:<port>/health (ready=true) or /v1/models returns HTTP 200."""
    for path, use_auth in (("/health", False), ("/v1/models", True)):
        headers = {"User-Agent": "vast-auto-failover/1.0"}
        if use_auth and api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if getattr(resp, "status", 0) == 200:
                    body = resp.read().decode("utf-8", errors="replace").strip()
                    if path == "/health" and body:
                        try:
                            data = json.loads(body)
                            if isinstance(data, dict) and "ready" in data:
                                if data.get("ready") is True:
                                    return True
                                continue
                        except Exception:
                            pass
                    return True
        except Exception:
            continue
    return False


def detect_vps_public_ip(cfg: FailoverConfig) -> str:
    """Resolve VPS public IPv4 from config override or local interfaces (`hostname -I`)."""
    if cfg.vps_public_ip:
        return cfg.vps_public_ip
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, timeout=5)
        for tok in out.split():
            try:
                ip = ipaddress.ip_address(tok.strip())
                if ip.version == 4 and ip.is_global:
                    return str(ip)
            except ValueError:
                continue
    except Exception:
        pass
    raise FailoverError(
        "Unable to auto-detect VPS global IPv4 address; set 'vps_public_ip' in config.json."
    )


def derive_ssh_public_key(private_key_path: str) -> str:
    pub_path = Path(f"{private_key_path}.pub")
    if pub_path.is_file():
        text = pub_path.read_text(encoding="utf-8").strip()
        if text:
            return text
    out = subprocess.check_output(
        ["ssh-keygen", "-y", "-f", private_key_path],
        text=True,
        timeout=10,
    ).strip()
    if not out:
        raise FailoverError(f"Could not derive SSH public key from {private_key_path}")
    return out


class OpsExecutor:
    """Encapsulates subprocess SSH/SCP, port polling, cutover, and systemd ops (mockable in tests)."""

    def __init__(self, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        self.sleep = sleep_fn

    @staticmethod
    def _ssh_base_args(key_path: str, host: str, port: int, connect_timeout: int = 8) -> list[str]:
        return [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={connect_timeout}",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
            "-i", key_path,
            "-p", str(port),
            f"root@{host}",
        ]

    def ssh_run(
        self,
        *,
        key_path: str,
        host: str,
        port: int,
        command: str,
        stdin_text: str | None = None,
        timeout: float = 120.0,
        connect_timeout: int = 8,
    ) -> subprocess.CompletedProcess[str]:
        cmd = self._ssh_base_args(key_path, host, port, connect_timeout=connect_timeout) + [command]
        return subprocess.run(
            cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def scp_upload(
        self,
        *,
        key_path: str,
        host: str,
        port: int,
        local_path: str,
        remote_path: str,
        timeout: float = 120.0,
    ) -> None:
        cmd = [
            "scp",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-i", key_path,
            "-P", str(port),
            local_path,
            f"root@{host}:{remote_path}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if res.returncode != 0:
            raise FailoverError(
                f"scp {local_path} -> {host}:{port}:{remote_path} failed (rc={res.returncode}): "
                f"{REDACTOR.redact(res.stderr[-400:])}"
            )

    def wait_for_running_and_ssh(
        self,
        *,
        vast: VastApiClient,
        instance_id: int,
        key_path: str,
        frp_ssh_port: int | None,
        timeout_sec: int,
        attach_pubkey_on_auth_fail: bool = False,
    ) -> tuple[VastInstanceInfo, str, int]:
        """Poll Vast API until running AND SSH responds `SSH_READY`."""
        start_mono = time.monotonic()
        deadline = start_mono + timeout_sec
        attached_pubkey = False
        saw_running = False

        while time.monotonic() < deadline:
            inst = vast.get_instance(instance_id)
            if inst is None:
                raise FailoverError(f"Instance #{instance_id} disappeared from Vast API.")

            elapsed = time.monotonic() - start_mono
            msg_low = inst.status_msg.lower()
            if inst.actual_status != "running" and (
                "resources_unavailable" in msg_low
                or "unavailable" in msg_low
                or "no available" in msg_low
                or "outbid" in msg_low
                or (elapsed >= 10.0 and inst.intended_status == "stopped")
            ):
                raise FailoverError(
                    f"Instance #{instance_id} unavailable/outbid (intended={inst.intended_status}, msg={inst.status_msg})"
                )

            if saw_running and inst.actual_status in DOWN_STATES and inst.cur_state in DOWN_STATES:
                raise FailoverError(
                    f"Instance #{instance_id} dropped back to {inst.actual_status}/{inst.cur_state}"
                )

            if inst.actual_status == "running":
                saw_running = True
                endpoints: list[tuple[str, int]] = []
                if inst.public_ipaddr and inst.direct_ssh_port:
                    endpoints.append((inst.public_ipaddr, inst.direct_ssh_port))
                if inst.ssh_host and inst.ssh_port:
                    endpoints.append((inst.ssh_host, inst.ssh_port))
                if frp_ssh_port:
                    endpoints.append(("127.0.0.1", frp_ssh_port))

                for host, port in endpoints:
                    try:
                        res = self.ssh_run(
                            key_path=key_path,
                            host=host,
                            port=port,
                            command="echo SSH_READY",
                            timeout=12.0,
                            connect_timeout=6,
                        )
                    except subprocess.TimeoutExpired:
                        continue
                    if res.returncode == 0 and "SSH_READY" in res.stdout:
                        return inst, host, port
                    err_low = (res.stderr or "").lower()
                    if (
                        attach_pubkey_on_auth_fail
                        and not attached_pubkey
                        and host != "127.0.0.1"
                        and ("permission denied" in err_low or "publickey" in err_low)
                    ):
                        try:
                            pubkey = derive_ssh_public_key(key_path)
                            LOG.info("Attaching VPS SSH public key to fresh pod #%d...", instance_id)
                            vast.attach_ssh_key(instance_id, pubkey)
                            attached_pubkey = True
                        except Exception as exc:
                            LOG.warning("attach_ssh_key failed for #%d: %s", instance_id, exc)

            self.sleep(5.0)

        raise FailoverError(
            f"Timed out after {timeout_sec}s waiting for instance #{instance_id} running + SSH ready."
        )

    def wait_for_backup_ports(
        self,
        *,
        ports: Sequence[int],
        api_key_path: str,
        timeout_sec: int = 120,
    ) -> list[int]:
        """
        Poll loopback ports until all N/N are healthy (returns immediately), or
        until timeout expires (returns whatever >=1 healthy ports are ready).
        """
        api_key = ""
        try:
            api_key = Path(api_key_path).read_text(encoding="utf-8").strip()
            REDACTOR.add(api_key)
        except OSError:
            pass

        deadline = time.monotonic() + timeout_sec
        healthy: list[int] = []
        last_count = -1
        while time.monotonic() < deadline:
            healthy = [p for p in ports if probe_local_backend_port(p, api_key)]
            if len(healthy) != last_count:
                LOG.info(
                    "Backup loopback ports healthy: %d/%d (%s)",
                    len(healthy),
                    len(ports),
                    healthy,
                )
                last_count = len(healthy)
            if len(healthy) == len(ports):
                return healthy
            self.sleep(4.0)
        return healthy

    def run_cutover(
        self,
        cutover_script: str,
        ports: Sequence[int],
        overload_delta: int = DEFAULT_OVERLOAD_DELTA,
    ) -> None:
        ports_csv = ",".join(str(p) for p in ports)
        cmd = [
            cutover_script,
            "--ports",
            ports_csv,
            "--overload-delta",
            str(max(1, int(overload_delta))),
            "--allow-partial",
        ]
        LOG.info("Running VPS cutover: %s", " ".join(cmd))
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if res.returncode != 0:
            raise FailoverError(
                f"Cutover script failed (rc={res.returncode}): "
                f"{REDACTOR.redact((res.stderr or res.stdout)[-600:])}"
            )
        LOG.info("VPS cutover succeeded for ports %s (overload_delta=%d).", ports_csv, overload_delta)

    def update_bidder_service(
        self,
        *,
        cfg: FailoverConfig,
        inst: VastInstanceInfo,
        remote_ports: Sequence[int],
        ssh_remote_port: int,
        max_price: float,
    ) -> None:
        unit_path = Path("/etc/systemd/system") / cfg.bidder_service
        existing_unit = unit_path.read_text(encoding="utf-8") if unit_path.is_file() else None
        bounds = compute_bidder_bounds(inst.min_bid, inst.dph_base, max_price)
        new_unit = patch_bidder_unit_content(
            existing_unit,
            instance_id=inst.instance_id,
            gpu_name=inst.gpu_name,
            remote_ports=remote_ports,
            ssh_remote_port=ssh_remote_port,
            direct_host=inst.public_ipaddr or None,
            direct_port=inst.direct_ssh_port,
            proxy_host=inst.ssh_host or None,
            proxy_port=inst.ssh_port,
            bounds=bounds,
            ssh_key_path=cfg.ssh_key_path,
            api_key_path=cfg.api_key_path,
            state_file=DEFAULT_BIDDER_STATE,
            num_gpus=inst.num_gpus,
        )
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if unit_path.is_file():
            backup_unit = Path(f"/opt/vast-bidder/{cfg.bidder_service}.bak.{ts}")
            backup_unit.parent.mkdir(parents=True, exist_ok=True)
            backup_unit.write_text(existing_unit or "", encoding="utf-8")
        state_p = Path(DEFAULT_BIDDER_STATE)
        if state_p.is_file():
            state_p.replace(Path(f"{DEFAULT_BIDDER_STATE}.bak.{ts}"))

        atomic_write_text(unit_path, new_unit, mode=0o644)
        for sys_cmd in (
            ["systemctl", "daemon-reload"],
            ["systemctl", "restart", cfg.bidder_service],
        ):
            r = subprocess.run(sys_cmd, capture_output=True, text=True, timeout=45, check=False)
            if r.returncode != 0:
                raise FailoverError(
                    f"Command {' '.join(sys_cmd)} failed (rc={r.returncode}): {r.stderr[-300:]}"
                )
        LOG.info(
            "Updated %s -> pod #%d (ports=%s, idle=$%.2f active=$%.2f peak=$%.2f max=$%.2f).",
            cfg.bidder_service,
            inst.instance_id,
            ",".join(str(p) for p in remote_ports),
            bounds["idle_bid"],
            bounds["active_bid"],
            bounds["peak_bid"],
            bounds["max_bid"],
        )

    def trigger_warm_backup_onstart(self, *, key_path: str, host: str, port: int) -> None:
        cmd = build_giz_yes_heal_command()
        res = self.ssh_run(key_path=key_path, host=host, port=port, command=cmd, timeout=90.0)
        if res.returncode != 0:
            raise FailoverError(
                f"Failed to heal/launch /root/onstart.sh on warm backup ({host}:{port}): "
                f"{REDACTOR.redact(res.stderr[-300:])}"
            )

    def heal_warm_backup_giz_yes(self, *, key_path: str, host: str, port: int) -> None:
        """Idempotent mid-poll SSH repair ensuring GIZ_YES=1, @giz/llm component, and onstart.sh."""
        cmd = build_giz_yes_heal_command()
        res = self.ssh_run(key_path=key_path, host=host, port=port, command=cmd, timeout=90.0)
        if res.returncode != 0:
            LOG.warning(
                "GIZ_YES=1 heal command returned rc=%d on %s:%d: %s",
                res.returncode,
                host,
                port,
                REDACTOR.redact(res.stderr[-300:]),
            )

    def bootstrap_fresh_pod(
        self,
        *,
        cfg: FailoverConfig,
        inst: VastInstanceInfo,
        ssh_host: str,
        ssh_port: int,
        remote_ports: Sequence[int],
        ssh_remote_port: int,
    ) -> tuple[int, ...]:
        """Full Tier 2 VRAM-aware Max-TPS remote bootstrap via stdlib ssh/scp with zero secrets on CLI."""
        frp_token = Path(cfg.frp_token_path).read_text(encoding="utf-8").strip()
        giz_api_key = Path(cfg.api_key_path).read_text(encoding="utf-8").strip()
        if not frp_token or not giz_api_key:
            raise FailoverError("Empty FRP token or Gizlang API key on VPS.")
        REDACTOR.add(frp_token)
        REDACTOR.add(giz_api_key)

        vps_ip = detect_vps_public_ip(cfg)
        proxy_prefix = f"giz-fo-{inst.instance_id}"

        # Probe live GPU VRAM (MiB) and GPU count directly on the pod before choosing DP=8 vs DP=16+MPS
        detected_vram_mib = inst.gpu_ram_mib
        detected_gpu_count = max(1, int(inst.num_gpus or len(remote_ports)))
        probe_res = self.ssh_run(
            key_path=cfg.ssh_key_path,
            host=ssh_host,
            port=ssh_port,
            command="nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true",
            timeout=20.0,
        )
        if probe_res.returncode == 0 and probe_res.stdout.strip():
            vals = [
                int(tok.strip())
                for tok in probe_res.stdout.splitlines()
                if tok.strip().isdigit()
            ]
            if vals:
                detected_vram_mib = min(vals)
                detected_gpu_count = len(vals)

        profile = select_gpu_deploy_profile(
            cfg=cfg,
            gpu_name=inst.gpu_name,
            memory_mib=detected_vram_mib,
            num_gpus=detected_gpu_count,
        )
        effective_ports = build_worker_remote_ports(
            remote_ports,
            num_gpus=profile.num_gpus,
            dp16=profile.dp16,
        )

        LOG.info(
            "Bootstrapping fresh pod #%d (%dx %s, vram=%s MiB, mode=%s, DP=%d, kv=%s, rows=%d, fuse=%s, slots=%d, queue=%d, mps=%s, poolCount=%d, ports=%s, ssh=:%d)...",
            inst.instance_id,
            profile.num_gpus,
            inst.gpu_name,
            detected_vram_mib if detected_vram_mib is not None else "unknown",
            "DP=16+MPS" if profile.dp16 else "DP=8",
            profile.total_workers,
            profile.kv,
            profile.rows,
            profile.fuse,
            profile.slots,
            profile.queue,
            profile.use_mps,
            profile.pool_count,
            ",".join(str(p) for p in effective_ports),
            ssh_remote_port,
        )

        # 1. Install deps + giz binary (unset PROFILE, GIZ_YES=1) + gizlang->giz symlink + @giz/llm component
        install_cmd = textwrap.dedent(
            f"""\
            set -e
            export DEBIAN_FRONTEND=noninteractive
            export GIZ_YES=1
            export HOME=/root
            unset PROFILE
            NEED=()
            for bp in aria2c:aria2 numactl:numactl curl:curl flock:util-linux python3:python3 taskset:util-linux; do
                b="${{bp%%:*}}"; p="${{bp##*:}}"
                command -v "$b" >/dev/null 2>&1 || NEED+=("$p")
            done
            if [ "${{#NEED[@]}}" -gt 0 ]; then
                apt-get update -qq
                apt-get install -y -qq ca-certificates "${{NEED[@]}}"
            fi
            mkdir -p /opt/giz-ai/bin /opt/giz-ai/tune /opt/giz-models /opt/frp /var/log/giz /var/run
            if [ ! -x /opt/giz-ai/bin/giz ] && [ ! -x /opt/giz-ai/bin/gizlang ] && [ ! -x /opt/giz-ai/giz ]; then
                unset PROFILE
                if ! curl -fsSL --connect-timeout 15 --max-time 120 "{DEFAULT_GIZ_INSTALL_URL}" \\
                    | env GIZ_INSTALL="/opt/giz-ai" GIZ_PROFILE=ai GIZ_YES=1 HOME=/root NO_MODIFY_PATH=1 \\
                      sh -s -- --profile ai --yes --no-modify-path; then
                    GIZ_YES=1 HOME=/root curl -fsSL https://gizstack.com/ai/install | GIZ_YES=1 HOME=/root sh -s -- --dir /opt/giz-ai
                fi
            fi
            if [ -x /opt/giz-ai/bin/gizlang ] && [ ! -e /opt/giz-ai/bin/giz ]; then
                ln -sfn /opt/giz-ai/bin/gizlang /opt/giz-ai/bin/giz
            elif [ -x /opt/giz-ai/bin/giz ] && [ ! -e /opt/giz-ai/bin/gizlang ]; then
                ln -sfn /opt/giz-ai/bin/giz /opt/giz-ai/bin/gizlang
            elif [ -x /opt/giz-ai/giz ] && [ ! -e /opt/giz-ai/bin/giz ]; then
                ln -sfn /opt/giz-ai/giz /opt/giz-ai/bin/giz
                ln -sfn /opt/giz-ai/giz /opt/giz-ai/bin/gizlang
            elif [ -x /root/.giz/bin/gizlang ] && [ ! -e /opt/giz-ai/bin/giz ]; then
                ln -sfn /root/.giz/bin/gizlang /opt/giz-ai/bin/giz
                ln -sfn /root/.giz/bin/gizlang /opt/giz-ai/bin/gizlang
            elif [ -x /root/.giz/bin/giz ] && [ ! -e /opt/giz-ai/bin/giz ]; then
                ln -sfn /root/.giz/bin/giz /opt/giz-ai/bin/giz
                ln -sfn /root/.giz/bin/giz /opt/giz-ai/bin/gizlang
            fi
            GIZ_YES=1 HOME=/root /opt/giz-ai/bin/giz component add llm || true
            """
        )
        res = self.ssh_run(
            key_path=cfg.ssh_key_path, host=ssh_host, port=ssh_port, command=install_cmd, timeout=300.0
        )
        if res.returncode != 0:
            raise FailoverError(f"Pod deps/giz install failed: {REDACTOR.redact(res.stderr[-400:])}")

        # 2. Download Qwen4-NV4 via aria2c + enforce sha256sum
        dl_cmd = textwrap.dedent(
            f"""\
            set -euo pipefail
            MODEL_REPO="{DEFAULT_MODEL_REPO}"
            MODEL_DIR="{DEFAULT_MODEL_DIR}"
            URL_LIST="/tmp/giz_aria2_urls.txt"
            mkdir -p "${{MODEL_DIR}}"
            if [ -f "${{MODEL_DIR}}/SHA256SUMS.txt" ] && (cd "${{MODEL_DIR}}" && sha256sum -c SHA256SUMS.txt); then
                echo "MODEL_ALREADY_VERIFIED"
                exit 0
            fi
            python3 - <<'PYEOF'
            import json, urllib.request
            repo = {DEFAULT_MODEL_REPO!r}
            req = urllib.request.Request(f"https://huggingface.co/api/models/{{repo}}", headers={{"User-Agent": "vast-auto-failover/1.0"}})
            with urllib.request.urlopen(req, timeout=30) as r:
                meta = json.loads(r.read().decode("utf-8"))
            lines = []
            for s in meta.get("siblings", []):
                rf = s.get("rfilename", "").strip()
                if not rf or rf.startswith("."):
                    continue
                lines.append(f"https://huggingface.co/{{repo}}/resolve/main/{{rf}}")
                lines.append(f"  out={{rf}}")
            open("/tmp/giz_aria2_urls.txt", "w", encoding="utf-8").write("\\n".join(lines) + "\\n")
            PYEOF
            aria2c -i "${{URL_LIST}}" -d "${{MODEL_DIR}}" -x 16 -s 16 -j 6 \\
                --file-allocation=none --continue=true --auto-file-renaming=false --max-tries=5 --retry-wait=3
            cd "${{MODEL_DIR}}"
            if ! sha256sum -c SHA256SUMS.txt; then
                sha256sum -c SHA256SUMS.txt 2>/dev/null | awk -F: '/FAILED$/ {{print $1}}' | xargs -r rm -f
                aria2c -i "${{URL_LIST}}" -d "${{MODEL_DIR}}" -x 16 -s 16 -j 6 \\
                    --file-allocation=none --continue=true --auto-file-renaming=false --max-tries=5 --retry-wait=3
                sha256sum -c SHA256SUMS.txt
            fi
            rm -f "${{URL_LIST}}"
            """
        )
        res = self.ssh_run(
            key_path=cfg.ssh_key_path, host=ssh_host, port=ssh_port, command=dl_cmd, timeout=1800.0
        )
        if res.returncode != 0:
            raise FailoverError(f"Pod model download/sha256 failed: {REDACTOR.redact(res.stderr[-400:])}")

        # 3. Upload frpc binary + secrets strictly over stdin (mode 0600) + run_frpc.sh + VRAM-aware launch_gpu.sh + onstart.sh
        self.scp_upload(
            key_path=cfg.ssh_key_path,
            host=ssh_host,
            port=ssh_port,
            local_path=cfg.frp_bin_path,
            remote_path="/opt/frp/frpc",
            timeout=120.0,
        )

        frpc_toml = generate_frpc_toml(
            vps_public_ip=vps_ip,
            frp_server_port=cfg.frp_server_port,
            frp_token=frp_token,
            proxy_prefix=proxy_prefix,
            remote_ports=effective_ports,
            ssh_remote_port=ssh_remote_port,
            dp16=profile.dp16,
            num_gpus=profile.num_gpus,
            pool_count=profile.pool_count,
        )
        run_frpc_sh = generate_run_frpc_sh()
        launch_gpu_sh = generate_launch_gpu_sh(
            num_gpus=profile.num_gpus,
            slots=profile.slots,
            queue=profile.queue,
            kv=profile.kv,
            rows=profile.rows,
            fuse=profile.fuse,
            drafts=0,
            context=profile.context,
            memory_mib=detected_vram_mib,
            gpu_name=inst.gpu_name,
            dp16=profile.dp16,
            cache_gb=profile.cache_gb_target,
        )
        onstart_sh = generate_onstart_sh(
            num_gpus=profile.num_gpus,
            slots=profile.slots,
            queue=profile.queue,
            kv=profile.kv,
            rows=profile.rows,
            fuse=profile.fuse,
            drafts=0,
            context=profile.context,
            memory_mib=detected_vram_mib,
            gpu_name=inst.gpu_name,
            dp16=profile.dp16,
            cache_gb=profile.cache_gb_target,
        )

        uploads = [
            (DEFAULT_POD_API_KEY_PATH, giz_api_key + "\n", "600"),
            ("/opt/frp/frpc.toml", frpc_toml, "600"),
            ("/opt/frp/run_frpc.sh", run_frpc_sh, "755"),
            ("/opt/giz-ai/launch_gpu.sh", launch_gpu_sh, "755"),
            ("/root/onstart.sh", onstart_sh, "755"),
        ]
        for rpath, content, mode in uploads:
            res = self.ssh_run(
                key_path=cfg.ssh_key_path,
                host=ssh_host,
                port=ssh_port,
                command=f"umask 077 && cat > {shlex.quote(rpath)} && chmod {mode} {shlex.quote(rpath)}",
                stdin_text=content,
                timeout=30.0,
            )
            if res.returncode != 0:
                raise FailoverError(f"Failed writing {rpath}: {REDACTOR.redact(res.stderr[-300:])}")

        # 4. Syntax-check + launch frpc + onstart.sh (with GIZ_YES=1 + HOME=/root + unset PROFILE)
        start_cmd = textwrap.dedent(
            """\
            set -e
            export GIZ_YES=1
            export HOME=/root
            unset PROFILE
            chmod 755 /opt/frp/frpc
            bash -n /opt/frp/run_frpc.sh
            bash -n /opt/giz-ai/launch_gpu.sh
            bash -n /root/onstart.sh
            pkill -f '/opt/frp/run_frpc.sh' || true
            pkill -x frpc || true
            rm -f /var/run/frpc.lock
            (setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)
            (setsid env GIZ_YES=1 HOME=/root bash /root/onstart.sh </dev/null >/var/log/failover-onstart.log 2>&1 &)
            """
        )
        res = self.ssh_run(
            key_path=cfg.ssh_key_path, host=ssh_host, port=ssh_port, command=start_cmd, timeout=30.0
        )
        if res.returncode != 0:
            raise FailoverError(f"Failed launching pod services: {REDACTOR.redact(res.stderr[-300:])}")
        return effective_ports


# =============================================================================
# Standby Backup Readiness Telemetry & Tier 1 / Tier 2 Failover Orchestrator
# =============================================================================


def refresh_backups_readiness(
    *,
    cfg: FailoverConfig,
    state: FailoverState,
    vast: VastApiClient,
    instances: Mapping[int, VastInstanceInfo],
    now_ts: float,
    force: bool = False,
) -> bool:
    """
    Read-only check every backup ID in cfg.backup_instance_ids every 5 minutes
    during STANDBY (or immediately when backup_instance_ids changes), populating
    state.backups_readiness with honest live GPU/rentability/min_bid status.
    """
    backup_ids = cfg.backup_instance_ids
    if not backup_ids:
        changed = bool(state.backups_readiness)
        state.backups_readiness = {}
        if state.last_backups_readiness_ts is None or changed:
            state.last_backups_readiness_ts = now_ts
        return changed

    expected_keys = {str(bid) for bid in backup_ids}
    keys_changed = set(state.backups_readiness.keys()) != expected_keys
    elapsed = (
        float("inf")
        if state.last_backups_readiness_ts is None
        else max(0.0, now_ts - state.last_backups_readiness_ts)
    )
    if not force and not keys_changed and elapsed < float(cfg.backup_readiness_interval_seconds):
        return False

    offers_by_machine: dict[int, list[dict[str, Any]]] = {}
    new_readiness: dict[str, dict[str, Any]] = {}
    summary_parts: list[str] = []

    for bid in backup_ids:
        inst = instances.get(bid)
        machine_offers: list[dict[str, Any]] = []
        if inst is not None and inst.machine_id is not None:
            mid = inst.machine_id
            if mid not in offers_by_machine:
                try:
                    offers_by_machine[mid] = vast.get_machine_bundles(mid)
                except VastApiError as exc:
                    LOG.warning(
                        "BACKUP_READINESS: failed querying bundles for backup #%d (machine #%d): %s",
                        bid,
                        mid,
                        exc,
                    )
                    offers_by_machine[mid] = []
            machine_offers = offers_by_machine[mid]

        entry = evaluate_backup_readiness_entry(
            inst=inst,
            machine_offers=machine_offers,
            max_bid=cfg.backup_max_bid,
        )
        new_readiness[str(bid)] = entry
        min_str = f"${entry['host_min_bid']:.2f}" if entry["host_min_bid"] is not None else "n/a"
        summary_parts.append(
            f"#{bid}(state={entry['state']}, m={entry['machine_id']}, free={entry['host_free_gpus']}, "
            f"rentable={entry['host_rentable']}, min={min_str}, ready={entry['ready_for_fast_wake']})"
        )

    state.backups_readiness = new_readiness
    state.last_backups_readiness_ts = now_ts
    LOG.info("BACKUP_READINESS: %s", ", ".join(summary_parts))
    return True


def _safe_stop_backup(vast: VastApiClient, backup_id: int, reason: str) -> None:
    """Immediately set a failed backup back to state=stopped so Vast cannot queue-start it later."""
    try:
        LOG.info(
            "[TIER 1] Setting failed backup #%d back to state=stopped (reason=%s).",
            backup_id,
            reason,
        )
        vast.stop_instance(backup_id)
    except VastApiError as exc:
        LOG.warning("[TIER 1] Warning: failed to stop backup #%d after %s: %s", backup_id, reason, exc)


def execute_tier1_warm_backup(
    *,
    cfg: FailoverConfig,
    vast: VastApiClient,
    ops: OpsExecutor,
    config_path: Path,
    old_primary_exists: bool,
) -> FailoverResult:
    """
    Tier 1: Iterate ordered backup_instance_ids in priority order.
    For each backup: raise bid up to backup_max_bid, call PUT state=running, poll up to 90s for
    running + SSH ready. On resources_unavailable/SSH/startup failure, immediately set it back to
    stopped and advance to the next backup ID. First healthy backup completes cutover + bidder
    update + config rotation (moving old primary to the end of backup_instance_ids).
    """
    backup_ids = cfg.backup_instance_ids
    if not backup_ids:
        return FailoverResult(
            success=False,
            tier="tier1_warm_backup",
            new_instance_id=None,
            new_ports=(),
            reason="backup_instance_ids_empty",
        )

    attempt_errors: list[str] = []
    total = len(backup_ids)

    for idx, backup_id in enumerate(backup_ids, start=1):
        if backup_id == cfg.primary_instance_id:
            LOG.warning(
                "[TIER 1] (%d/%d) Skipping backup #%d: matches primary_instance_id.",
                idx,
                total,
                backup_id,
            )
            attempt_errors.append(f"#{backup_id}:same_as_primary")
            continue

        LOG.info(
            "[TIER 1] (%d/%d) Attempting fast warm backup wakeup on instance #%d...",
            idx,
            total,
            backup_id,
        )
        try:
            backup_inst = vast.get_instance(backup_id)
        except VastApiError as exc:
            LOG.warning(
                "[TIER 1] (%d/%d) Failed querying backup #%d (%s); advancing to next backup.",
                idx,
                total,
                backup_id,
                exc,
            )
            attempt_errors.append(f"#{backup_id}:api_error")
            continue

        if backup_inst is None:
            LOG.warning(
                "[TIER 1] (%d/%d) Backup #%d not found in Vast API; advancing to next backup.",
                idx,
                total,
                backup_id,
            )
            attempt_errors.append(f"#{backup_id}:backup_not_found")
            continue

        # Check live host_min and raise bid to min(backup_max_bid, round(host_min + 0.15, 2))
        host_min = vast.get_machine_host_min(backup_inst)
        target_bid = compute_backup_wakeup_bid(host_min, cfg.backup_max_bid)
        if backup_inst.is_bid and target_bid > 0:
            try:
                LOG.info(
                    "[TIER 1] (%d/%d) Setting backup #%d bid -> $%.2f/hr (host_min=%s, cap=$%.2f/hr).",
                    idx,
                    total,
                    backup_id,
                    target_bid,
                    f"${host_min:.3f}" if host_min is not None else "unknown",
                    cfg.backup_max_bid,
                )
                vast.set_bid_price(backup_id, target_bid)
            except VastApiError as exc:
                LOG.warning("[TIER 1] Bid raise warning on #%d (continuing to start): %s", backup_id, exc)

        # Start backup instance
        try:
            start_resp = vast.start_instance(backup_id)
        except VastApiError as exc:
            reason = "resources_unavailable" if "unavailable" in str(exc).lower() else f"start_failed:{exc}"
            LOG.warning(
                "[TIER 1] (%d/%d) Failed to start backup #%d (%s); stopping & advancing.",
                idx,
                total,
                backup_id,
                reason,
            )
            _safe_stop_backup(vast, backup_id, reason)
            attempt_errors.append(f"#{backup_id}:{reason}")
            continue

        resp_str = json.dumps(start_resp).lower()
        if (
            start_resp.get("success") is False
            or "resources_unavailable" in resp_str
            or "unavailable" in resp_str
        ):
            LOG.warning(
                "[TIER 1] (%d/%d) Backup #%d start rejected (%s); stopping & advancing.",
                idx,
                total,
                backup_id,
                start_resp,
            )
            _safe_stop_backup(vast, backup_id, "resources_unavailable")
            attempt_errors.append(f"#{backup_id}:resources_unavailable")
            continue

        # Poll up to 90s for actual_status == running + SSH ready
        try:
            running_inst, ssh_host, ssh_port = ops.wait_for_running_and_ssh(
                vast=vast,
                instance_id=backup_id,
                key_path=cfg.ssh_key_path,
                frp_ssh_port=cfg.backup_ssh_port,
                timeout_sec=90,
                attach_pubkey_on_auth_fail=False,
            )
        except FailoverError as exc:
            LOG.warning(
                "[TIER 1] (%d/%d) Warm backup #%d did not become SSH-ready within 90s (%s); stopping & advancing.",
                idx,
                total,
                backup_id,
                exc,
            )
            _safe_stop_backup(vast, backup_id, str(exc))
            attempt_errors.append(f"#{backup_id}:{exc}")
            continue

        # Run idempotent GIZ_YES=1 repair + /opt/frp/run_frpc.sh + /root/onstart.sh
        try:
            ops.trigger_warm_backup_onstart(key_path=cfg.ssh_key_path, host=ssh_host, port=ssh_port)
        except FailoverError as exc:
            LOG.warning(
                "[TIER 1] (%d/%d) Failed triggering /root/onstart.sh on #%d (%s); stopping & advancing.",
                idx,
                total,
                backup_id,
                exc,
            )
            _safe_stop_backup(vast, backup_id, str(exc))
            attempt_errors.append(f"#{backup_id}:{exc}")
            continue

        # Poll FRP backup_ports; if 0 healthy after initial 60s, run GIZ_YES=1 SSH heal & poll another 90s
        healthy_ports = ops.wait_for_backup_ports(
            ports=cfg.backup_ports,
            api_key_path=cfg.api_key_path,
            timeout_sec=60,
        )
        if not healthy_ports:
            LOG.warning(
                "[TIER 1] (%d/%d) Warm backup #%d has 0 healthy ports after 60s; running GIZ_YES=1/@giz/llm SSH self-heal and re-polling...",
                idx,
                total,
                backup_id,
            )
            try:
                ops.heal_warm_backup_giz_yes(key_path=cfg.ssh_key_path, host=ssh_host, port=ssh_port)
            except Exception as exc:
                LOG.warning("[TIER 1] GIZ_YES=1 heal exception on #%d (continuing poll): %s", backup_id, exc)
            healthy_ports = ops.wait_for_backup_ports(
                ports=cfg.backup_ports,
                api_key_path=cfg.api_key_path,
                timeout_sec=90,
            )
        if not healthy_ports:
            LOG.warning(
                "[TIER 1] (%d/%d) Warm backup #%d had 0 healthy ports after heal + 150s; stopping & advancing.",
                idx,
                total,
                backup_id,
            )
            _safe_stop_backup(vast, backup_id, "backup_ports_0_healthy_after_150s")
            attempt_errors.append(f"#{backup_id}:backup_ports_0_healthy_after_150s")
            continue

        # Cut over VPS, update bidder service, and rotate primary/backup_instance_ids in config.json
        try:
            ops.run_cutover(cfg.cutover_script, cfg.backup_ports, overload_delta=cfg.overload_delta)
        except FailoverError as exc:
            LOG.warning(
                "[TIER 1] (%d/%d) Cutover failed on #%d (%s); stopping & advancing.",
                idx,
                total,
                backup_id,
                exc,
            )
            _safe_stop_backup(vast, backup_id, f"cutover_failed:{exc}")
            attempt_errors.append(f"#{backup_id}:cutover_failed:{exc}")
            continue

        bidder_warn = ""
        try:
            ops.update_bidder_service(
                cfg=cfg,
                inst=running_inst,
                remote_ports=cfg.backup_ports,
                ssh_remote_port=cfg.backup_ssh_port,
                max_price=cfg.backup_max_bid,
            )
        except FailoverError as exc:
            LOG.error(
                "[TIER 1] Cutover succeeded on #%d, but bidder update failed (%s); keeping live backup active.",
                backup_id,
                exc,
            )
            bidder_warn = f"ok_bidder_warn:{exc}"

        new_backup_ids = build_post_failover_backup_ids(
            existing_backup_ids=cfg.backup_instance_ids,
            promoted_id=backup_id,
            old_primary_id=cfg.primary_instance_id,
            old_primary_exists=old_primary_exists,
        )
        save_swapped_config(
            config_path=config_path,
            new_primary_id=backup_id,
            new_primary_ports=cfg.backup_ports,
            new_backup_ids=new_backup_ids,
            new_backup_ports=cfg.primary_ports,
        )
        return FailoverResult(
            success=True,
            tier="tier1_warm_backup",
            new_instance_id=backup_id,
            new_ports=cfg.backup_ports,
            reason=bidder_warn or "ok",
            healthy_ports_count=len(healthy_ports),
        )

    return FailoverResult(
        success=False,
        tier="tier1_warm_backup",
        new_instance_id=None,
        new_ports=(),
        reason="; ".join(attempt_errors) if attempt_errors else "all_backups_failed",
    )


def _safe_delete_orphan_instance(vast: VastApiClient, instance_id: int, reason: str) -> None:
    """Immediately DELETE an outbid/stopped orphan contract created by Vast so it never bills disk."""
    try:
        LOG.warning(
            "[TIER 2] Deleting outbid/orphan contract #%d immediately (reason=%s).",
            instance_id,
            reason,
        )
        vast.delete_instance(instance_id)
    except VastApiError as exc:
        LOG.warning("[TIER 2] Warning: failed deleting orphan contract #%d: %s", instance_id, exc)


def execute_tier2_auto_rent(
    *,
    cfg: FailoverConfig,
    vast: VastApiClient,
    ops: OpsExecutor,
    config_path: Path,
    old_primary_exists: bool,
) -> FailoverResult:
    """Tier 2: Auto-rent cheapest verified unrented 8x RTX 5090, bootstrap, cutover, update bidder."""
    if not cfg.auto_rent_enabled:
        return FailoverResult(
            success=False,
            tier="tier2_auto_rent",
            new_instance_id=None,
            new_ports=(),
            reason="auto_rent_disabled",
        )

    LOG.info(
        "[TIER 2] Searching Vast bundles for %dx %s (<= $%.2f/hr, disk>=%dGB, RAM>=%dGB, rel>=%.2f, blocked=%s)...",
        cfg.auto_rent_num_gpus,
        cfg.auto_rent_gpu_name,
        cfg.auto_rent_max_price,
        cfg.auto_rent_disk_gb,
        cfg.auto_rent_min_ram_gb,
        cfg.auto_rent_min_reliability,
        list(cfg.blocked_machine_ids),
    )
    raw_offers = vast.search_bundles(build_auto_rent_search_payload(cfg))
    ranked = filter_and_rank_offers(raw_offers, cfg)
    if not ranked:
        return FailoverResult(
            success=False,
            tier="tier2_auto_rent",
            new_instance_id=None,
            new_ports=(),
            reason="no_matching_offers",
        )

    new_id: int | None = None
    running_inst: VastInstanceInfo | None = None
    ssh_host = ""
    ssh_port = 22
    last_err = ""
    for candidate in ranked[:5]:
        offer_id = _to_int(candidate.get("id"), 0)
        eff_price = float(candidate["_effective_price"])
        offer_min_bid = _to_float(candidate.get("min_bid"), eff_price)
        initial_bid = compute_auto_rent_bid(offer_min_bid, cfg.auto_rent_max_price)
        rent_payload = {
            "client_id": "me",
            "image": DEFAULT_DOCKER_IMAGE,
            "disk": int(cfg.auto_rent_disk_gb),
            "runtype": "ssh",
            "price": initial_bid,
            "env": {},
            "onstart": "mkdir -p /opt/giz-ai /opt/giz-models /opt/frp",
            "label": "gizlang-failover-auto-8x5090",
        }
        try:
            LOG.info(
                "[TIER 2] Renting offer #%d (machine=%s, %dx %s @ $%.3f/hr, min_bid=$%.3f/hr, bid=$%.2f/hr)...",
                offer_id,
                candidate.get("machine_id"),
                cfg.auto_rent_num_gpus,
                candidate.get("gpu_name"),
                eff_price,
                offer_min_bid,
                initial_bid,
            )
            rent_resp = vast.rent_offer(offer_id, rent_payload)
        except VastApiError as exc:
            last_err = str(exc)
            LOG.warning("[TIER 2] Offer #%d rent failed (%s); trying next candidate...", offer_id, exc)
            continue

        cand_id = _to_int_opt(rent_resp.get("new_contract") or rent_resp.get("instance_id"))
        resp_intended = str(rent_resp.get("intended_status") or "").strip().lower()
        if rent_resp.get("success") is not True or resp_intended == "stopped":
            last_err = f"offer #{offer_id} rent rejected/outbid: {rent_resp}"
            LOG.warning("[TIER 2] %s", last_err)
            if cand_id:
                _safe_delete_orphan_instance(vast, cand_id, "rent_success_false_or_stopped")
            continue

        if not cand_id:
            last_err = f"offer #{offer_id} rent response missing new_contract ID: {rent_resp}"
            LOG.warning("[TIER 2] %s; trying next candidate...", last_err)
            continue

        # Verify contract is NOT an immediately Outbid/stopped ghost pod before proceeding
        try:
            created_inst = vast.get_instance(cand_id)
        except VastApiError:
            created_inst = None
        if created_inst is not None and (
            created_inst.intended_status == "stopped"
            or "outbid" in created_inst.status_msg.lower()
        ):
            last_err = (
                f"contract #{cand_id} immediately outbid/stopped "
                f"(intended={created_inst.intended_status}, msg={created_inst.status_msg})"
            )
            LOG.warning("[TIER 2] %s; deleting orphan & trying next candidate...", last_err)
            _safe_delete_orphan_instance(vast, cand_id, "created_intended_stopped_or_outbid")
            continue

        # Wait for running + SSH; if Vast flips it to outbid/stopped/unavailable during startup, DELETE orphan & advance
        try:
            running_inst, ssh_host, ssh_port = ops.wait_for_running_and_ssh(
                vast=vast,
                instance_id=cand_id,
                key_path=cfg.ssh_key_path,
                frp_ssh_port=None,
                timeout_sec=240,
                attach_pubkey_on_auth_fail=True,
            )
        except FailoverError as exc:
            last_err = str(exc)
            LOG.warning("[TIER 2] Candidate contract #%d failed startup/SSH (%s); deleting orphan & advancing...", cand_id, exc)
            _safe_delete_orphan_instance(vast, cand_id, f"startup_failed:{exc}")
            continue

        new_id = cand_id
        LOG.info("[TIER 2] Rented fresh Vast.ai instance #%d (SSH ready at %s:%d).", new_id, ssh_host, ssh_port)
        break

    if new_id is None or running_inst is None:
        return FailoverResult(
            success=False,
            tier="tier2_auto_rent",
            new_instance_id=None,
            new_ports=(),
            reason=f"rent_failed:{last_err}",
        )

    base_ports = cfg.backup_ports[: cfg.auto_rent_num_gpus]
    expected_dp16 = is_high_vram_gpu(running_inst.gpu_ram_mib, running_inst.gpu_name)
    initial_target_ports = build_worker_remote_ports(
        base_ports,
        num_gpus=cfg.auto_rent_num_gpus,
        dp16=expected_dp16,
    )
    try:
        bootstrapped_ports = ops.bootstrap_fresh_pod(
            cfg=cfg,
            inst=running_inst,
            ssh_host=ssh_host,
            ssh_port=ssh_port,
            remote_ports=base_ports,
            ssh_remote_port=cfg.backup_ssh_port,
        )
    except FailoverError as exc:
        LOG.error("[TIER 2] Fresh pod #%d provisioning failed: %s", new_id, exc)
        return FailoverResult(
            success=False,
            tier="tier2_auto_rent",
            new_instance_id=new_id,
            new_ports=initial_target_ports,
            reason=str(exc),
        )

    target_ports = tuple(bootstrapped_ports) if bootstrapped_ports else initial_target_ports
    ports_timeout_sec = 420 if len(target_ports) > cfg.auto_rent_num_gpus else 300
    healthy_ports = ops.wait_for_backup_ports(
        ports=target_ports,
        api_key_path=cfg.api_key_path,
        timeout_sec=ports_timeout_sec,
    )
    if not healthy_ports:
        return FailoverResult(
            success=False,
            tier="tier2_auto_rent",
            new_instance_id=new_id,
            new_ports=target_ports,
            reason=f"fresh_pod_ports_0_healthy_after_{ports_timeout_sec}s",
        )

    try:
        ops.run_cutover(cfg.cutover_script, target_ports, overload_delta=cfg.overload_delta)
        ops.update_bidder_service(
            cfg=cfg,
            inst=running_inst,
            remote_ports=target_ports,
            ssh_remote_port=cfg.backup_ssh_port,
            max_price=max(cfg.backup_max_bid, cfg.auto_rent_max_price),
        )
    except FailoverError as exc:
        LOG.error("[TIER 2] Cutover/bidder update failed for #%d: %s", new_id, exc)
        return FailoverResult(
            success=False,
            tier="tier2_auto_rent",
            new_instance_id=new_id,
            new_ports=target_ports,
            reason=str(exc),
        )
    new_backup_ids = build_post_failover_backup_ids(
        existing_backup_ids=cfg.backup_instance_ids,
        promoted_id=new_id,
        old_primary_id=cfg.primary_instance_id,
        old_primary_exists=old_primary_exists,
    )
    save_swapped_config(
        config_path=config_path,
        new_primary_id=new_id,
        new_primary_ports=target_ports,
        new_backup_ids=new_backup_ids,
        new_backup_ports=cfg.primary_ports,
    )
    return FailoverResult(
        success=True,
        tier="tier2_auto_rent",
        new_instance_id=new_id,
        new_ports=target_ports,
        reason="ok",
        healthy_ports_count=len(healthy_ports),
    )


def execute_failover(
    *,
    cfg: FailoverConfig,
    state: FailoverState,
    vast: VastApiClient,
    ops: OpsExecutor,
    config_path: Path,
    old_primary_exists: bool,
    now_ts: float,
) -> FailoverResult:
    """Run Tier 1 ordered backup chain wakeup, automatically falling back to Tier 2 auto-rent if all fail."""
    tier1_reason = "skipped_backup_ids_empty"
    if cfg.backup_instance_ids:
        res1 = execute_tier1_warm_backup(
            cfg=cfg,
            vast=vast,
            ops=ops,
            config_path=config_path,
            old_primary_exists=old_primary_exists,
        )
        if res1.success:
            _record_failover_success(state, cfg.primary_instance_id, res1, now_ts)
            return res1
        tier1_reason = res1.reason
        LOG.warning(
            "[FAILOVER] Tier 1 backup chain exhausted (%s); falling back to Tier 2 auto-rent!",
            tier1_reason,
        )
    else:
        LOG.info("[FAILOVER] backup_instance_ids is empty; proceeding directly to Tier 2 auto-rent.")

    res2 = execute_tier2_auto_rent(
        cfg=cfg,
        vast=vast,
        ops=ops,
        config_path=config_path,
        old_primary_exists=old_primary_exists,
    )
    if res2.success:
        _record_failover_success(state, cfg.primary_instance_id, res2, now_ts)
        return res2

    state.failover_history.append(
        {
            "ts": now_ts,
            "success": False,
            "from_id": cfg.primary_instance_id,
            "tier1_reason": tier1_reason,
            "tier2_reason": res2.reason,
        }
    )
    return FailoverResult(
        success=False,
        tier="tier1+tier2_failed",
        new_instance_id=res2.new_instance_id,
        new_ports=(),
        reason=f"tier1={tier1_reason}; tier2={res2.reason}",
    )


def _record_failover_success(
    state: FailoverState,
    old_primary_id: int,
    res: FailoverResult,
    now_ts: float,
) -> None:
    state.outage_started_ts = None
    state.last_failover_ts = now_ts
    state.last_failover_tier = res.tier
    state.last_failover_from_id = old_primary_id
    state.last_failover_to_id = res.new_instance_id
    state.last_action = f"FAILOVER_COMPLETE:{res.tier}"
    state.failover_history.append(
        {
            "ts": now_ts,
            "success": True,
            "tier": res.tier,
            "from_id": old_primary_id,
            "to_id": res.new_instance_id,
            "ports": list(res.new_ports),
            "healthy_ports_count": res.healthy_ports_count,
        }
    )


# =============================================================================
# Daemon Loop
# =============================================================================


class FailoverDaemon:
    """Main 24/7 polling loop with dynamic config.json hot-reload."""

    def __init__(
        self,
        *,
        config_path: Path,
        state_path: Path,
        api_key: str,
        once: bool = False,
    ) -> None:
        self.config_path = config_path
        self.state_path = state_path
        self.api_key = api_key
        self.once = once
        self._stop_requested = False
        self._last_cfg: FailoverConfig | None = None
        self._last_cfg_raw_str: str = ""
        self.state = load_state_file(state_path)
        self.ops = OpsExecutor()

    def request_stop(self, *_args: Any) -> None:
        self._stop_requested = True

    def _reload_config(self) -> FailoverConfig:
        try:
            raw_text = self.config_path.read_text(encoding="utf-8")
            cfg, _ = load_config_file(self.config_path)
            if self._last_cfg is not None and raw_text != self._last_cfg_raw_str:
                LOG.info(
                    "CONFIG_RELOADED: primary=#%d backup_ids=%s backup_max_bid=$%.2f auto_rent=%s(max=$%.2f) blocked=%s",
                    cfg.primary_instance_id,
                    list(cfg.backup_instance_ids),
                    cfg.backup_max_bid,
                    cfg.auto_rent_enabled,
                    cfg.auto_rent_max_price,
                    list(cfg.blocked_machine_ids),
                )
            self._last_cfg = cfg
            self._last_cfg_raw_str = raw_text
            return cfg
        except Exception as exc:
            if self._last_cfg is not None:
                LOG.warning("Failed reloading %s (%s); keeping previous config.", self.config_path, exc)
                return self._last_cfg
            raise

    def run_once(self) -> PollEvaluation:
        cfg = self._reload_config()
        now_ts = time.time()

        proxy = query_proxy_healthz(
            cfg.proxy_healthz_url,
            fallback_total=len(cfg.primary_ports),
        )
        vast = VastApiClient(api_key=self.api_key, api_base=cfg.vast_api_base)

        instances: dict[int, VastInstanceInfo] = {}
        primary: VastInstanceInfo | None = None
        vast_api_ok = True
        try:
            instances = vast.list_instances()
            primary = instances.get(cfg.primary_instance_id)
        except VastApiError as exc:
            vast_api_ok = False
            LOG.warning("Vast API poll failed: %s", exc)

        ev = evaluate_failover_state(
            cfg=cfg,
            state=self.state,
            proxy=proxy,
            primary=primary,
            vast_api_ok=vast_api_ok,
            now_ts=now_ts,
        )
        LOG.info("%s", ev.message)
        if ev.action == "STANDBY" and vast_api_ok:
            refresh_backups_readiness(
                cfg=cfg,
                state=self.state,
                vast=vast,
                instances=instances,
                now_ts=now_ts,
            )
        save_state_file(self.state_path, self.state)

        if ev.action == "TRIGGER_FAILOVER":
            old_primary_exists = primary is not None
            try:
                res = execute_failover(
                    cfg=cfg,
                    state=self.state,
                    vast=vast,
                    ops=self.ops,
                    config_path=self.config_path,
                    old_primary_exists=old_primary_exists,
                    now_ts=time.time(),
                )
                if res.success:
                    LOG.info(
                        "FAILOVER_SUCCESS: tier=%s old=#%d -> new=#%d ports=%s healthy=%d",
                        res.tier,
                        cfg.primary_instance_id,
                        res.new_instance_id,
                        list(res.new_ports),
                        res.healthy_ports_count,
                    )
                else:
                    LOG.error("FAILOVER_FAILED: %s", res.reason)
            except Exception as exc:
                LOG.exception("FAILOVER_EXCEPTION: %s", REDACTOR.redact(str(exc)))
            finally:
                save_state_file(self.state_path, self.state)

        return ev

    def run_forever(self) -> int:
        cfg = self._reload_config()
        LOG.info(
            "vast-auto-failover started (config=%s, state=%s, primary=#%d, backup_ids=%s, backup_max_bid=$%.2f, auto_rent_max=$%.2f, trigger=%ds, poll=%ds, cooldown=%ds)",
            self.config_path,
            self.state_path,
            cfg.primary_instance_id,
            list(cfg.backup_instance_ids),
            cfg.backup_max_bid,
            cfg.auto_rent_max_price,
            cfg.trigger_outage_seconds,
            cfg.poll_interval_seconds,
            cfg.cooldown_after_failover_seconds,
        )
        while not self._stop_requested:
            try:
                self.run_once()
            except Exception as exc:
                LOG.exception("Unhandled poll cycle error: %s", REDACTOR.redact(str(exc)))

            if self.once:
                break

            poll_sec = self._last_cfg.poll_interval_seconds if self._last_cfg else 30
            deadline = time.monotonic() + poll_sec
            while not self._stop_requested and time.monotonic() < deadline:
                time.sleep(min(1.0, max(0.1, deadline - time.monotonic())))

        LOG.info("vast-auto-failover shutting down cleanly.")
        return 0


# =============================================================================
# Offline Built-In Self-Test (--self-test: ZERO live API/SSH/system calls!)
# =============================================================================


class _MockVastClient(VastApiClient):
    """In-memory mock VastApiClient for 100% offline --self-test."""

    def __init__(
        self,
        *,
        instances: dict[int, VastInstanceInfo],
        host_min_by_machine: dict[int, float] | None = None,
        machine_bundles: dict[int, list[dict[str, Any]]] | None = None,
        start_responses: dict[int, dict[str, Any]] | None = None,
        rent_responses: dict[int, dict[str, Any]] | None = None,
        rent_intended_status_by_offer: dict[int, str] | None = None,
        bundle_offers: list[dict[str, Any]] | None = None,
        next_rent_id: int = 77777777,
    ) -> None:
        # Deliberately bypass parent __init__ (no API key needed)
        self._instances = dict(instances)
        self._host_min = dict(host_min_by_machine or {})
        self._machine_bundles = {k: list(v) for k, v in (machine_bundles or {}).items()}
        self._start_responses = dict(start_responses or {})
        self._rent_responses = dict(rent_responses or {})
        self._rent_intended_by_offer = dict(rent_intended_status_by_offer or {})
        self._bundle_offers = list(bundle_offers or [])
        self._next_rent_id = next_rent_id
        self.bid_calls: list[tuple[int, float]] = []
        self.start_calls: list[int] = []
        self.stop_calls: list[int] = []
        self.delete_calls: list[int] = []
        self.rent_calls: list[tuple[int, dict[str, Any]]] = []
        self.machine_bundle_queries: list[int] = []

    def list_instances(self) -> dict[int, VastInstanceInfo]:
        return dict(self._instances)

    def get_instance(self, instance_id: int) -> VastInstanceInfo | None:
        return self._instances.get(instance_id)

    def get_machine_bundles(self, machine_id: int) -> list[dict[str, Any]]:
        self.machine_bundle_queries.append(machine_id)
        if machine_id in self._machine_bundles:
            return list(self._machine_bundles[machine_id])
        if machine_id in self._host_min:
            mb = self._host_min[machine_id]
            return [
                {
                    "machine_id": machine_id,
                    "num_gpus": 8,
                    "rentable": True,
                    "rented": False,
                    "min_bid": mb,
                    "dph_base": mb,
                }
            ]
        return []

    def get_machine_host_min(self, inst: VastInstanceInfo) -> float | None:
        if inst.machine_id is not None and inst.machine_id in self._host_min:
            return self._host_min[inst.machine_id]
        if inst.machine_id is not None and inst.machine_id in self._machine_bundles:
            bids = [
                _to_float(o.get("min_bid"), 0.0)
                for o in self._machine_bundles[inst.machine_id]
                if _to_int(o.get("num_gpus"), 0) == inst.num_gpus and _to_float(o.get("min_bid"), 0.0) > 0
            ]
            if bids:
                return min(bids)
        return inst.min_bid

    def set_bid_price(self, instance_id: int, price: float) -> Any:
        self.bid_calls.append((instance_id, price))
        return {"success": True, "price": price}

    def start_instance(self, instance_id: int) -> dict[str, Any]:
        self.start_calls.append(instance_id)
        resp = self._start_responses.get(instance_id, {"success": True})
        resp_low = json.dumps(resp).lower()
        if resp.get("success", True) and "resources_unavailable" not in resp_low and "unavailable" not in resp_low:
            old = self._instances[instance_id]
            self._instances[instance_id] = VastInstanceInfo(
                **{**old.__dict__, "actual_status": "running", "cur_state": "running", "intended_status": "running"}
            )
        return resp

    def stop_instance(self, instance_id: int) -> dict[str, Any]:
        self.stop_calls.append(instance_id)
        if instance_id in self._instances:
            old = self._instances[instance_id]
            self._instances[instance_id] = VastInstanceInfo(
                **{**old.__dict__, "actual_status": "exited", "cur_state": "stopped", "intended_status": "stopped"}
            )
        return {"success": True}

    def delete_instance(self, instance_id: int) -> dict[str, Any]:
        self.delete_calls.append(instance_id)
        self._instances.pop(instance_id, None)
        return {"success": True}

    def search_bundles(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        return list(self._bundle_offers)

    def rent_offer(self, offer_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        self.rent_calls.append((offer_id, payload))
        if offer_id in self._rent_responses:
            resp = dict(self._rent_responses[offer_id])
            cid = _to_int_opt(resp.get("new_contract"))
            if cid:
                # Vast STILL creates a stopped Outbid ghost pod even when success=False!
                self._instances[cid] = VastInstanceInfo(
                    instance_id=cid,
                    actual_status="exited",
                    cur_state="stopped",
                    intended_status="stopped",
                    gpu_name="RTX 5090",
                    num_gpus=8,
                    machine_id=88888,
                    dph_base=2.75,
                    dph_total=2.85,
                    min_bid=2.75,
                    is_bid=True,
                    public_ipaddr="",
                    direct_ssh_port=None,
                    ssh_host="",
                    ssh_port=None,
                    status_msg="Outbid",
                )
            return resp

        new_id = self._next_rent_id
        self._next_rent_id += 1
        intended = self._rent_intended_by_offer.get(offer_id, "running")
        actual = "running" if intended == "running" else "exited"
        matched_offer = next((o for o in self._bundle_offers if _to_int(o.get("id"), 0) == offer_id), {})
        offer_gpu = str(matched_offer.get("gpu_name") or "RTX 5090")
        raw_vram = _to_float_opt(matched_offer.get("gpu_ram"))
        offer_vram_mib = (
            (int(round(raw_vram * 1024.0)) if raw_vram < 1024.0 else int(round(raw_vram)))
            if (raw_vram is not None and raw_vram > 0)
            else (97887 if is_high_vram_gpu(None, offer_gpu) else 32607)
        )
        self._instances[new_id] = VastInstanceInfo(
            instance_id=new_id,
            actual_status=actual,
            cur_state=intended,
            intended_status=intended,
            gpu_name=offer_gpu,
            num_gpus=max(1, _to_int(matched_offer.get("num_gpus"), 8)),
            machine_id=_to_int_opt(matched_offer.get("machine_id")) or 88888,
            dph_base=2.70,
            dph_total=2.80,
            min_bid=2.65,
            is_bid=True,
            public_ipaddr="203.0.113.50",
            direct_ssh_port=41234,
            ssh_host="ssh.example.vast.ai",
            ssh_port=14123,
            status_msg="Outbid" if intended == "stopped" else "",
            gpu_ram_mib=offer_vram_mib,
        )
        return {"success": True, "new_contract": new_id}


class _MockOpsExecutor(OpsExecutor):
    """In-memory mock OpsExecutor for 100% offline --self-test."""

    def __init__(
        self,
        *,
        healthy_ports_override: list[int] | None = None,
        healthy_ports_sequence: Sequence[list[int]] | None = None,
        ssh_fail_ids: set[int] | None = None,
    ) -> None:
        super().__init__(sleep_fn=lambda _s: None)
        self._healthy_override = healthy_ports_override
        self._healthy_seq = [list(x) for x in (healthy_ports_sequence or [])]
        self._ssh_fail_ids = set(ssh_fail_ids or ())
        self.onstart_calls: list[tuple[str, int]] = []
        self.heal_calls: list[tuple[str, int]] = []
        self.bootstrap_calls: list[tuple[int, tuple[int, ...]]] = []
        self.cutover_calls: list[tuple[str, tuple[int, ...], int]] = []
        self.bidder_updates: list[tuple[int, tuple[int, ...]]] = []

    def wait_for_running_and_ssh(
        self,
        *,
        vast: VastApiClient,
        instance_id: int,
        key_path: str,
        frp_ssh_port: int | None,
        timeout_sec: int,
        attach_pubkey_on_auth_fail: bool = False,
    ) -> tuple[VastInstanceInfo, str, int]:
        if instance_id in self._ssh_fail_ids:
            raise FailoverError(f"Timed out after {timeout_sec}s waiting for instance #{instance_id} SSH ready.")
        inst = vast.get_instance(instance_id)
        assert inst is not None and inst.actual_status == "running"
        return inst, inst.public_ipaddr or "127.0.0.1", inst.direct_ssh_port or 22

    def trigger_warm_backup_onstart(self, *, key_path: str, host: str, port: int) -> None:
        self.onstart_calls.append((host, port))

    def heal_warm_backup_giz_yes(self, *, key_path: str, host: str, port: int) -> None:
        self.heal_calls.append((host, port))

    def wait_for_backup_ports(
        self,
        *,
        ports: Sequence[int],
        api_key_path: str,
        timeout_sec: int = 120,
    ) -> list[int]:
        if self._healthy_seq:
            return self._healthy_seq.pop(0)
        if self._healthy_override is not None:
            return list(self._healthy_override)
        return list(ports)

    def bootstrap_fresh_pod(
        self,
        *,
        cfg: FailoverConfig,
        inst: VastInstanceInfo,
        ssh_host: str,
        ssh_port: int,
        remote_ports: Sequence[int],
        ssh_remote_port: int,
    ) -> tuple[int, ...]:
        profile = select_gpu_deploy_profile(
            cfg=cfg,
            gpu_name=inst.gpu_name,
            memory_mib=inst.gpu_ram_mib,
            num_gpus=inst.num_gpus,
        )
        effective_ports = build_worker_remote_ports(
            remote_ports,
            num_gpus=profile.num_gpus,
            dp16=profile.dp16,
        )
        self.bootstrap_calls.append((inst.instance_id, effective_ports))
        return effective_ports

    def run_cutover(
        self,
        cutover_script: str,
        ports: Sequence[int],
        overload_delta: int = DEFAULT_OVERLOAD_DELTA,
    ) -> None:
        self.cutover_calls.append((cutover_script, tuple(ports), int(overload_delta)))

    def update_bidder_service(
        self,
        *,
        cfg: FailoverConfig,
        inst: VastInstanceInfo,
        remote_ports: Sequence[int],
        ssh_remote_port: int,
        max_price: float,
    ) -> None:
        self.bidder_updates.append((inst.instance_id, tuple(remote_ports)))


def run_self_test() -> int:
    """Run comprehensive 100% offline unit tests covering all critical failover paths."""
    base_raw = {
        "primary_instance_id": 10000001,
        "primary_ports": [30031, 30032, 30033, 30034, 30035, 30036, 30037, 30038],
        "backup_instance_ids": [],
        "backup_instance_id": 64900001,
        "backup_ports": [30011, 30012, 30013, 30014, 30015, 30016, 30017, 30018],
        "backup_ssh_port": 30023,
        "backup_max_bid": 2.95,
        "backup_readiness_interval_seconds": 300,
        "auto_rent_enabled": True,
        "auto_rent_gpu_name": "RTX 5090",
        "auto_rent_num_gpus": 8,
        "auto_rent_max_price": 2.99,
        "auto_rent_disk_gb": 100,
        "auto_rent_min_ram_gb": 350,
        "auto_rent_min_reliability": 0.97,
        "blocked_machine_ids": [59247],
        "trigger_outage_seconds": 90,
        "poll_interval_seconds": 30,
        "cooldown_after_failover_seconds": 600,
        "gizlang_kv": "nv4",
        "gizlang_drafts": 64,
        "gizlang_slots_5090": 32,
        "gizlang_slots_pro6000": 64,
        "cutover_script": "/opt/sglang/cutover_gizlang_dp8.sh",
        "bidder_service": "vast-dynamic-bidder-pod4.service",
        "ssh_key_path": "/root/.ssh/id_ed25519_vast",
        "proxy_healthz_url": "http://127.0.0.1:30000/healthz",
    }
    cfg = FailoverConfig.from_dict(base_raw)
    assert cfg.backup_instance_ids == (64900001,) and cfg.backup_instance_id == 64900001

    def _inst(
        iid: int,
        actual: str,
        cur: str,
        machine_id: int = 160232,
        min_bid: float = 2.60,
        ip: str = "198.51.100.10",
    ) -> VastInstanceInfo:
        return VastInstanceInfo(
            instance_id=iid,
            actual_status=actual,
            cur_state=cur,
            intended_status=cur,
            gpu_name="RTX 5090",
            num_gpus=8,
            machine_id=machine_id,
            dph_base=min_bid,
            dph_total=min_bid + 0.05,
            min_bid=min_bid,
            is_bid=True,
            public_ipaddr=ip,
            direct_ssh_port=40022,
            ssh_host="ssh.example.vast.ai",
            ssh_port=14022,
        )

    # --- Test 1: Trigger State Machine (Zero False Positives) ---
    st = FailoverState()
    p_ok8 = ProxyHealth(8, 8, "ok", True)
    p_ok1 = ProxyHealth(1, 8, "ok", True)
    p_zero = ProxyHealth(0, 8, "degraded", True)

    ev = evaluate_failover_state(cfg=cfg, state=st, proxy=p_ok8, primary=_inst(10000001, "running", "running"), vast_api_ok=True, now_ts=1000.0)
    assert ev.action == "STANDBY" and st.outage_started_ts is None
    assert "STANDBY: primary #10000001 running, proxy=8/8" in ev.message

    # Primary running but proxy 0/8 -> STILL STANDBY (zero false positive!)
    ev = evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=_inst(10000001, "running", "running"), vast_api_ok=True, now_ts=1030.0)
    assert ev.action == "STANDBY" and st.outage_started_ts is None

    # Primary exited but proxy >=1 -> STILL STANDBY
    ev = evaluate_failover_state(cfg=cfg, state=st, proxy=p_ok1, primary=_inst(10000001, "exited", "stopped"), vast_api_ok=True, now_ts=1060.0)
    assert ev.action == "STANDBY" and st.outage_started_ts is None

    # Transient Vast API failure -> API_ERROR, does not start outage clock
    ev = evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=None, vast_api_ok=False, now_ts=1090.0)
    assert ev.action == "API_ERROR" and st.outage_started_ts is None

    # Confirmed outage starts at t=2000, waits at t=2030 & t=2060, triggers at t=2090
    ev0 = evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=_inst(10000001, "exited", "stopped"), vast_api_ok=True, now_ts=2000.0)
    assert ev0.action == "OUTAGE_WAITING" and st.outage_started_ts == 2000.0
    ev30 = evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=_inst(10000001, "exited", "stopped"), vast_api_ok=True, now_ts=2030.0)
    assert ev30.action == "OUTAGE_WAITING"
    ev60 = evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=_inst(10000001, "exited", "stopped"), vast_api_ok=True, now_ts=2060.0)
    assert ev60.action == "OUTAGE_WAITING"

    # Recovery before 90s resets outage timer cleanly
    ev_rec = evaluate_failover_state(cfg=cfg, state=st, proxy=p_ok1, primary=_inst(10000001, "running", "running"), vast_api_ok=True, now_ts=2070.0)
    assert ev_rec.action == "STANDBY" and st.outage_started_ts is None

    # Missing primary for full 90s -> TRIGGER_FAILOVER
    evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=None, vast_api_ok=True, now_ts=3000.0)
    ev90 = evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=None, vast_api_ok=True, now_ts=3090.0)
    assert ev90.action == "TRIGGER_FAILOVER"

    # Cooldown prevents rapid flapping after failover
    st.last_failover_ts = 3100.0
    st.outage_started_ts = 3200.0
    ev_cd = evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=None, vast_api_ok=True, now_ts=3400.0)
    assert ev_cd.action == "COOLDOWN" and ev_cd.cooldown_remaining == 300.0
    ev_after_cd = evaluate_failover_state(cfg=cfg, state=st, proxy=p_zero, primary=None, vast_api_ok=True, now_ts=3701.0)
    assert ev_after_cd.action == "TRIGGER_FAILOVER"

    # --- Test 2: Offer Filter Strictly Blocks Machine 59247 + Enforces Hard Cap < $3.00/hr (<= $2.99) ---
    offers = [
        # Blocked machine 59247 — cheapest & highest reliability, MUST BE REJECTED!
        {"id": 1, "machine_id": 59247, "verified": True, "rentable": True, "rented": False, "num_gpus": 8, "gpu_name": "RTX 5090", "disk_space": 300, "cpu_ram": 512000, "reliability2": 0.999, "cuda_max_good": 12.9, "dph_total": 1.20, "min_bid": 1.10, "inet_down": 9000},
        # Unverified -> rejected
        {"id": 2, "machine_id": 20001, "verified": False, "rentable": True, "rented": False, "num_gpus": 8, "gpu_name": "RTX 5090", "disk_space": 200, "cpu_ram": 400000, "reliability2": 0.99, "cuda_max_good": 12.9, "dph_total": 2.00, "min_bid": 1.90, "inet_down": 5000},
        # Low RAM (<350 GB = 358400 MB) -> rejected
        {"id": 3, "machine_id": 20002, "verified": True, "rentable": True, "rented": False, "num_gpus": 8, "gpu_name": "RTX 5090", "disk_space": 200, "cpu_ram": 256000, "reliability2": 0.99, "cuda_max_good": 12.9, "dph_total": 2.10, "min_bid": 2.00, "inet_down": 5000},
        # Over hard cap ($3.00+ > $2.99) -> STRICTLY REJECTED!
        {"id": 4, "machine_id": 20003, "verified": True, "rentable": True, "rented": False, "num_gpus": 8, "gpu_name": "RTX 5090", "disk_space": 200, "cpu_ram": 512000, "reliability2": 0.99, "cuda_max_good": 12.9, "dph_total": 3.05, "min_bid": 3.00, "inet_down": 5000},
        # Valid offer B ($2.90 <= $2.99)
        {"id": 5, "machine_id": 88881, "verified": True, "rentable": True, "rented": False, "num_gpus": 8, "gpu_name": "RTX 5090", "disk_space": 200, "cpu_ram": 512000, "reliability2": 0.985, "cuda_max_good": 12.8, "dph_total": 2.90, "min_bid": 2.85, "inet_down": 2500},
        # Valid offer A (cheapest valid < $3.00/hr, not blocked)
        {"id": 6, "machine_id": 88888, "verified": True, "rentable": True, "rented": False, "num_gpus": 8, "gpu_name": "RTX 5090", "disk_space": 150, "cpu_ram": 384000, "reliability2": 0.992, "cuda_max_good": 12.9, "dph_total": 2.75, "min_bid": 2.67, "inet_down": 4000},
    ]
    ranked = filter_and_rank_offers(offers, cfg)
    assert [o["id"] for o in ranked] == [6, 5], f"Offer filter failed: {[o['id'] for o in ranked]}"
    assert all(o["machine_id"] != 59247 for o in ranked), "Machine 59247 slipped through!"
    assert all(o["_effective_price"] <= 2.99 for o in ranked), "Offer >= $3.00/hr slipped through!"

    # --- Test 3: Hard-Cap Bid Formulas (< $3.00/hr), Backwards-Compat Config & Script Gen ---
    assert compute_backup_wakeup_bid(2.67, 2.95) == 2.82
    assert compute_backup_wakeup_bid(2.85, 2.95) == 2.95
    assert compute_auto_rent_bid(2.67, 2.99) == 2.83  # max(2.8302, 2.83) -> 2.83
    assert compute_auto_rent_bid(1.60, 2.99) == 1.76  # max(1.696, 1.76) -> 1.76
    assert compute_auto_rent_bid(2.85, 2.99) == 2.99  # max(3.021, 3.01) clamped to 2.99
    cfg_multi_parse = FailoverConfig.from_dict(
        {**base_raw, "backup_instance_ids": [64900001, 64900002], "backup_instance_id": None}
    )
    assert cfg_multi_parse.backup_instance_ids == (64900001, 64900002)
    assert cfg_multi_parse.backup_instance_id == 64900001
    cfg_default_check = FailoverConfig.from_dict({"primary_instance_id": 10000001})
    assert cfg_default_check.backup_max_bid == 2.95 and cfg_default_check.auto_rent_max_price == 2.99
    assert cfg_default_check.backup_instance_ids == () and cfg_default_check.backup_instance_id is None

    onstart_txt = generate_onstart_sh(num_gpus=8, slots=32, queue=32, kv="nv4", rows=1024, fuse="conv,nv")
    assert 'KV="nv4"' in onstart_txt and "SLOTS=32" in onstart_txt and "QUEUE=32" in onstart_txt
    assert "ROWS=1024" in onstart_txt and 'FUSE="conv,nv"' in onstart_txt
    assert "--drafts" not in onstart_txt and "DRAFTS=64" not in onstart_txt
    assert 'API_KEY_FILE="/opt/giz-ai/api_key.txt"' in onstart_txt
    assert "(setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)" in onstart_txt
    unit_preview = patch_bidder_unit_content(
        None,
        instance_id=88880001,
        gpu_name="RTX 5090",
        remote_ports=cfg.backup_ports,
        ssh_remote_port=cfg.backup_ssh_port,
        direct_host="203.0.113.50",
        direct_port=41234,
        proxy_host="ssh.example.vast.ai",
        proxy_port=14123,
        bounds=compute_bidder_bounds(2.67, 2.75, 2.99),
        ssh_key_path=cfg.ssh_key_path,
    )
    assert "--instance-id 88880001" in unit_preview
    assert "http://127.0.0.1:30011" in unit_preview and "http://127.0.0.1:30018" in unit_preview
    assert "-p 30023 root@127.0.0.1" in unit_preview and "-p 41234 root@203.0.113.50" in unit_preview
    assert "EnvironmentFile=/opt/vast-bidder/.env" in unit_preview

    # --- Test 4: Tier 1 Single Warm Backup (Legacy backup_instance_id) + Config Swap ---
    with tempfile.TemporaryDirectory() as td:
        cfg_p = Path(td) / "config.json"
        cfg_p.write_text(json.dumps(base_raw, indent=2), encoding="utf-8")
        mock_vast = _MockVastClient(
            instances={
                10000001: _inst(10000001, "exited", "stopped", machine_id=160232, min_bid=4.26),
                64900001: _inst(64900001, "exited", "stopped", machine_id=77700, min_bid=2.67),
            },
            host_min_by_machine={77700: 2.67},
            start_responses={64900001: {"success": True}},
            bundle_offers=offers,
        )
        mock_ops = _MockOpsExecutor()
        st1 = FailoverState(outage_started_ts=1000.0)
        res1 = execute_failover(
            cfg=cfg, state=st1, vast=mock_vast, ops=mock_ops, config_path=cfg_p, old_primary_exists=True, now_ts=1100.0
        )
        assert res1.success and res1.tier == "tier1_warm_backup" and res1.new_instance_id == 64900001
        assert mock_vast.bid_calls == [(64900001, 2.82)], f"Unexpected bids: {mock_vast.bid_calls}"
        assert mock_vast.stop_calls == []
        assert mock_vast.rent_calls == [], "Tier 2 must NOT run when Tier 1 succeeds!"
        assert len(mock_ops.cutover_calls) == 1 and mock_ops.cutover_calls[0][1] == cfg.backup_ports
        assert len(mock_ops.bidder_updates) == 1 and mock_ops.bidder_updates[0][0] == 64900001
        swapped = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert swapped["primary_instance_id"] == 64900001
        assert swapped["backup_instance_ids"] == [10000001]
        assert swapped["backup_instance_id"] == 10000001
        assert swapped["primary_ports"] == list(cfg.backup_ports)
        assert swapped["backup_ports"] == list(cfg.primary_ports)

    # --- Test 5: Multi-Backup Chain (a) Backup #1 resources_unavailable -> explicitly stopped -> Backup #2 succeeds ---
    with tempfile.TemporaryDirectory() as td:
        raw_chain = dict(base_raw, backup_instance_ids=[64900001, 64900002], backup_instance_id=None)
        cfg_chain = FailoverConfig.from_dict(raw_chain)
        cfg_p = Path(td) / "config.json"
        cfg_p.write_text(json.dumps(raw_chain, indent=2), encoding="utf-8")
        mock_vast = _MockVastClient(
            instances={
                10000001: _inst(10000001, "exited", "stopped", machine_id=160232, min_bid=4.26),
                64900001: _inst(64900001, "exited", "stopped", machine_id=77701, min_bid=2.82, ip="198.51.100.11"),
                64900002: _inst(64900002, "exited", "stopped", machine_id=77702, min_bid=2.67, ip="198.51.100.12"),
            },
            host_min_by_machine={77701: 2.82, 77702: 2.67},
            start_responses={
                64900001: {"success": False, "error": "resources_unavailable"},
                64900002: {"success": True},
            },
            bundle_offers=offers,
        )
        mock_ops = _MockOpsExecutor()
        st_m1 = FailoverState(outage_started_ts=1500.0)
        res_m1 = execute_failover(
            cfg=cfg_chain, state=st_m1, vast=mock_vast, ops=mock_ops, config_path=cfg_p, old_primary_exists=True, now_ts=1600.0
        )
        assert res_m1.success and res_m1.tier == "tier1_warm_backup" and res_m1.new_instance_id == 64900002
        assert mock_vast.bid_calls == [(64900001, 2.95), (64900002, 2.82)]
        assert mock_vast.start_calls == [64900001, 64900002]
        assert mock_vast.stop_calls == [64900001], f"Backup #1 MUST be explicitly stopped! Got {mock_vast.stop_calls}"
        assert mock_vast.rent_calls == [], "Tier 2 must NOT run when Backup #2 succeeds!"
        assert mock_ops.onstart_calls == [("198.51.100.12", 40022)]
        assert len(mock_ops.cutover_calls) == 1 and mock_ops.cutover_calls[0][1] == cfg_chain.backup_ports
        assert len(mock_ops.bidder_updates) == 1 and mock_ops.bidder_updates[0][0] == 64900002
        swapped_m1 = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert swapped_m1["primary_instance_id"] == 64900002
        assert swapped_m1["backup_instance_ids"] == [64900001, 10000001], (
            f"Old primary must move to end of backup_instance_ids, got {swapped_m1['backup_instance_ids']}"
        )
        assert swapped_m1["backup_instance_id"] == 64900001

    # --- Test 6: Multi-Backup Chain — Backup #1 SSH failure -> explicitly stopped -> Backup #2 succeeds ---
    with tempfile.TemporaryDirectory() as td:
        raw_chain = dict(base_raw, backup_instance_ids=[64900001, 64900002], backup_instance_id=None)
        cfg_chain = FailoverConfig.from_dict(raw_chain)
        cfg_p = Path(td) / "config.json"
        cfg_p.write_text(json.dumps(raw_chain, indent=2), encoding="utf-8")
        mock_vast = _MockVastClient(
            instances={
                10000001: _inst(10000001, "exited", "stopped", machine_id=160232),
                64900001: _inst(64900001, "exited", "stopped", machine_id=77701, min_bid=2.82, ip="198.51.100.11"),
                64900002: _inst(64900002, "exited", "stopped", machine_id=77702, min_bid=2.67, ip="198.51.100.12"),
            },
            host_min_by_machine={77701: 2.82, 77702: 2.67},
            start_responses={64900001: {"success": True}, 64900002: {"success": True}},
            bundle_offers=offers,
        )
        mock_ops = _MockOpsExecutor(ssh_fail_ids={64900001})
        st_ssh = FailoverState(outage_started_ts=1700.0)
        res_ssh = execute_failover(
            cfg=cfg_chain, state=st_ssh, vast=mock_vast, ops=mock_ops, config_path=cfg_p, old_primary_exists=True, now_ts=1800.0
        )
        assert res_ssh.success and res_ssh.tier == "tier1_warm_backup" and res_ssh.new_instance_id == 64900002
        assert mock_vast.start_calls == [64900001, 64900002]
        assert mock_vast.stop_calls == [64900001], f"SSH-failed Backup #1 must be explicitly stopped! Got {mock_vast.stop_calls}"
        assert mock_vast.get_instance(64900001).cur_state == "stopped"
        assert mock_vast.rent_calls == []

    # --- Test 7: Multi-Backup Chain (b) BOTH Backup #1 & #2 unavailable -> both stopped -> Tier 2 Auto-Rent ---
    with tempfile.TemporaryDirectory() as td:
        raw_chain = dict(base_raw, backup_instance_ids=[64900001, 64900002], backup_instance_id=None)
        cfg_chain = FailoverConfig.from_dict(raw_chain)
        cfg_p = Path(td) / "config.json"
        cfg_p.write_text(json.dumps(raw_chain, indent=2), encoding="utf-8")
        mock_vast = _MockVastClient(
            instances={
                10000001: _inst(10000001, "exited", "stopped", machine_id=160232),
                64900001: _inst(64900001, "exited", "stopped", machine_id=77701, min_bid=2.82),
                64900002: _inst(64900002, "exited", "stopped", machine_id=77702, min_bid=2.67),
            },
            host_min_by_machine={77701: 2.82, 77702: 2.67},
            start_responses={
                64900001: {"success": False, "error": "resources_unavailable"},
                64900002: {"success": False, "error": "resources_unavailable"},
            },
            bundle_offers=offers,
            next_rent_id=88880001,
        )
        mock_ops = _MockOpsExecutor()
        st2 = FailoverState(outage_started_ts=2000.0)
        res2 = execute_failover(
            cfg=cfg_chain, state=st2, vast=mock_vast, ops=mock_ops, config_path=cfg_p, old_primary_exists=True, now_ts=2100.0
        )
        assert res2.success and res2.tier == "tier2_auto_rent" and res2.new_instance_id == 88880001
        assert mock_vast.start_calls == [64900001, 64900002]
        assert mock_vast.stop_calls == [64900001, 64900002], (
            f"Both unavailable backups must be explicitly stopped! Got {mock_vast.stop_calls}"
        )
        assert len(mock_vast.rent_calls) == 1 and mock_vast.rent_calls[0][0] == 6, (
            f"Expected Tier 2 to rent offer #6 (machine 88888, skipping 59247), got {mock_vast.rent_calls}"
        )
        assert mock_vast.rent_calls[0][1]["price"] == 2.83  # max(2.67*1.06, 2.67+0.16)
        assert len(mock_ops.bootstrap_calls) == 1 and mock_ops.bootstrap_calls[0][0] == 88880001
        assert len(mock_ops.cutover_calls) == 1 and mock_ops.bidder_updates[0][0] == 88880001
        swapped2 = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert swapped2["primary_instance_id"] == 88880001
        assert swapped2["backup_instance_ids"] == [64900001, 64900002, 10000001]
        assert swapped2["backup_instance_id"] == 64900001

    # --- Test 8: Empty backup_instance_ids & backup_instance_id=None -> Direct Tier 2 Auto-Rent ---
    with tempfile.TemporaryDirectory() as td:
        raw_nobak = dict(base_raw, backup_instance_ids=[], backup_instance_id=None)
        cfg_nobak = FailoverConfig.from_dict(raw_nobak)
        cfg_p = Path(td) / "config.json"
        cfg_p.write_text(json.dumps(raw_nobak, indent=2), encoding="utf-8")
        mock_vast = _MockVastClient(instances={}, bundle_offers=offers, next_rent_id=88880002)
        mock_ops = _MockOpsExecutor()
        st3 = FailoverState(outage_started_ts=3000.0)
        res3 = execute_failover(
            cfg=cfg_nobak, state=st3, vast=mock_vast, ops=mock_ops, config_path=cfg_p, old_primary_exists=False, now_ts=3100.0
        )
        assert res3.success and res3.tier == "tier2_auto_rent" and res3.new_instance_id == 88880002
        assert mock_vast.start_calls == []
        swapped3 = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert swapped3["primary_instance_id"] == 88880002
        assert swapped3["backup_instance_ids"] == []
        assert swapped3["backup_instance_id"] is None

    # --- Test 9: Unbiased Standby Backup Readiness Telemetry + 5-Min Cadence ---
    raw_ready_cfg = dict(
        base_raw,
        backup_instance_ids=[70001, 70002, 70003, 70004, 70005],
        backup_instance_id=None,
        backup_max_bid=2.95,
    )
    cfg_ready = FailoverConfig.from_dict(raw_ready_cfg)
    ready_instances = {
        70001: _inst(70001, "exited", "stopped", machine_id=91001, min_bid=2.67),  # Free 8/8, <=2.95 -> ready=True
        70002: _inst(70002, "exited", "stopped", machine_id=91002, min_bid=2.67),  # Another renter sitting on host -> ready=False
        70003: _inst(70003, "exited", "stopped", machine_id=91003, min_bid=2.60),  # Only 4/8 free -> ready=False
        70004: _inst(70004, "exited", "stopped", machine_id=91004, min_bid=3.20),  # Free 8/8 but min_bid > 2.95 -> ready=False
        # 70005 intentionally missing from /api/v1/instances/ -> state=missing, ready=False
    }
    ready_bundles = {
        91001: [{"machine_id": 91001, "num_gpus": 8, "gpu_ids": list(range(8)), "rentable": True, "rented": False, "min_bid": 2.67}],
        91002: [{"machine_id": 91002, "num_gpus": 8, "gpu_ids": list(range(8)), "rentable": True, "rented": True, "min_bid": 2.67}],
        91003: [
            {"machine_id": 91003, "num_gpus": 4, "gpu_ids": [1, 2, 3, 4], "rentable": True, "rented": False, "min_bid": 1.30},
            {"machine_id": 91003, "num_gpus": 8, "gpu_ids": [1, 2, 3, 4, 5, 6, 7, 8], "rentable": True, "rented": True, "min_bid": 2.60},
        ],
        91004: [{"machine_id": 91004, "num_gpus": 8, "gpu_ids": list(range(8)), "rentable": True, "rented": False, "min_bid": 3.20}],
    }
    mock_vast_r = _MockVastClient(instances=ready_instances, machine_bundles=ready_bundles)
    st_r = FailoverState()
    updated_first = refresh_backups_readiness(
        cfg=cfg_ready, state=st_r, vast=mock_vast_r, instances=ready_instances, now_ts=5000.0
    )
    assert updated_first is True
    br = st_r.backups_readiness
    assert br["70001"] == {
        "state": "exited",
        "machine_id": 91001,
        "host_free_gpus": 8,
        "host_rentable": True,
        "host_min_bid": 2.67,
        "ready_for_fast_wake": True,
    }, f"Unexpected 70001 readiness: {br['70001']}"
    assert br["70002"]["host_free_gpus"] == 0 and br["70002"]["host_rentable"] is True and br["70002"]["ready_for_fast_wake"] is False
    assert br["70003"]["host_free_gpus"] == 4 and br["70003"]["ready_for_fast_wake"] is False
    assert br["70004"]["host_free_gpus"] == 8 and br["70004"]["host_min_bid"] == 3.2 and br["70004"]["ready_for_fast_wake"] is False
    assert br["70005"] == {
        "state": "missing",
        "machine_id": None,
        "host_free_gpus": 0,
        "host_rentable": False,
        "host_min_bid": None,
        "ready_for_fast_wake": False,
    }
    queries_after_first = len(mock_vast_r.machine_bundle_queries)
    assert queries_after_first == 4

    # Within 5-minute window (t+120s): MUST NOT re-query Vast bundles
    updated_throttled = refresh_backups_readiness(
        cfg=cfg_ready, state=st_r, vast=mock_vast_r, instances=ready_instances, now_ts=5120.0
    )
    assert updated_throttled is False and len(mock_vast_r.machine_bundle_queries) == queries_after_first

    # After 5 minutes (t+301s): refreshes cleanly
    updated_after_5m = refresh_backups_readiness(
        cfg=cfg_ready, state=st_r, vast=mock_vast_r, instances=ready_instances, now_ts=5301.0
    )
    assert updated_after_5m is True and len(mock_vast_r.machine_bundle_queries) == queries_after_first + 4

    # State round-trip serialization preserves backups_readiness accurately
    rt_state = FailoverState.from_dict(st_r.to_dict())
    assert rt_state.backups_readiness == st_r.backups_readiness
    assert rt_state.last_backups_readiness_ts == 5301.0

    # --- Test 10: Tier 2 Outbid Ghost-Pod Protection (success=False + new_contract & intended_status=stopped -> immediate DELETE -> Candidate #2) ---
    with tempfile.TemporaryDirectory() as td:
        raw_t10 = dict(base_raw, backup_instance_ids=[], backup_instance_id=None)
        cfg_t10 = FailoverConfig.from_dict(raw_t10)
        cfg_p = Path(td) / "config.json"
        cfg_p.write_text(json.dumps(raw_t10, indent=2), encoding="utf-8")

        # 10a: Candidate #1 (offer #6) returns HTTP 200 {"success": False, "new_contract": 99990001} -> IMMEDIATE DELETE -> Candidate #2 (offer #5) succeeds!
        mock_vast_10a = _MockVastClient(
            instances={},
            bundle_offers=offers,
            rent_responses={6: {"success": False, "new_contract": 99990001, "msg": "outbid"}},
            next_rent_id=99990002,
        )
        mock_ops_10a = _MockOpsExecutor()
        st_10a = FailoverState(outage_started_ts=6000.0)
        res_10a = execute_failover(
            cfg=cfg_t10, state=st_10a, vast=mock_vast_10a, ops=mock_ops_10a, config_path=cfg_p, old_primary_exists=False, now_ts=6100.0
        )
        assert res_10a.success and res_10a.tier == "tier2_auto_rent" and res_10a.new_instance_id == 99990002
        assert [c[0] for c in mock_vast_10a.rent_calls] == [6, 5], f"Expected offers [6, 5], got {mock_vast_10a.rent_calls}"
        assert mock_vast_10a.rent_calls[0][1]["price"] == 2.83  # min(2.99, max(2.67*1.06, 2.67+0.16))
        assert mock_vast_10a.rent_calls[1][1]["price"] == 2.99  # min(2.99, max(2.85*1.06, 2.85+0.16)) clamped
        assert mock_vast_10a.delete_calls == [99990001], (
            f"Outbid ghost contract 99990001 MUST be deleted immediately! Got {mock_vast_10a.delete_calls}"
        )
        assert 99990001 not in mock_vast_10a.list_instances(), "Deleted ghost contract still present!"

        # 10b: Candidate #1 returns {"success": True, "new_contract": 99990003} BUT intended_status=="stopped" -> IMMEDIATE DELETE -> Candidate #2 succeeds!
        cfg_p.write_text(json.dumps(raw_t10, indent=2), encoding="utf-8")
        mock_vast_10b = _MockVastClient(
            instances={},
            bundle_offers=offers,
            rent_intended_status_by_offer={6: "stopped", 5: "running"},
            next_rent_id=99990003,
        )
        mock_ops_10b = _MockOpsExecutor()
        st_10b = FailoverState(outage_started_ts=7000.0)
        res_10b = execute_failover(
            cfg=cfg_t10, state=st_10b, vast=mock_vast_10b, ops=mock_ops_10b, config_path=cfg_p, old_primary_exists=False, now_ts=7100.0
        )
        assert res_10b.success and res_10b.tier == "tier2_auto_rent" and res_10b.new_instance_id == 99990004
        assert mock_vast_10b.delete_calls == [99990003], (
            f"Stopped/outbid contract 99990003 MUST be deleted immediately! Got {mock_vast_10b.delete_calls}"
        )
        assert 99990003 not in mock_vast_10b.list_instances()

    # --- Test 11: GIZ_YES=1 Auto-Heal Safeguard (Tier 1 mid-poll SSH heal + Tier 2 scripts) ---
    heal_cmd = build_giz_yes_heal_command()
    for needle in (
        "export GIZ_YES=1",
        "export HOME=/root",
        "unset PROFILE",
        "/opt/giz-ai/launch_gpu.sh",
        "sed -i",
        "component add llm || true",
        "/opt/giz-ai/bin/gizlang",
        "/var/log/onstart-heal.log",
    ):
        assert needle in heal_cmd, f"Heal command missing {needle!r}"

    launch_gpu_txt = generate_launch_gpu_sh(num_gpus=8, slots=32, queue=32, kv="nv4", rows=1024, fuse="conv,nv")
    for script_name, script_txt in (("launch_gpu.sh", launch_gpu_txt), ("onstart.sh", onstart_txt)):
        for needle in (
            "export GIZ_YES=1",
            "export HOME=/root",
            "unset PROFILE",
            "gizlang",
            "component add llm || true",
        ):
            assert needle in script_txt, f"Tier 2 {script_name} missing {needle!r}"

    # Simulate #10000002 waking with 0 healthy ports on first poll -> triggers GIZ_YES=1 SSH heal -> 8/8 healthy on poll #2
    with tempfile.TemporaryDirectory() as td:
        raw_t11 = dict(base_raw, backup_instance_ids=[10000002], backup_instance_id=10000002)
        cfg_t11 = FailoverConfig.from_dict(raw_t11)
        cfg_p = Path(td) / "config.json"
        cfg_p.write_text(json.dumps(raw_t11, indent=2), encoding="utf-8")
        mock_vast_11 = _MockVastClient(
            instances={
                10000001: _inst(10000001, "exited", "stopped", machine_id=160232, min_bid=4.26),
                10000002: _inst(10000002, "exited", "stopped", machine_id=29875, min_bid=2.67, ip="198.51.100.41"),
            },
            host_min_by_machine={29875: 2.67},
            start_responses={10000002: {"success": True}},
            bundle_offers=offers,
        )
        mock_ops_11 = _MockOpsExecutor(
            healthy_ports_sequence=[[], list(cfg_t11.backup_ports)],
        )
        st_11 = FailoverState(outage_started_ts=8000.0)
        res_11 = execute_failover(
            cfg=cfg_t11, state=st_11, vast=mock_vast_11, ops=mock_ops_11, config_path=cfg_p, old_primary_exists=True, now_ts=8100.0
        )
        assert res_11.success and res_11.tier == "tier1_warm_backup" and res_11.new_instance_id == 10000002
        assert mock_ops_11.heal_calls == [("198.51.100.41", 40022)], (
            f"Expected mid-poll GIZ_YES=1 SSH heal call on #10000002, got {mock_ops_11.heal_calls}"
        )
        assert mock_vast_11.stop_calls == [], "Healed backup #10000002 must NOT be stopped!"
        assert mock_vast_11.rent_calls == [], "Tier 2 must NOT run when heal succeeds!"
        assert len(mock_ops_11.cutover_calls) == 1 and mock_ops_11.cutover_calls[0][2] == 5
        assert mock_ops_11.bidder_updates[0][0] == 10000002

    has_bash = shutil.which("bash") is not None

    def _assert_bash_syntax(name: str, content: str) -> None:
        if not has_bash:
            return
        with tempfile.NamedTemporaryFile("w", suffix=".sh", encoding="utf-8", newline="\n", delete=False) as tf:
            tf.write(content)
            tmp_path = tf.name
        try:
            chk = subprocess.run(["bash", "-n", tmp_path], capture_output=True, text=True, timeout=15)
            assert chk.returncode == 0, f"bash -n failed for {name}: {chk.stderr}"
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # --- Test 12: VRAM-Aware 32 GB RTX 5090 (DP=8 Max-TPS, NO --drafts 64, numactl->taskset, poolCount=48) ---
    prof_5090 = select_gpu_deploy_profile(cfg=cfg, gpu_name="RTX 5090", memory_mib=32607, num_gpus=8)
    assert not prof_5090.dp16 and prof_5090.workers_per_gpu == 1 and prof_5090.total_workers == 8
    assert prof_5090.kv == "nv4" and prof_5090.rows == 1024 and prof_5090.fuse == "conv,nv"
    assert prof_5090.slots == 32 and prof_5090.queue == 32 and prof_5090.drafts == 0
    assert prof_5090.pool_count == 48 and not prof_5090.use_mps

    ports_5090 = build_worker_remote_ports(cfg.backup_ports, num_gpus=8, dp16=False)
    assert ports_5090 == (30011, 30012, 30013, 30014, 30015, 30016, 30017, 30018)

    launch_5090 = generate_launch_gpu_sh(num_gpus=8, memory_mib=32607, gpu_name="RTX 5090")
    onstart_5090 = generate_onstart_sh(num_gpus=8, memory_mib=32607, gpu_name="RTX 5090")
    frpc_5090 = generate_frpc_toml(
        vps_public_ip="203.0.113.10",
        frp_server_port=7000,
        frp_token="test-token-placeholder",
        proxy_prefix="giz-fo-5090",
        remote_ports=ports_5090,
        ssh_remote_port=30023,
        dp16=False,
        num_gpus=8,
    )
    for needle in (
        'KV="nv4"',
        "ROWS=1024",
        'FUSE="conv,nv"',
        "SLOTS=32",
        "QUEUE=32",
        "CONTEXT=262144",
        "--rows",
        "--fuse",
        'GIZ_AI_API_KEY="${API_KEY}"',
        "export GIZ_YES=1",
        "export HOME=/root",
        "unset PROFILE",
        'PIN_CMD=(numactl --cpunodebind="${NODE}")',
        'PIN_CMD+=(taskset -c "${CPU_LIST}")',
        "SHM_GB * 76",
        '"${CACHE_GB}" -lt 8',
        '"${CACHE_GB}" -gt 36',
    ):
        assert needle in launch_5090, f"5090 DP=8 launch_gpu.sh missing {needle!r}"
    assert "--drafts" not in launch_5090 and "--api-key" not in launch_5090 and "--reserve" not in launch_5090
    assert launch_5090.index("numactl --cpunodebind") < launch_5090.index('PIN_CMD+=(taskset -c "${CPU_LIST}")'), (
        "taskset MUST be appended AFTER numactl!"
    )
    assert "(setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)" in onstart_5090
    assert "PIDS+=($!)" in onstart_5090 and 'wait "${PIDS[@]}"' in onstart_5090
    assert not re.search(r"(?m)^\s*wait\s*$", onstart_5090), "Bare `wait` forbidden in onstart.sh!"
    assert "transport.poolCount = 48" in frpc_5090
    assert frpc_5090.count("[[proxies]]") == 9  # 8 GPUs + 1 SSH
    _assert_bash_syntax("launch_gpu_5090_dp8.sh", launch_5090)
    _assert_bash_syntax("onstart_5090_dp8.sh", onstart_5090)

    # --- Test 13: VRAM-Aware >=80 GB PRO 6000 / H100 / H200 (DP=16 + Multi-GPU CUDA MPS, poolCount=24, 16-port Cutover) ---
    prof_pro6000 = select_gpu_deploy_profile(cfg=cfg, gpu_name="RTX PRO 6000 WS", memory_mib=97887, num_gpus=8)
    prof_h100 = select_gpu_deploy_profile(cfg=cfg, gpu_name="H100 SXM", memory_mib=81920, num_gpus=8)
    for prof_hi in (prof_pro6000, prof_h100):
        assert prof_hi.dp16 and prof_hi.workers_per_gpu == 2 and prof_hi.total_workers == 16
        assert prof_hi.kv == "8" and prof_hi.rows == 1024 and prof_hi.fuse == "conv,nv"
        assert prof_hi.slots == 16 and prof_hi.queue == 16 and prof_hi.drafts == 0
        assert prof_hi.use_mps and prof_hi.pool_count == 24 and prof_hi.cache_gb_target == 18
        assert prof_hi.slot_a_reserve_bytes == 51539607552 and prof_hi.slot_b_reserve_bytes == 1073741824

    ports_dp16 = build_worker_remote_ports(cfg.backup_ports, num_gpus=8, dp16=True)
    assert ports_dp16 == (
        30011, 30012, 30013, 30014, 30015, 30016, 30017, 30018,
        30051, 30052, 30053, 30054, 30055, 30056, 30057, 30058,
    )
    launch_dp16 = generate_launch_gpu_sh(num_gpus=8, memory_mib=97887, gpu_name="RTX PRO 6000 WS")
    onstart_dp16 = generate_onstart_sh(num_gpus=8, memory_mib=97887, gpu_name="RTX PRO 6000 WS")
    frpc_dp16 = generate_frpc_toml(
        vps_public_ip="203.0.113.10",
        frp_server_port=7000,
        frp_token="test-token-placeholder",
        proxy_prefix="giz-fo-pro6000",
        remote_ports=ports_dp16,
        ssh_remote_port=30023,
        dp16=True,
        num_gpus=8,
    )
    for needle in (
        'KV="8"',
        "ROWS=1024",
        'FUSE="conv,nv"',
        "SLOTS=16",
        "QUEUE=16",
        "RESERVE_A=51539607552",
        "RESERVE_B=1073741824",
        "BASE_PORT_A=30001",
        "BASE_PORT_B=30051",
        "CACHE_GB=18",
        '--reserve "${RESERVE}"',
        'GIZ_AI_API_KEY="${API_KEY}"',
        "pgrep -x nvidia-cuda-mps-control",
        "unset CUDA_MPS_PIPE_DIRECTORY",
        'PIN_CMD=(numactl --cpunodebind="${NODE}")',
        'PIN_CMD+=(taskset -c "${CPU_LIST}")',
        "per_worker = min(12,",
    ):
        assert needle in launch_dp16, f"PRO 6000 DP=16 launch_gpu.sh missing {needle!r}"
    assert "--drafts" not in launch_dp16 and "--api-key" not in launch_dp16
    assert launch_dp16.index("numactl --cpunodebind") < launch_dp16.index('PIN_CMD+=(taskset -c "${CPU_LIST}")')

    for needle in (
        "if ! pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1; then",
        'rm -rf "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"',
        "nvidia-cuda-mps-control -d",
        "falling back gracefully",
        "(setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)",
        "Stage 1/2: Booting Slot A",
        "Stage 2/2: Booting Slot B",
        "PIDS+=($!)",
        'wait "${PIDS[@]}"',
    ):
        assert needle in onstart_dp16, f"PRO 6000 DP=16 onstart.sh missing {needle!r}"
    assert "[ ! -S /tmp/nvidia-mps/control ]" not in onstart_dp16, "Must NEVER check stale MPS socket alone!"
    assert not re.search(r"(?m)^\s*wait\s*$", onstart_dp16), "Bare `wait` forbidden in DP=16 onstart.sh!"
    assert onstart_dp16.index("Stage 1/2 complete") < onstart_dp16.index("Stage 2/2: Booting Slot B")

    assert "transport.poolCount = 24" in frpc_dp16
    assert frpc_dp16.count("[[proxies]]") == 17  # 8 Slot A + 8 Slot B + 1 SSH
    assert "localPort = 30001" in frpc_dp16 and "remotePort = 30011" in frpc_dp16
    assert "localPort = 30051" in frpc_dp16 and "remotePort = 30051" in frpc_dp16
    assert 'name = "giz-fo-pro6000-gpu7b"' in frpc_dp16 and "remotePort = 30058" in frpc_dp16
    assert 16 * 24 <= 512
    _assert_bash_syntax("launch_gpu_pro6000_dp16.sh", launch_dp16)
    _assert_bash_syntax("onstart_pro6000_dp16.sh", onstart_dp16)

    # Full Tier 2 mock failover for 8x RTX PRO 6000 WS -> cuts over ALL 16 ports with --overload-delta 5
    with tempfile.TemporaryDirectory() as td:
        raw_hi = dict(
            base_raw,
            backup_instance_ids=[],
            backup_instance_id=None,
            auto_rent_gpu_name="RTX PRO 6000 WS",
        )
        cfg_hi = FailoverConfig.from_dict(raw_hi)
        cfg_p = Path(td) / "config.json"
        cfg_p.write_text(json.dumps(raw_hi, indent=2), encoding="utf-8")
        hi_offers = [
            {
                "id": 77,
                "machine_id": 160999,
                "verified": True,
                "rentable": True,
                "rented": False,
                "num_gpus": 8,
                "gpu_name": "RTX PRO 6000 WS",
                "gpu_ram": 97887,
                "disk_space": 200,
                "cpu_ram": 768000,
                "reliability2": 0.995,
                "cuda_max_good": 12.9,
                "dph_total": 2.85,
                "min_bid": 2.75,
                "inet_down": 5000,
            }
        ]
        mock_vast_hi = _MockVastClient(instances={}, bundle_offers=hi_offers, next_rent_id=88880016)
        mock_ops_hi = _MockOpsExecutor()
        st_hi = FailoverState(outage_started_ts=9000.0)
        res_hi = execute_failover(
            cfg=cfg_hi, state=st_hi, vast=mock_vast_hi, ops=mock_ops_hi, config_path=cfg_p, old_primary_exists=False, now_ts=9100.0
        )
        assert res_hi.success and res_hi.tier == "tier2_auto_rent" and res_hi.new_instance_id == 88880016
        assert len(res_hi.new_ports) == 16 and res_hi.new_ports == ports_dp16
        assert mock_ops_hi.cutover_calls == [("/opt/sglang/cutover_gizlang_dp8.sh", ports_dp16, 5)]
        swapped_hi = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert swapped_hi["primary_ports"] == list(ports_dp16)

    # --- Test 14: Tier 1 Warm-Backup Auto-Heal Flag Upgrader (strips --drafts 64, adds --rows 1024 --fuse conv,nv) ---
    assert "--rows 1024" in heal_cmd and "--fuse conv,nv" in heal_cmd and "PY_MAXTPS_HEAL" in heal_cmd
    with tempfile.TemporaryDirectory() as td:
        legacy_launch = Path(td) / "launch_gpu.sh"
        legacy_launch.write_text(
            textwrap.dedent(
                """\
                #!/usr/bin/env bash
                set -u
                DRAFTS=64
                exec /opt/giz-ai/bin/giz ai serve \\
                    --host 127.0.0.1 \\
                    --port 30001 \\
                    --slots 32 \\
                    --queue 0 \\
                    --kv nv4 \\
                    --drafts 64 \\
                    --context 262144 \\
                    gizai/Qwen4-35B-A3B-Gizlang-NV4=/opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4
                """
            ),
            encoding="utf-8",
            newline="\n",
        )
        if has_bash:
            up_res = subprocess.run(
                [sys.executable, "-c", _WARM_BACKUP_FLAG_UPGRADE_PY, str(legacy_launch)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert up_res.returncode == 0, f"Flag upgrader failed: {up_res.stderr}"
            upgraded = legacy_launch.read_text(encoding="utf-8")
            assert "DRAFTS=0" in upgraded and "--drafts 64" not in upgraded
            assert "--queue 32" in upgraded and "--queue 0" not in upgraded
            assert "--rows 1024" in upgraded and "--fuse conv,nv" in upgraded
            _assert_bash_syntax("healed_launch_gpu.sh", upgraded)
            # Idempotency: second run does not duplicate flags
            subprocess.run(
                [sys.executable, "-c", _WARM_BACKUP_FLAG_UPGRADE_PY, str(legacy_launch)],
                check=True,
                timeout=15,
            )
            upgraded2 = legacy_launch.read_text(encoding="utf-8")
            assert upgraded2 == upgraded and upgraded2.count("--rows 1024") == 1 and upgraded2.count("--fuse conv,nv") == 1

    # --- Test 15: cutover_gizlang_dp8.sh Verification (OVERLOAD_DELTA=5, 8 & 16 ports, Channels #2/#3 stay DISABLED!) ---
    cutover_path = Path(cfg.cutover_script)
    if cutover_path.is_file():
        cutover_txt = cutover_path.read_text(encoding="utf-8")
        assert 'OVERLOAD_DELTA="5"' in cutover_txt, "cutover_gizlang_dp8.sh lost OVERLOAD_DELTA=5!"
        assert "--overload-delta)" in cutover_txt, "cutover_gizlang_dp8.sh must support --overload-delta!"
        assert "UPDATE channels SET status = 2 WHERE id IN (1, 2, 3)" in cutover_txt
        assert "UPDATE abilities SET enabled = 0 WHERE channel_id IN (1, 2, 3)" in cutover_txt
        assert "(2, \"vast-gpu0-gizlang\",              63, 1" not in cutover_txt
        assert "(3, \"vast-gpu1-gizlang\",              63, 1" not in cutover_txt
        _assert_bash_syntax("cutover_gizlang_dp8.sh", cutover_txt)

        # Extract and execute the actual SQLite block from cutover_gizlang_dp8.sh against an isolated temp DB
        m_sql = re.search(
            r'db_path, bak_path, target_model, models_csv, model_mapping_json = sys\.argv\[1:6\].*?(?=\nPY\n)',
            cutover_txt,
            flags=re.S,
        )
        assert m_sql is not None, "Could not extract SQLite update block from cutover_gizlang_dp8.sh"
        sql_script = "import os, sqlite3, sys\n" + m_sql.group(0)
        with tempfile.TemporaryDirectory() as td:
            tdb = Path(td) / "test-one-api.db"
            tbak = Path(td) / "test-one-api.db.bak"
            conn = sqlite3.connect(str(tdb))
            conn.execute(
                'CREATE TABLE channels (id INTEGER PRIMARY KEY, name TEXT, type INTEGER, status INTEGER, '
                'priority INTEGER, base_url TEXT, models TEXT, model_mapping TEXT, test_model TEXT, '
                '"group" TEXT, weight INTEGER, tag TEXT)'
            )
            conn.execute(
                'CREATE TABLE abilities ("group" TEXT, model TEXT, channel_id INTEGER, enabled INTEGER, '
                'priority INTEGER, weight INTEGER, tag TEXT, PRIMARY KEY ("group", model, channel_id))'
            )
            for cid, cname, burl in (
                (1, "packet-rtx6000-gpu1", "http://127.0.0.1:8000"),
                (2, "vast-gpu0-gizlang", "http://127.0.0.1:30031"),
                (3, "vast-gpu1-gizlang", "http://127.0.0.1:30032"),
                (4, "vast-dp8-gizlang-sticky-router", "http://127.0.0.1:30000"),
            ):
                # Deliberately start ALL channels enabled=1/status=1 to prove cutover disables #1/#2/#3!
                conn.execute(
                    'INSERT INTO channels VALUES (?, ?, 63, 1, 20, ?, "m", "{}", "m", "default", 100, "")',
                    (cid, cname, burl),
                )
                conn.execute(
                    'INSERT INTO abilities VALUES ("default", "gizai/Qwen4-35B-A3B-Gizlang-NV4", ?, 1, 20, 100, "")',
                    (cid,),
                )
            conn.commit()
            conn.close()

            run_sql = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    sql_script,
                    str(tdb),
                    str(tbak),
                    DEFAULT_MODEL_REPO,
                    f"Qwen/Qwen4-35B-A3B-FP8,RadixArk/Qwen4-35B-A3B-NVFP4,{DEFAULT_MODEL_REPO}",
                    json.dumps(
                        {
                            "Qwen/Qwen4-35B-A3B-FP8": DEFAULT_MODEL_REPO,
                            "RadixArk/Qwen4-35B-A3B-NVFP4": DEFAULT_MODEL_REPO,
                        }
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert run_sql.returncode == 0, f"SQLite block test failed: {run_sql.stderr}"
            conn = sqlite3.connect(str(tdb))
            ch_states = dict(conn.execute("SELECT id, status FROM channels").fetchall())
            ab_enabled = conn.execute("SELECT channel_id, MAX(enabled) FROM abilities GROUP BY channel_id").fetchall()
            conn.close()
            assert ch_states == {1: 2, 2: 2, 3: 2, 4: 1}, f"Legacy channels not disabled! {ch_states}"
            assert dict(ab_enabled) == {1: 0, 2: 0, 3: 0, 4: 1}, f"Legacy abilities not disabled! {ab_enabled}"

    # --- Test 16: Stale-PID Reuse Hardening (launch_gpu.sh, onstart.sh, heal cmd, zero NUL bytes, live /proc check) ---
    for sname, stxt in (
        ("launch_5090", launch_5090),
        ("launch_dp16", launch_dp16),
        ("onstart_5090", onstart_5090),
        ("onstart_dp16", onstart_dp16),
        ("heal_cmd", heal_cmd),
    ):
        assert "\x00" not in stxt, f"Literal NUL byte found in {sname}!"
        assert r"tr '\0' ' '" in stxt, f"{sname} missing properly escaped tr '\\0' ' '"

    for sname, stxt in (("launch_5090", launch_5090), ("launch_dp16", launch_dp16)):
        for needle in (
            'PID_FILE="/var/run/giz-gpu',
            '/proc/${OLD_PID}/cmdline',
            'giz.*--port[[:space:]]+${PORT}([[:space:]]|$)',
            'Removing stale PID file',
            'rm -f "${PID_FILE}"',
            'pgrep -f "giz.*--port[[:space:]]+${PORT}([[:space:]]|$)"',
            'printf \'%s\\n\' "$$" > "${PID_FILE}"',
        ):
            assert needle in stxt, f"{sname} missing stale-PID guard needle {needle!r}"
        assert 'kill -0 "$(cat' not in stxt, f"{sname} must never use unsafe kill -0 PID check!"

    for sname, stxt in (("onstart_5090", onstart_5090), ("onstart_dp16", onstart_dp16)):
        for needle in (
            "for _pidf in /var/run/giz-gpu*.pid; do",
            '/proc/${_old_pid}/cmdline',
            "Removing stale PID file",
            'rm -f "${_pidf}"',
        ):
            assert needle in stxt, f"{sname} missing top-level stale-PID cleanup needle {needle!r}"

    # Test legacy kill -0 warm-backup heal upgrade + idempotency
    if has_bash:
        with tempfile.TemporaryDirectory() as td:
            legacy_pid_script = Path(td) / "launch_gpu_legacy_pid.sh"
            legacy_pid_script.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -u
                    PORT=30004
                    PID_FILE="/var/run/giz-gpu3a.pid"
                    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
                      echo "GPU3a already running"
                      exit 0
                    fi
                    exec /opt/giz-ai/bin/giz ai serve --host 127.0.0.1 --port "$PORT" --slots 16 --queue 16 --kv 8 --rows 1024 --fuse conv,nv --context 262144 m=/m
                    """
                ),
                encoding="utf-8",
                newline="\n",
            )
            res_up = subprocess.run(
                [sys.executable, "-c", _WARM_BACKUP_FLAG_UPGRADE_PY, str(legacy_pid_script)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert res_up.returncode == 0, f"Legacy PID upgrader failed: {res_up.stderr}"
            upgraded_pid = legacy_pid_script.read_text(encoding="utf-8")
            assert "\x00" not in upgraded_pid, "Upgraded legacy script contains literal NUL byte!"
            assert 'kill -0 "$(cat "$PID_FILE")"' not in upgraded_pid
            assert r"tr '\0' ' '" in upgraded_pid
            assert 'giz.*--port[[:space:]]+${PORT}([[:space:]]|$)' in upgraded_pid
            assert 'rm -f "${PID_FILE}"' in upgraded_pid
            _assert_bash_syntax("upgraded_legacy_pid_launch_gpu.sh", upgraded_pid)

            # Live Linux /proc/<pid>/cmdline functional proof (dead PID, non-giz PID, wrong-port giz PID, exact-port giz PID, missing-PID pgrep fallback)
            if Path("/proc/self/cmdline").is_file():
                probe_sh = Path(td) / "test_stale_pid_guard.sh"
                probe_sh.write_text(
                    textwrap.dedent(
                        r"""#!/usr/bin/env bash
set -euo pipefail
TD="$1"
PORT=39874
PID_FILE="${TD}/giz-gpu3a.pid"

run_guard() {
    if [ -f "${PID_FILE}" ]; then
        OLD_PID="$(tr -dc '0-9' < "${PID_FILE}" 2>/dev/null || true)"
        if [ -n "${OLD_PID}" ] && [ "${OLD_PID}" != "$$" ] && [ -r "/proc/${OLD_PID}/cmdline" ] \
            && tr '\0' ' ' < "/proc/${OLD_PID}/cmdline" 2>/dev/null | grep -qE "giz.*--port[[:space:]]+${PORT}([[:space:]]|$)"; then
            echo "SKIP_VERIFIED:${OLD_PID}"
            return 0
        else
            echo "REMOVED_STALE:${OLD_PID:-empty}"
            rm -f "${PID_FILE}"
        fi
    fi
    EXISTING_PID="$(pgrep -f "giz.*--port[[:space:]]+${PORT}([[:space:]]|$)" 2>/dev/null | grep -vx "$$" | head -n 1 || true)"
    if [ -n "${EXISTING_PID}" ]; then
        printf '%s\n' "${EXISTING_PID}" > "${PID_FILE}"
        echo "SKIP_PGREP:${EXISTING_PID}"
        return 0
    fi
    echo "LAUNCH_OK"
}

# 1. Dead PID
echo "9999999" > "${PID_FILE}"
OUT1="$(run_guard)"
[[ "${OUT1}" == *"REMOVED_STALE:9999999"* && "${OUT1}" == *"LAUNCH_OK"* && ! -f "${PID_FILE}" ]]

# 2. Live non-giz PID (container PID reuse by unrelated process)
sleep 15 &
SLEEP_PID=$!
trap 'kill "${SLEEP_PID}" "${WRONG_PID:-}" "${RIGHT_PID:-}" 2>/dev/null || true' EXIT
echo "${SLEEP_PID}" > "${PID_FILE}"
OUT2="$(run_guard)"
[[ "${OUT2}" == *"REMOVED_STALE:${SLEEP_PID}"* && "${OUT2}" == *"LAUNCH_OK"* && ! -f "${PID_FILE}" ]]

# 3. Live giz-like worker on DIFFERENT port (39871 != 39874)
python3 -c "import time; time.sleep(15)" /opt/giz-ai/bin/giz ai serve --host 127.0.0.1 --port 39871 --slots 16 &
WRONG_PID=$!
sleep 0.2
echo "${WRONG_PID}" > "${PID_FILE}"
OUT3="$(run_guard)"
[[ "${OUT3}" == *"REMOVED_STALE:${WRONG_PID}"* && "${OUT3}" == *"LAUNCH_OK"* && ! -f "${PID_FILE}" ]]

# 4. Live giz-like worker on EXACT port (39874) with valid PID file
python3 -c "import time; time.sleep(15)" /opt/giz-ai/bin/giz ai serve --host 127.0.0.1 --port 39874 --slots 16 &
RIGHT_PID=$!
sleep 0.2
echo "${RIGHT_PID}" > "${PID_FILE}"
OUT4="$(run_guard)"
[[ "${OUT4}" == "SKIP_VERIFIED:${RIGHT_PID}" && -f "${PID_FILE}" ]]

# 5. Missing PID file with live worker on EXACT port -> caught by pgrep -f fallback
rm -f "${PID_FILE}"
OUT5="$(run_guard)"
[[ "${OUT5}" == "SKIP_PGREP:${RIGHT_PID}" && "$(cat "${PID_FILE}")" == "${RIGHT_PID}" ]]

echo "STALE_PID_FUNCTIONAL_OK"
"""
                    ),
                    encoding="utf-8",
                    newline="\n",
                )
                probe_res = subprocess.run(["bash", str(probe_sh), td], capture_output=True, text=True, timeout=25)
                assert probe_res.returncode == 0 and "STALE_PID_FUNCTIONAL_OK" in probe_res.stdout, (
                    f"Live stale-PID functional test failed: rc={probe_res.returncode} out={probe_res.stdout!r} err={probe_res.stderr!r}"
                )

    print(
        "SELF_TEST_PASS: 16/16 offline test suites passed "
        "(trigger state machine, 59247 denylist + <$3.00/hr hard cap, $2.95/$2.99 bid formulas & backwards-compat, "
        "single-backup Tier 1, multi-backup B1 resources_unavailable->stop->B2 OK, "
        "multi-backup B1 SSH-fail->stop->B2 OK, B1+B2 unavailable->both stopped->Tier 2 auto-rent, "
        "empty-backup Tier 2, unbiased 5m standby backups_readiness telemetry, "
        "Tier 2 success=False/intended_status=stopped ghost-pod immediate DELETE -> candidate #2, "
        "GIZ_YES=1/@giz/llm Tier 1 mid-poll SSH auto-heal, "
        "32 GB 5090 DP=8 Max-TPS (--rows 1024 --fuse conv,nv, NO --drafts 64, numactl->taskset, dynamic GIZLANG_AI_GB, poolCount=48), "
        ">=80 GB PRO 6000/H100 DP=16+CUDA MPS (pgrep MPS + rm -rf stale socket, setsid frpc + explicit PIDS wait, two-stage boot, poolCount=24, 16-port cutover), "
        "Tier 1 warm-backup flag auto-upgrader, cutover_gizlang_dp8.sh legacy Channels #2/#3 disable proof, "
        "and stale-PID reuse /proc/<pid>/cmdline + pgrep fallback + onstart.sh PID sweep proof)."
    )
    return 0


# =============================================================================
# CLI Entrypoint
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vast_auto_failover.py",
        description="24/7 Vast.ai Automated GPU Failover Daemon (Tier 1 Warm Backup + Tier 2 Auto-Rent).",
    )
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH, help=f"Path to config.json (default: {DEFAULT_CONFIG_PATH}).")
    p.add_argument("--state", default=DEFAULT_STATE_PATH, help=f"Path to state.json (default: {DEFAULT_STATE_PATH}).")
    p.add_argument("--once", action="store_true", help="Run a single poll cycle and exit.")
    p.add_argument("--self-test", action="store_true", help="Run offline unit tests without live API calls.")
    p.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging(args.log_level)

    if args.self_test:
        return run_self_test()

    api_key = os.environ.get("VAST_API_KEY", "").strip()
    if not api_key:
        LOG.error("VAST_API_KEY environment variable is empty or unset (expected via /opt/vast-bidder/.env).")
        return 2
    REDACTOR.add(api_key)

    daemon = FailoverDaemon(
        config_path=Path(args.config),
        state_path=Path(args.state),
        api_key=api_key,
        once=bool(args.once),
    )
    signal.signal(signal.SIGTERM, daemon.request_stop)
    signal.signal(signal.SIGINT, daemon.request_stop)
    return daemon.run_forever()


if __name__ == "__main__":
    sys.exit(main())
