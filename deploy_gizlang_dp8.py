#!/usr/bin/env python3
"""
GizLang / Qwen4-35B-A3B-Gizlang-NV4 Automated DP=N + TLS FRP Deployer.

Runs locally on Windows or Linux to provision or recover a Vast.ai GPU pod
(RTX 5090, RTX PRO 6000 WS/S/Max-Q, or any compatible NVIDIA GPU), deploy
NUMA-pinned single-GPU Gizlang workers (DP=N), wire direct TLS FRP tunnels
to the control-plane VPS, persist an idempotent `/root/onstart.sh`, and
optionally execute atomic VPS cutover + dynamic bidder reconfiguration.

Security guarantees:
  - ZERO hardcoded secrets, API keys, passwords, or FRP tokens.
  - Credentials come strictly from process environment variables or a local
    gitignored `.env.deploy.local` file.
  - Runtime FRP token (`/opt/frp/token.txt`) and Gizlang API key
    (`/opt/sglang/api_key.txt`) are read directly from the VPS over Paramiko
    SSH in memory only and written `chmod 600` on the GPU pod.
  - `--dry-run` is 100% offline-safe: makes ZERO Vast.ai API calls, ZERO SSH
    connections, and ZERO remote modifications.

Only external Python dependency: `paramiko` (`pip install paramiko`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import posixpath
import re
import shlex
import sys
import textwrap
import time
from typing import Any, Mapping, MutableMapping, Sequence
import urllib.error
import urllib.parse
import urllib.request


# =============================================================================
# Constants & Defaults
# =============================================================================

DEFAULT_VAST_API_BASE = "https://console.vast.ai"
DEFAULT_DOCKER_IMAGE = "nvidia/cuda:12.8.1-base-ubuntu24.04"
DEFAULT_MODEL_REPO = "gizai/Qwen4-35B-A3B-Gizlang-NV4"
DEFAULT_MODELS_ROOT = "/opt/giz-models"
DEFAULT_MODEL_DIR = "/opt/giz-models/Qwen4-35B-A3B-Gizlang-NV4"
DEFAULT_GIZ_INSTALL_DIR = "/opt/giz-ai"
DEFAULT_PERSISTENT_TUNE_DIR = "/opt/giz-ai/tune"
DEFAULT_API_KEY_POD_PATH = "/opt/giz-ai/api_key.txt"
DEFAULT_SHM_CACHE_ROOT = "/dev/shm/giz-cache"

DEFAULT_VPS_USER = "root"
DEFAULT_VPS_PORT = 22
DEFAULT_FRP_SERVER_PORT = 7000
DEFAULT_PUBLIC_API_URL = "https://llm.example.com"
DEFAULT_POD_SSH_KEY_WINDOWS = os.path.normpath(
    os.path.expanduser("~/.ssh/id_ed25519_vast")
)

DEFAULT_VPS_FRP_TOKEN_PATH = "/opt/frp/token.txt"
DEFAULT_VPS_API_KEY_PATH = "/opt/sglang/api_key.txt"
DEFAULT_VPS_FRPC_BIN_PATH = "/opt/frp/frpc"
DEFAULT_GIZ_INSTALL_URL = "https://gizlang.com/install.sh"
DEFAULT_FRPC_VERSION = "0.61.1"
DEFAULT_FRPC_RELEASE_URL = (
    f"https://github.com/fatedier/frp/releases/download/"
    f"v{DEFAULT_FRPC_VERSION}/frp_{DEFAULT_FRPC_VERSION}_linux_amd64.tar.gz"
)
DEFAULT_EXEC_SECRET_TIMEOUT_SEC = 15.0
DEFAULT_SFTP_TIMEOUT_SEC = 60.0
MAX_AUTO_RENT_CANDIDATES = 5
DEFAULT_VPS_CUTOVER_SCRIPT = "/opt/sglang/cutover_gizlang_dp8.sh"
DEFAULT_VPS_STICKY_PROXY_SERVICE = "/etc/systemd/system/sglang-sticky-proxy.service"
DEFAULT_VPS_NEWAPI_DB = "/opt/new-api/data/one-api.db"
DEFAULT_VPS_BIDDER_SERVICE = "/etc/systemd/system/vast-dynamic-bidder-pod4.service"
DEFAULT_VPS_BIDDER_STATE = "/opt/vast-bidder/state_pod4.json"
DEFAULT_VPS_POD_SSH_KEY = "/root/.ssh/id_ed25519_vast"
LEGACY_BYPASS_CHANNEL_IDS: tuple[int, ...] = (2, 3)
STICKY_PROXY_CHANNEL_ID = 4

DEFAULT_LOCAL_BASE_PORT = 30001
DEFAULT_DP16_LOCAL_SLOT_B_OFFSET = 50
DEFAULT_DP16_REMOTE_SLOT_B_BASE = 30051
DEFAULT_PRIMARY_REMOTE_PORT = 30011
DEFAULT_BACKUP_REMOTE_PORT = 30019
DEFAULT_PRIMARY_SSH_PORT = 30023
DEFAULT_BACKUP_SSH_PORT = 30024
DEFAULT_PRIMARY_PROXY_PREFIX = "giz"
DEFAULT_BACKUP_PROXY_PREFIX = "giz-backup"
DEFAULT_PRIMARY_POOL_COUNT = 48
DEFAULT_DP16_POOL_COUNT = 24
DEFAULT_BACKUP_POOL_COUNT = 16

DEFAULT_VRAM_DP16_THRESHOLD_MIB = 75000
DEFAULT_WORKERS_PER_GPU_SPEC = "auto"
VALID_WORKERS_PER_GPU: tuple[str, ...] = ("auto", "1", "2")
DEFAULT_DP16_SLOT_A_RESERVE_BYTES = 51539607552  # 48 GiB (integer bytes; Gizlang rejects "48G")
DEFAULT_DP16_SLOT_B_RESERVE_BYTES = 1073741824   #  1 GiB (integer bytes)
DEFAULT_CUDA_MPS_PIPE_DIR = "/tmp/nvidia-mps"
DEFAULT_CUDA_MPS_LOG_DIR = "/tmp/nvidia-mps-log"

DEFAULT_SLOTS = 32
DEFAULT_SLOTS_DP8 = 32
DEFAULT_SLOTS_DP16 = 16
DEFAULT_QUEUE = 32
DEFAULT_QUEUE_DP8 = 32
DEFAULT_QUEUE_DP16 = 16
DEFAULT_KV = "auto"
VALID_KV_FORMATS: tuple[str, ...] = ("auto", "4", "8", "nv4")
DEFAULT_DRAFTS = 0
DEFAULT_ROWS = 1024
DEFAULT_FUSE = "conv,nv"
DEFAULT_OVERLOAD_DELTA = 5
DEFAULT_CONTEXT = 262144
DEFAULT_CACHE_GB_PER_GPU = 18
DEFAULT_CACHE_GB_MIN = 8
DEFAULT_CACHE_GB_MAX = 36
DEFAULT_CACHE_SHM_PERCENT = 76
DEFAULT_AUTO_RENT_GPU_NAME = "RTX 5090"
DEFAULT_MIN_RELIABILITY = 0.97
DEFAULT_CPU_RAM_MB_PER_GPU = 45000
BLOCKED_MACHINE_IDS: frozenset[int] = frozenset({59247})

_FUSE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_,+-]{0,63}$")

DEFAULT_BACKUP_CHANNEL_NAME = "vast-backup-gizlang-od"
DEFAULT_CHANNEL_MODELS = (
    "Qwen/Qwen4-35B-A3B-FP8,"
    "RadixArk/Qwen4-35B-A3B-NVFP4,"
    "gizai/Qwen4-35B-A3B-Gizlang-NV4"
)
DEFAULT_MODEL_MAPPING_DICT: dict[str, str] = {
    "Qwen/Qwen4-35B-A3B-FP8": DEFAULT_MODEL_REPO,
    "RadixArk/Qwen4-35B-A3B-NVFP4": DEFAULT_MODEL_REPO,
}
DEFAULT_MODEL_MAPPING_JSON = json.dumps(
    DEFAULT_MODEL_MAPPING_DICT, separators=(",", ":")
)

_PROXY_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,40}$")
_PLACEHOLDER_PATTERNS = (
    "replace-with-",
    "your-vast-",
    "your-vps-",
    "<your_",
    "changeme",
    "example-secret",
)

LOG = logging.getLogger("deploy_gizlang_dp8")


# =============================================================================
# Secret Redaction & Logging Setup
# =============================================================================


class SecretRedactor(logging.Filter):
    """Logging filter that strips registered secret values from log messages."""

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


def _configure_stdio_and_logging(log_level: str) -> None:
    """Ensure Windows cp1252 terminals never fail on Unicode output."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except Exception:
                pass

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    handler.addFilter(REDACTOR)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, log_level.upper(), logging.INFO))


# =============================================================================
# Exceptions & Data Models
# =============================================================================


class DeployError(RuntimeError):
    """Fatal deployment error with operator-friendly message."""


class VastApiError(DeployError):
    """Raised when a Vast.ai REST API call fails."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OutbidOrStoppedError(DeployError):
    """Raised when a newly rented Vast.ai bid instance is immediately outbid or stopped."""

    def __init__(self, instance_id: int, reason: str) -> None:
        super().__init__(f"Instance #{instance_id} outbid/stopped: {reason}")
        self.instance_id = instance_id
        self.reason = reason


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    memory_mib: int
    pci_bus_id: str
    driver_version: str = ""
    numa_node: int = 0


@dataclass(frozen=True)
class ComputeApp:
    pid: int
    process_name: str
    used_memory_mib: int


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


@dataclass(frozen=True)
class DeployConfig:
    mode: str  # "instance" or "auto-rent"
    instance_id: int | None
    role: str  # "primary" or "backup"
    gpus: int
    gpus_explicit: bool
    rent_type: str  # "bid" or "on-demand"
    max_price: float
    max_price_explicit: bool
    disk_gb: int
    gpu_name: str
    slots: int
    kv: str
    drafts: int
    context: int
    cache_gb_per_gpu: int
    base_remote_port: int
    ssh_remote_port: int
    proxy_prefix: str
    skip_cutover: bool
    stop_after_stage: bool
    dry_run: bool
    yes: bool
    env_file: Path
    log_level: str
    blocked_machine_ids: frozenset[int] = BLOCKED_MACHINE_IDS
    workers_per_gpu_spec: str = DEFAULT_WORKERS_PER_GPU_SPEC  # "auto", "1", "2"
    workers_per_gpu: int = 1
    kv_spec: str = DEFAULT_KV
    slots_explicit: bool = False
    queue: int = DEFAULT_QUEUE
    queue_explicit: bool = False
    rows: int = DEFAULT_ROWS
    fuse: str = DEFAULT_FUSE
    overload_delta: int = DEFAULT_OVERLOAD_DELTA
    cache_gb_explicit: bool = False
    slot_b_remote_port: int | None = None

    # Runtime credentials/endpoints loaded from environment / .env.deploy.local
    vast_api_key: str = ""
    vps_host: str = ""
    vps_user: str = DEFAULT_VPS_USER
    vps_port: int = DEFAULT_VPS_PORT
    vps_password: str = ""
    vps_ssh_key: str = ""
    pod_ssh_key_path: str = DEFAULT_POD_SSH_KEY_WINDOWS
    public_api_url: str = DEFAULT_PUBLIC_API_URL
    frp_server_port: int = DEFAULT_FRP_SERVER_PORT
    vast_api_base: str = DEFAULT_VAST_API_BASE

    @property
    def total_workers(self) -> int:
        return self.gpus * self.workers_per_gpu

    @property
    def slot_a_local_ports(self) -> tuple[int, ...]:
        return tuple(DEFAULT_LOCAL_BASE_PORT + i for i in range(self.gpus))

    @property
    def slot_b_local_ports(self) -> tuple[int, ...]:
        if self.workers_per_gpu < 2:
            return ()
        base = DEFAULT_LOCAL_BASE_PORT + DEFAULT_DP16_LOCAL_SLOT_B_OFFSET
        return tuple(base + i for i in range(self.gpus))

    @property
    def local_gpu_ports(self) -> tuple[int, ...]:
        return self.slot_a_local_ports + self.slot_b_local_ports

    @property
    def slot_a_remote_ports(self) -> tuple[int, ...]:
        return tuple(self.base_remote_port + i for i in range(self.gpus))

    @property
    def effective_slot_b_remote_base(self) -> int:
        if self.slot_b_remote_port is not None:
            return self.slot_b_remote_port
        slot_a = set(self.slot_a_remote_ports)
        default_b = set(
            range(
                DEFAULT_DP16_REMOTE_SLOT_B_BASE,
                DEFAULT_DP16_REMOTE_SLOT_B_BASE + self.gpus,
            )
        )
        if not (default_b & slot_a) and self.ssh_remote_port not in default_b:
            return DEFAULT_DP16_REMOTE_SLOT_B_BASE
        return self.base_remote_port + DEFAULT_DP16_LOCAL_SLOT_B_OFFSET

    @property
    def slot_b_remote_ports(self) -> tuple[int, ...]:
        if self.workers_per_gpu < 2:
            return ()
        base = self.effective_slot_b_remote_base
        return tuple(base + i for i in range(self.gpus))

    @property
    def remote_gpu_ports(self) -> tuple[int, ...]:
        return self.slot_a_remote_ports + self.slot_b_remote_ports

    @property
    def pool_count(self) -> int:
        if self.role != "primary":
            return DEFAULT_BACKUP_POOL_COUNT
        if self.workers_per_gpu >= 2:
            return min(
                DEFAULT_DP16_POOL_COUNT,
                max(4, 384 // max(self.total_workers, 1)),
            )
        return min(
            DEFAULT_PRIMARY_POOL_COUNT,
            max(4, 384 // max(self.total_workers, 1)),
        )

    @property
    def gpu_proxy_names(self) -> tuple[str, ...]:
        slot_a = tuple(f"{self.proxy_prefix}-gpu{i}" for i in range(self.gpus))
        if self.workers_per_gpu < 2:
            return slot_a
        slot_b = tuple(f"{self.proxy_prefix}-gpu{i}b" for i in range(self.gpus))
        return slot_a + slot_b

    @property
    def ssh_proxy_name(self) -> str:
        return f"{self.proxy_prefix}-ssh"

    @property
    def all_proxy_names(self) -> tuple[str, ...]:
        return self.gpu_proxy_names + (self.ssh_proxy_name,)


@dataclass
class PodPreflightReport:
    gpus: list[GpuInfo]
    total_ram_gb: float
    avail_ram_gb: float
    shm_total_gb: float
    shm_avail_gb: float
    disk_avail_gb: float
    effective_cache_gb: int
    rtt_samples_ms: list[float] = field(default_factory=list)
    existing_giz_pids: list[int] = field(default_factory=list)
    numactl_mode: str = "none"  # "preferred", "cpunodebind", or "none"
    resolved_cfg: DeployConfig | None = None


# =============================================================================
# Environment File Loading & Validation
# =============================================================================


def _is_placeholder_secret(value: str) -> bool:
    low = value.strip().lower()
    if not low:
        return True
    return any(marker in low for marker in _PLACEHOLDER_PATTERNS)


def load_dotenv_file(
    path: Path,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """
    Parse KEY=VALUE lines from `.env.deploy.local`.

    Existing non-empty keys in `environ` always take precedence over file values.
    Returns a dict of all key/value pairs parsed from the file.
    """
    parsed: dict[str, str] = {}
    if not path.is_file():
        return parsed

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
            if environ is not None and not environ.get(key, "").strip():
                environ[key] = val
    return parsed


def default_pod_ssh_key_path() -> str:
    return os.path.normpath(os.path.expanduser("~/.ssh/id_ed25519_vast"))


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_int_opt(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_float_opt(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# =============================================================================
# CLI Parser & Config Resolution
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deploy_gizlang_dp8.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """\
            Automated GizLang (gizai/Qwen4-35B-A3B-Gizlang-NV4) DP=N + TLS FRP deployer.

            Supports existing Vast.ai pods (RTX 5090, RTX PRO 6000 WS/S/Max-Q, or any
            compatible NVIDIA GPU), auto-renting verified RTX 5090 primary/backup pods,
            and zero-downtime blue/green staging via custom remote FRP ports & prefix.
            """
        ),
        epilog=textwrap.dedent(
            """\
            Examples:
              # Preview full execution plan offline (zero network/SSH calls):
              python deploy_gizlang_dp8.py --instance-id 999999 --dry-run

              # Blue/green stage a new 8x RTX PRO 6000 WS on ports 30031..30038 without touching live 30011..30018:
              python deploy_gizlang_dp8.py --instance-id 10000001 --base-remote-port 30031 --ssh-remote-port 30025 --proxy-prefix giz-stage --skip-cutover

              # Auto-rent and cut over a new 8x RTX 5090 primary:
              python deploy_gizlang_dp8.py --auto-rent --role primary --gpus 8 --max-price 3.50

              # Auto-rent and wire a 1x RTX 5090 on-demand backup (priority=15, port 30019):
              python deploy_gizlang_dp8.py --auto-rent --role backup --gpus 1 --rent-type on-demand --max-price 1.10
            """
        ),
    )

    target = parser.add_argument_group("Target Pod Selection (interactive menu if omitted)")
    target.add_argument(
        "--instance-id",
        type=int,
        default=None,
        help="Deploy onto an existing Vast.ai instance ID (starts if stopped, connects if running).",
    )
    target.add_argument(
        "--auto-rent",
        action="store_true",
        default=False,
        help="Search Vast.ai for the cheapest verified unrented GPU offer and rent it.",
    )

    role_grp = parser.add_argument_group("Role, Sizing & Rental Controls")
    role_grp.add_argument(
        "--role",
        choices=("primary", "backup"),
        default="primary",
        help="Deployment role: 'primary' (DP=8 + cutover + bidder) or 'backup' (priority=15 failover). Default: primary.",
    )
    role_grp.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="GPU count (default: 8 for primary, 1 for backup).",
    )
    role_grp.add_argument(
        "--rent-type",
        choices=("bid", "on-demand"),
        default=None,
        help="Rental mode for --auto-rent (default: bid for primary, on-demand for backup).",
    )
    role_grp.add_argument(
        "--max-price",
        type=float,
        default=None,
        help="Max hourly price USD cap (default: 3.50 for primary, 1.10 for backup).",
    )
    role_grp.add_argument(
        "--disk-gb",
        type=int,
        default=None,
        help="Container disk size in GB for --auto-rent (default: 150 for primary, 100 for backup).",
    )
    role_grp.add_argument(
        "--gpu-name",
        default=DEFAULT_AUTO_RENT_GPU_NAME,
        help=f"GPU model filter for --auto-rent only (default: '{DEFAULT_AUTO_RENT_GPU_NAME}'). Ignored for --instance-id.",
    )
    role_grp.add_argument(
        "--exclude-machines",
        action="append",
        default=[],
        help=(
            "Additional Vast.ai machine_id(s) to exclude during --auto-rent "
            "(comma-separated or repeatable; always merged with built-in "
            f"BLOCKED_MACHINE_IDS={sorted(BLOCKED_MACHINE_IDS)})."
        ),
    )

    engine = parser.add_argument_group("GizLang Worker Tuning")
    engine.add_argument(
        "--workers-per-gpu",
        type=str,
        choices=VALID_WORKERS_PER_GPU,
        default=DEFAULT_WORKERS_PER_GPU_SPEC,
        help=(
            "Gizlang worker processes per GPU: 'auto', '1' (DP=8), or '2' (DP=16 + CUDA MPS). "
            f"In 'auto' mode, GPUs with VRAM >= {DEFAULT_VRAM_DP16_THRESHOLD_MIB} MiB (e.g. 96 GB PRO 6000, "
            "80 GB H100, H200, B200, B300) auto-select 2 workers/GPU + MPS + --kv 8 + --slots 16 --queue 16; "
            "< 75000 MiB (e.g. 32 GB RTX 5090) auto-selects 1 worker/GPU + --kv nv4 + --slots 32 --queue 32. "
            f"Default: {DEFAULT_WORKERS_PER_GPU_SPEC}."
        ),
    )
    engine.add_argument(
        "--slots",
        type=int,
        default=None,
        help=(
            f"Gizlang --slots per worker (default: auto — {DEFAULT_SLOTS_DP8} for 1 worker/GPU, "
            f"{DEFAULT_SLOTS_DP16} for 2 workers/GPU)."
        ),
    )
    engine.add_argument(
        "--queue",
        type=int,
        default=None,
        help=(
            f"Gizlang --queue depth per worker (default: auto — {DEFAULT_QUEUE_DP8} for 1 worker/GPU, "
            f"{DEFAULT_QUEUE_DP16} for 2 workers/GPU; 0 disables queuing)."
        ),
    )
    engine.add_argument(
        "--kv",
        type=str,
        choices=VALID_KV_FORMATS,
        default=DEFAULT_KV,
        help=(
            "Gizlang --kv cache format: auto, 4, 8, or nv4 "
            "(auto selects '8' for >=75000 MiB VRAM / DP=16 and 'nv4' for <75000 MiB / RTX 5090; "
            f"default: {DEFAULT_KV})."
        ),
    )
    engine.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_ROWS,
        help=f"Gizlang --rows max tokens per prefill/decode batch step (default: {DEFAULT_ROWS}).",
    )
    engine.add_argument(
        "--fuse",
        type=str,
        default=DEFAULT_FUSE,
        help=f"Gizlang --fuse kernel fusion flags ('none' disables; default: '{DEFAULT_FUSE}').",
    )
    engine.add_argument(
        "--drafts",
        type=int,
        default=DEFAULT_DRAFTS,
        help=(
            "Gizlang --drafts speculative draft tokens (0 omits flag to use Gizlang's built-in "
            f"DFlash 2 drafter; only emitted when > 0; default: {DEFAULT_DRAFTS})."
        ),
    )
    engine.add_argument(
        "--context",
        type=int,
        default=DEFAULT_CONTEXT,
        help=f"Gizlang --context length in tokens (default: {DEFAULT_CONTEXT}).",
    )
    engine.add_argument(
        "--cache-gb-per-gpu",
        type=int,
        default=None,
        help=(
            "GIZLANG_AI_GB per worker in /dev/shm/giz-cache/ "
            f"(default: dynamic ((SHM_GB * {DEFAULT_CACHE_SHM_PERCENT}) / 100) / TOTAL_WORKERS, "
            f"clamped {DEFAULT_CACHE_GB_MIN}..{DEFAULT_CACHE_GB_MAX})."
        ),
    )
    engine.add_argument(
        "--overload-delta",
        type=int,
        default=DEFAULT_OVERLOAD_DELTA,
        help=(
            "Sticky proxy --overload-delta overflow threshold applied during VPS cutover "
            f"(default: {DEFAULT_OVERLOAD_DELTA})."
        ),
    )

    staging = parser.add_argument_group("FRP Port & Blue/Green Staging Overrides")
    staging.add_argument(
        "--base-remote-port",
        type=int,
        default=None,
        help=(
            f"Starting VPS loopback FRP port for GPU 0 Slot A (default: {DEFAULT_PRIMARY_REMOTE_PORT} for primary, "
            f"{DEFAULT_BACKUP_REMOTE_PORT} for backup; e.g. 30031 for blue/green staging)."
        ),
    )
    staging.add_argument(
        "--slot-b-remote-port",
        type=int,
        default=None,
        help=(
            "Starting VPS loopback FRP port for GPU 0 Slot B when workers-per-gpu=2 "
            f"(default: {DEFAULT_DP16_REMOTE_SLOT_B_BASE}, i.e., 30051..30058)."
        ),
    )
    staging.add_argument(
        "--ssh-remote-port",
        type=int,
        default=None,
        help=(
            f"VPS loopback FRP port for pod SSH recovery (default: {DEFAULT_PRIMARY_SSH_PORT} for primary, "
            f"{DEFAULT_BACKUP_SSH_PORT} for backup; e.g. 30025 for staging)."
        ),
    )
    staging.add_argument(
        "--proxy-prefix",
        default=None,
        help=(
            f"FRP proxy name prefix to prevent name collisions on frps (default: '{DEFAULT_PRIMARY_PROXY_PREFIX}' "
            f"for primary, '{DEFAULT_BACKUP_PROXY_PREFIX}' for backup; e.g. 'giz-stage')."
        ),
    )

    behavior = parser.add_argument_group("Execution Controls")
    behavior.add_argument(
        "--skip-cutover",
        action="store_true",
        default=False,
        help="Install, launch Gizlang, wire FRP, and save /root/onstart.sh, but skip VPS new-api cutover & bidder update.",
    )
    behavior.add_argument(
        "--stop-after-stage",
        action="store_true",
        default=False,
        help=(
            "After staging Gizlang + FRP + /root/onstart.sh (implicitly skips VPS cutover), "
            "stop the Vast.ai instance so it sits ready as a low-cost warm backup pod."
        ),
    )
    behavior.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Offline-safe preview: validate config and print exact execution plan without any network/API/SSH calls.",
    )
    behavior.add_argument(
        "-y",
        "--yes",
        action="store_true",
        default=False,
        help="Non-interactive mode: auto-confirm prompts.",
    )
    behavior.add_argument(
        "--env-file",
        default="",
        help="Optional path to dotenv file (default: .env.deploy.local next to this script).",
    )
    behavior.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Log verbosity (default: INFO).",
    )
    return parser


def parse_excluded_machine_ids(raw_values: Sequence[str] | None) -> frozenset[int]:
    """Parse --exclude-machines values and merge with built-in BLOCKED_MACHINE_IDS."""
    excluded: set[int] = set(BLOCKED_MACHINE_IDS)
    for raw in raw_values or ():
        for token in re.split(r"[\s,]+", str(raw).strip()):
            if not token:
                continue
            if not token.isdigit() or int(token) <= 0:
                raise ValueError(f"Invalid machine_id in --exclude-machines: {token!r}")
            excluded.add(int(token))
    return frozenset(excluded)


def estimate_vram_mib_from_gpu_name(gpu_name: str) -> int | None:
    """Best-effort offline VRAM estimate (MiB) from GPU model name for dry-run previews."""
    low = (gpu_name or "").strip().lower()
    if not low:
        return None
    if "b300" in low:
        return 294912
    if "b200" in low or "gb200" in low:
        return 184320
    if "h200" in low or "gh200" in low:
        return 144384
    if "pro 6000" in low or "6000 ws" in low or "6000 max-q" in low or "6000 blackwell" in low:
        return 98304
    if "h100" in low or ("a100" in low and "80" in low) or "mi300" in low:
        return 81920
    if "l40" in low or "a6000" in low or "6000 ada" in low or "a40" in low:
        return 49152
    if "5090" in low:
        return 32768
    if "4090" in low or "3090" in low or "l4" in low:
        return 24576
    return None


def resolve_vram_profile(
    cfg: DeployConfig,
    gpu_memory_mib: int,
) -> DeployConfig:
    """
    Resolve VRAM-aware `workers_per_gpu`, `--kv`, `--slots`, and `--queue` from
    detected pod GPU VRAM (`gpus[0].memory_mib`).

    - `memory_mib >= 75000` (e.g. 96 GB PRO 6000 WS, 80 GB H100, H200, B200, B300):
      selects `workers_per_gpu = 2` (DP=16 on 8 GPUs) + CUDA MPS + `--kv 8` +
      `--slots 16` + `--queue 16` + `poolCount = 24` (unless explicitly overridden).
    - `memory_mib < 75000` (e.g. 32 GB RTX 5090):
      selects `workers_per_gpu = 1` (DP=8 on 8 GPUs) + `--kv nv4` +
      `--slots 32` + `--queue 32` + `poolCount = 48` (unless explicitly overridden).
    """
    is_high_vram = int(gpu_memory_mib) >= DEFAULT_VRAM_DP16_THRESHOLD_MIB

    if cfg.workers_per_gpu_spec == "auto":
        workers_per_gpu = 2 if is_high_vram else 1
    else:
        workers_per_gpu = int(cfg.workers_per_gpu_spec)

    if cfg.kv_spec == "auto":
        kv = "8" if (is_high_vram or workers_per_gpu >= 2) else "nv4"
    else:
        kv = cfg.kv_spec

    slots = (
        cfg.slots
        if cfg.slots_explicit
        else (DEFAULT_SLOTS_DP16 if workers_per_gpu >= 2 else DEFAULT_SLOTS_DP8)
    )
    queue = (
        cfg.queue
        if cfg.queue_explicit
        else (DEFAULT_QUEUE_DP16 if workers_per_gpu >= 2 else DEFAULT_QUEUE_DP8)
    )

    return replace(
        cfg,
        workers_per_gpu=workers_per_gpu,
        kv=kv,
        slots=slots,
        queue=queue,
    )


def format_port_ranges(ports: Sequence[int]) -> str:
    """Compact contiguous port runs into human-readable ranges (e.g. `30031..30038,30051..30058`)."""
    if not ports:
        return ""
    ranges: list[str] = []
    start = prev = int(ports[0])
    for p in ports[1:]:
        cur = int(p)
        if cur == prev + 1:
            prev = cur
        else:
            ranges.append(f"{start}" if start == prev else f"{start}..{prev}")
            start = prev = cur
    ranges.append(f"{start}" if start == prev else f"{start}..{prev}")
    return ",".join(ranges)


def resolve_deploy_config(
    args: argparse.Namespace,
    env: Mapping[str, str],
) -> DeployConfig:
    """Resolve role-dependent defaults and environment settings into a DeployConfig."""
    if args.instance_id is not None and args.auto_rent:
        raise ValueError("Specify either --instance-id or --auto-rent, not both.")
    if args.instance_id is None and not args.auto_rent:
        raise ValueError("No target specified (expected --instance-id or --auto-rent).")

    role = args.role
    is_primary = role == "primary"

    gpus_explicit = args.gpus is not None
    gpus = args.gpus if args.gpus is not None else (8 if is_primary else 1)

    rent_type = args.rent_type or ("bid" if is_primary else "on-demand")

    max_price_explicit = args.max_price is not None
    max_price = (
        float(args.max_price)
        if args.max_price is not None
        else (3.50 if is_primary else 1.10)
    )
    disk_gb = args.disk_gb if args.disk_gb is not None else (150 if is_primary else 100)

    base_remote_port = (
        args.base_remote_port
        if args.base_remote_port is not None
        else (DEFAULT_PRIMARY_REMOTE_PORT if is_primary else DEFAULT_BACKUP_REMOTE_PORT)
    )
    slot_b_remote_port = getattr(args, "slot_b_remote_port", None)
    ssh_remote_port = (
        args.ssh_remote_port
        if args.ssh_remote_port is not None
        else (DEFAULT_PRIMARY_SSH_PORT if is_primary else DEFAULT_BACKUP_SSH_PORT)
    )
    proxy_prefix = (
        args.proxy_prefix
        if args.proxy_prefix is not None
        else (
            DEFAULT_PRIMARY_PROXY_PREFIX if is_primary else DEFAULT_BACKUP_PROXY_PREFIX
        )
    )

    script_dir = Path(__file__).resolve().parent
    env_file = (
        Path(args.env_file).expanduser().resolve()
        if getattr(args, "env_file", "").strip()
        else (script_dir / ".env.deploy.local")
    )

    vps_port = _to_int(env.get("VPS_PORT"), DEFAULT_VPS_PORT)
    frp_server_port = _to_int(env.get("FRP_SERVER_PORT"), DEFAULT_FRP_SERVER_PORT)
    blocked_machine_ids = parse_excluded_machine_ids(
        getattr(args, "exclude_machines", None)
    )
    stop_after_stage = bool(getattr(args, "stop_after_stage", False))
    skip_cutover = bool(args.skip_cutover) or stop_after_stage

    gpu_name_val = (args.gpu_name or DEFAULT_AUTO_RENT_GPU_NAME).strip()
    workers_spec = str(
        getattr(args, "workers_per_gpu", DEFAULT_WORKERS_PER_GPU_SPEC)
    ).strip().lower()
    if workers_spec not in VALID_WORKERS_PER_GPU:
        raise ValueError(
            f"--workers-per-gpu must be one of {', '.join(VALID_WORKERS_PER_GPU)}."
        )

    kv_spec = str(getattr(args, "kv", DEFAULT_KV)).strip().lower()
    slots_arg = getattr(args, "slots", None)
    slots_explicit = slots_arg is not None
    queue_arg = getattr(args, "queue", None)
    queue_explicit = queue_arg is not None
    cache_arg = getattr(args, "cache_gb_per_gpu", None)
    cache_gb_explicit = cache_arg is not None
    cache_gb_val = int(cache_arg) if cache_arg is not None else DEFAULT_CACHE_GB_PER_GPU

    rows_val = int(getattr(args, "rows", DEFAULT_ROWS))
    raw_fuse = str(getattr(args, "fuse", DEFAULT_FUSE)).strip().lower()
    fuse_val = "none" if raw_fuse in ("", "none", "off", "false", "0") else raw_fuse
    drafts_val = int(getattr(args, "drafts", DEFAULT_DRAFTS))
    overload_delta_val = int(getattr(args, "overload_delta", DEFAULT_OVERLOAD_DELTA))

    # Determine initial/preview workers_per_gpu, kv, slots, queue before live VRAM probe.
    # For --auto-rent with a known high-VRAM GPU name (e.g. "RTX PRO 6000 WS", "H100"),
    # dry-run automatically previews the DP=16 profile; live preflight always re-resolves
    # against actual `nvidia-smi` `gpus[0].memory_mib`.
    if workers_spec == "2":
        est_mib = 98304
    elif workers_spec == "1":
        est_mib = 32768
    else:
        est_from_name = (
            estimate_vram_mib_from_gpu_name(gpu_name_val)
            if args.auto_rent
            else None
        )
        est_mib = est_from_name if est_from_name is not None else 32768

    base_cfg = DeployConfig(
        mode="instance" if args.instance_id is not None else "auto-rent",
        instance_id=args.instance_id,
        role=role,
        gpus=gpus,
        gpus_explicit=gpus_explicit,
        rent_type=rent_type,
        max_price=max_price,
        max_price_explicit=max_price_explicit,
        disk_gb=disk_gb,
        gpu_name=gpu_name_val,
        slots=int(slots_arg) if slots_arg is not None else DEFAULT_SLOTS_DP8,
        kv=kv_spec if kv_spec != "auto" else "nv4",
        drafts=drafts_val,
        context=args.context,
        cache_gb_per_gpu=cache_gb_val,
        base_remote_port=base_remote_port,
        ssh_remote_port=ssh_remote_port,
        proxy_prefix=proxy_prefix.strip(),
        skip_cutover=skip_cutover,
        stop_after_stage=stop_after_stage,
        dry_run=bool(args.dry_run),
        yes=bool(args.yes),
        env_file=env_file,
        log_level=args.log_level,
        blocked_machine_ids=blocked_machine_ids,
        workers_per_gpu_spec=workers_spec,
        workers_per_gpu=1,
        kv_spec=kv_spec,
        slots_explicit=slots_explicit,
        queue=int(queue_arg) if queue_arg is not None else DEFAULT_QUEUE_DP8,
        queue_explicit=queue_explicit,
        rows=rows_val,
        fuse=fuse_val,
        overload_delta=overload_delta_val,
        cache_gb_explicit=cache_gb_explicit,
        slot_b_remote_port=slot_b_remote_port,
        vast_api_key=env.get("VAST_API_KEY", "").strip(),
        vps_host=env.get("VPS_HOST", "").strip(),
        vps_user=env.get("VPS_USER", DEFAULT_VPS_USER).strip() or DEFAULT_VPS_USER,
        vps_port=vps_port,
        vps_password=env.get("VPS_PASSWORD", "").strip(),
        vps_ssh_key=env.get("VPS_SSH_KEY", "").strip(),
        pod_ssh_key_path=(
            env.get("POD_SSH_KEY_PATH", "").strip() or default_pod_ssh_key_path()
        ),
        public_api_url=(
            env.get("PUBLIC_API_URL", DEFAULT_PUBLIC_API_URL).strip().rstrip("/")
            or DEFAULT_PUBLIC_API_URL
        ),
        frp_server_port=frp_server_port,
        vast_api_base=(
            env.get("VAST_API_BASE", DEFAULT_VAST_API_BASE).strip().rstrip("/")
            or DEFAULT_VAST_API_BASE
        ),
    )
    return resolve_vram_profile(base_cfg, est_mib)


def validate_deploy_config(
    cfg: DeployConfig,
    *,
    require_live_credentials: bool = False,
) -> list[str]:
    """
    Validate all config bounds and optionally live credentials.

    Raises ValueError for hard invalid parameters (or missing live credentials
    when `require_live_credentials=True`). Returns a list of non-fatal warnings.
    """
    warnings: list[str] = []

    if cfg.mode == "instance" and (cfg.instance_id is None or cfg.instance_id <= 0):
        raise ValueError("--instance-id must be a positive integer.")
    if cfg.gpus < 1 or cfg.gpus > 16:
        raise ValueError("--gpus must be between 1 and 16.")
    if cfg.workers_per_gpu_spec not in VALID_WORKERS_PER_GPU:
        raise ValueError(
            f"--workers-per-gpu must be one of {', '.join(VALID_WORKERS_PER_GPU)}."
        )
    if cfg.workers_per_gpu not in (1, 2):
        raise ValueError("Resolved workers_per_gpu must be 1 or 2.")
    if cfg.max_price <= 0:
        raise ValueError("--max-price must be > 0.")
    if cfg.disk_gb < 50:
        raise ValueError("--disk-gb must be >= 50 (model requires ~34 GB + headroom).")
    if cfg.slots < 1 or cfg.slots > 512:
        raise ValueError("--slots must be between 1 and 512.")
    if cfg.queue < 0 or cfg.queue > 512:
        raise ValueError("--queue must be between 0 and 512.")
    if cfg.kv_spec not in VALID_KV_FORMATS:
        raise ValueError(f"--kv must be one of {', '.join(VALID_KV_FORMATS)}.")
    if cfg.kv not in ("4", "8", "nv4"):
        raise ValueError(f"Resolved --kv '{cfg.kv}' must be one of 4, 8, nv4.")
    if cfg.rows < 1 or cfg.rows > 65536:
        raise ValueError("--rows must be between 1 and 65536.")
    if cfg.fuse != "none" and not _FUSE_RE.match(cfg.fuse):
        raise ValueError(
            f"--fuse '{cfg.fuse}' must be 'none' or a comma-separated list of kernel flags (e.g. 'conv,nv')."
        )
    if cfg.drafts < 0 or cfg.drafts > 512:
        raise ValueError("--drafts must be between 0 and 512.")
    if cfg.overload_delta < 1 or cfg.overload_delta > 128:
        raise ValueError("--overload-delta must be between 1 and 128.")
    if cfg.context < 4096:
        raise ValueError("--context must be >= 4096.")
    if cfg.cache_gb_per_gpu < 1:
        raise ValueError("--cache-gb-per-gpu must be >= 1.")
    if not _PROXY_PREFIX_RE.match(cfg.proxy_prefix):
        raise ValueError(
            f"--proxy-prefix '{cfg.proxy_prefix}' must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,40}}$."
        )

    all_remote = list(cfg.remote_gpu_ports) + [cfg.ssh_remote_port]
    for port in all_remote + list(cfg.local_gpu_ports):
        if port < 1024 or port > 65535:
            raise ValueError(f"Port {port} is outside valid range 1024..65535.")
    if len(set(cfg.remote_gpu_ports)) != len(cfg.remote_gpu_ports):
        raise ValueError(
            f"Duplicate remote GPU ports detected (Slot A {cfg.slot_a_remote_ports} overlaps Slot B {cfg.slot_b_remote_ports})."
        )
    if len(set(cfg.local_gpu_ports)) != len(cfg.local_gpu_ports):
        raise ValueError(
            f"Duplicate local GPU ports detected (Slot A {cfg.slot_a_local_ports} overlaps Slot B {cfg.slot_b_local_ports})."
        )
    if cfg.ssh_remote_port in cfg.remote_gpu_ports:
        raise ValueError(
            f"--ssh-remote-port ({cfg.ssh_remote_port}) collides with remote GPU ports "
            f"{format_port_ranges(cfg.remote_gpu_ports)}."
        )
    if cfg.vps_port < 1 or cfg.vps_port > 65535:
        raise ValueError(f"VPS_PORT ({cfg.vps_port}) is invalid.")
    if cfg.frp_server_port < 1 or cfg.frp_server_port > 65535:
        raise ValueError(f"FRP_SERVER_PORT ({cfg.frp_server_port}) is invalid.")

    # Credential checks
    missing: list[str] = []
    if _is_placeholder_secret(cfg.vast_api_key):
        missing.append("VAST_API_KEY")
    if not cfg.vps_host or _is_placeholder_secret(cfg.vps_host):
        missing.append("VPS_HOST")

    has_vps_key = bool(cfg.vps_ssh_key and not _is_placeholder_secret(cfg.vps_ssh_key))
    has_vps_pwd = bool(cfg.vps_password and not _is_placeholder_secret(cfg.vps_password))
    if not has_vps_key and not has_vps_pwd:
        missing.append("VPS_PASSWORD or VPS_SSH_KEY")
    elif has_vps_key and not Path(cfg.vps_ssh_key).expanduser().is_file():
        msg = f"VPS_SSH_KEY file not found: {cfg.vps_ssh_key}"
        if require_live_credentials:
            raise ValueError(msg)
        warnings.append(msg)

    pod_key = Path(cfg.pod_ssh_key_path).expanduser()
    if not pod_key.is_file():
        msg = f"POD_SSH_KEY_PATH file not found: {cfg.pod_ssh_key_path}"
        if require_live_credentials:
            raise ValueError(msg)
        warnings.append(msg)

    if missing:
        msg = (
            "Missing or placeholder environment variables: "
            + ", ".join(missing)
            + f". Copy .env.deploy.example to {cfg.env_file.name} and fill real values."
        )
        if require_live_credentials:
            raise ValueError(msg)
        warnings.append(msg)

    return warnings


# =============================================================================
# Interactive Menu Fallback
# =============================================================================


def run_interactive_menu(args: argparse.Namespace) -> argparse.Namespace:
    """Friendly 3-choice prompt when invoked with neither --instance-id nor --auto-rent."""
    if not sys.stdin.isatty():
        raise ValueError(
            "Neither --instance-id nor --auto-rent was supplied and stdin is non-interactive. "
            "Run with --help to see CLI flags."
        )

    print("")
    print("=" * 64)
    print("  GizLang / Qwen4-NV4 Auto-Deployer (DP=N + Direct TLS FRP)")
    print("=" * 64)
    print("Choose what you want to deploy:")
    print("  [1] Deploy to an existing Vast.ai instance ID")
    print("  [2] Auto-rent & deploy a new 8x RTX 5090 PRIMARY pod")
    print("  [3] Auto-rent & deploy a 1x RTX 5090 ON-DEMAND BACKUP pod")
    print("  [q] Quit")
    print("")

    choice = input("Enter choice [1/2/3/q]: ").strip().lower()
    if choice in ("q", "quit", "exit", ""):
        raise SystemExit(0)

    if choice == "1":
        raw_id = input("Vast.ai Instance ID (e.g. 10000001): ").strip()
        if not raw_id.isdigit() or int(raw_id) <= 0:
            raise ValueError(f"Invalid Vast.ai Instance ID: {raw_id!r}")
        args.instance_id = int(raw_id)
        args.auto_rent = False

        raw_role = input("Role [primary/backup] (default: primary): ").strip().lower()
        if raw_role in ("primary", "backup"):
            args.role = raw_role

        raw_gpus = input(
            "GPU count (press Enter for default 8 primary / 1 backup): "
        ).strip()
        if raw_gpus:
            args.gpus = int(raw_gpus)

        raw_stage = (
            input(
                "Blue/green staging alongside live primary? [y/N] "
                "(uses ports 30031+, SSH 30025, prefix giz-stage, --skip-cutover): "
            )
            .strip()
            .lower()
        )
        if raw_stage in ("y", "yes"):
            if args.base_remote_port is None:
                args.base_remote_port = 30031
            if args.ssh_remote_port is None:
                args.ssh_remote_port = 30025
            if args.proxy_prefix is None:
                args.proxy_prefix = "giz-stage"
            args.skip_cutover = True
        return args

    if choice == "2":
        args.auto_rent = True
        args.instance_id = None
        args.role = "primary"
        if args.gpus is None:
            args.gpus = 8
        if args.rent_type is None:
            args.rent_type = "bid"
        raw_cap = input("Max hourly price USD (default 3.50): ").strip()
        if raw_cap:
            args.max_price = float(raw_cap)
        return args

    if choice == "3":
        args.auto_rent = True
        args.instance_id = None
        args.role = "backup"
        if args.gpus is None:
            args.gpus = 1
        if args.rent_type is None:
            args.rent_type = "on-demand"
        raw_cap = input("Max hourly price USD (default 1.10): ").strip()
        if raw_cap:
            args.max_price = float(raw_cap)
        return args

    raise ValueError(f"Unknown menu selection: {choice!r}")


# =============================================================================
# Pure Helpers (Fully Offline Unit-Testable)
# =============================================================================


def compute_dynamic_cache_gb(
    shm_gb: float,
    total_workers: int,
    requested_gb: int | None = None,
) -> int:
    """
    Compute dynamic per-worker `GIZLANG_AI_GB` from `/dev/shm` size:

      `((SHM_GB * 76) / 100) / TOTAL_WORKERS`, clamped to `8..36` GiB
      (yields `18 GiB` x 16 = 288/377 GiB on PRO 6000 DP=16, and
      `18 GiB` x 8 = 144/188 GiB on RTX 5090 DP=8).

    If `/dev/shm` is abnormally small (`8 * total_workers > shm_gb`), safely
    falls back to `max(1, int((shm_gb * 0.76) // total_workers))` so `/dev/shm`
    never hits ENOSPC. When `requested_gb` is explicitly provided, caps it to
    the safe per-worker budget.
    """
    if total_workers <= 0:
        raise ValueError("total_workers must be >= 1")
    if requested_gb is not None and requested_gb <= 0:
        raise ValueError("requested_gb must be >= 1")
    if shm_gb <= 0:
        return requested_gb if requested_gb is not None else DEFAULT_CACHE_GB_MIN

    shm_int = max(1, int(round(shm_gb)))
    dyn = (shm_int * DEFAULT_CACHE_SHM_PERCENT + (50 * total_workers)) // (
        100 * total_workers
    )
    dyn = max(DEFAULT_CACHE_GB_MIN, min(DEFAULT_CACHE_GB_MAX, dyn))
    if dyn * total_workers > shm_int:
        dyn = max(1, (shm_int * DEFAULT_CACHE_SHM_PERCENT) // (100 * total_workers))

    if requested_gb is not None:
        hard_cap = max(1, (shm_int * DEFAULT_CACHE_SHM_PERCENT) // (100 * total_workers))
        safe_ceiling = max(dyn, hard_cap)
        return min(requested_gb, safe_ceiling)
    return dyn


def compute_safe_cache_gb_per_gpu(
    requested_gb: int,
    shm_gb: float,
    gpus: int,
) -> int:
    """
    Backwards-compatible cap helper for explicit per-worker `GIZLANG_AI_GB`
    requests against `/dev/shm` size.
    """
    if gpus <= 0:
        raise ValueError("gpus must be >= 1")
    if requested_gb <= 0:
        raise ValueError("requested_gb must be >= 1")
    if shm_gb <= 0:
        return 1
    safe_cap = max(1, int((shm_gb * (DEFAULT_CACHE_SHM_PERCENT / 100.0)) / gpus))
    return min(requested_gb, safe_cap)


def normalize_pci_bus_id(pci_bus_id: str) -> str:
    """Normalize nvidia-smi PCI bus ID (e.g. `00000000:61:00.0` -> `0000:61:00.0`)."""
    cleaned = pci_bus_id.strip().lower()
    parts = cleaned.split(":")
    if len(parts) == 3 and len(parts[0]) == 8 and parts[0].startswith("0000"):
        return f"{parts[0][4:]}:{parts[1]}:{parts[2]}"
    return cleaned


def parse_nvidia_smi_gpus(output: str) -> list[GpuInfo]:
    """
    Parse `nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id,driver_version --format=csv,noheader,nounits`.

    Accepts ANY NVIDIA GPU model (RTX 5090, RTX PRO 6000 WS/S/Max-Q, H100, etc.).
    """
    gpus: list[GpuInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        idx = _to_int(parts[0], -1)
        if idx < 0:
            continue
        name = parts[1]
        mem_mib = _to_int(parts[2], 0)
        pci_id = normalize_pci_bus_id(parts[3])
        driver = parts[4] if len(parts) >= 5 else ""
        gpus.append(
            GpuInfo(
                index=idx,
                name=name,
                memory_mib=mem_mib,
                pci_bus_id=pci_id,
                driver_version=driver,
            )
        )
    gpus.sort(key=lambda g: g.index)
    return gpus


def parse_nvidia_smi_compute_apps(output: str) -> list[ComputeApp]:
    """Parse `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits`."""
    apps: list[ComputeApp] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or "no running processes" in line.lower():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        pid = _to_int(parts[0], -1)
        if pid <= 0:
            continue
        proc_name = parts[1]
        used_mib = _to_int(parts[2], 0) if len(parts) >= 3 else 0
        apps.append(ComputeApp(pid=pid, process_name=proc_name, used_memory_mib=used_mib))
    return apps


def build_vast_search_payload(cfg: DeployConfig) -> dict[str, Any]:
    """Build Vast.ai `POST /api/v0/bundles/` search filter payload."""
    return {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": cfg.gpus},
        "gpu_name": {"eq": cfg.gpu_name},
        "disk_space": {"gte": cfg.disk_gb},
        "cpu_ram": {"gte": DEFAULT_CPU_RAM_MB_PER_GPU * cfg.gpus},
        "reliability2": {"gte": DEFAULT_MIN_RELIABILITY},
        "type": "bid" if cfg.rent_type == "bid" else "on-demand",
        "allocated_storage": float(cfg.disk_gb),
        "order": [["dph_total", "asc"]],
        "limit": 100,
    }


def compute_offer_hourly_price(
    offer: Mapping[str, Any],
    rent_type: str,
    disk_gb: int,
) -> float:
    """Compute effective hourly USD price (including storage where available)."""
    dph_total = _to_float_opt(offer.get("dph_total"))
    dph_base = _to_float_opt(offer.get("dph_base"))
    min_bid = _to_float_opt(offer.get("min_bid"))
    storage_cost = _to_float_opt(offer.get("storage_cost"))
    storage_dph = (
        (storage_cost * float(disk_gb) / 730.0)
        if (storage_cost is not None and storage_cost > 0)
        else 0.0
    )

    if rent_type == "bid":
        if dph_total is not None and dph_total > 0:
            if min_bid is not None and min_bid > dph_total:
                return round(min_bid + storage_dph, 4)
            return round(dph_total, 4)
        if min_bid is not None and min_bid > 0:
            return round(min_bid + storage_dph, 4)
        if dph_base is not None and dph_base > 0:
            return round(dph_base + storage_dph, 4)
        return float("inf")

    # on-demand
    if dph_total is not None and dph_total > 0:
        return round(dph_total, 4)
    if dph_base is not None and dph_base > 0:
        return round(dph_base + storage_dph, 4)
    return float("inf")


def filter_and_rank_offers(
    offers: Sequence[Mapping[str, Any]],
    cfg: DeployConfig,
) -> list[dict[str, Any]]:
    """
    Defensively filter Vast.ai bundle offers client-side and return them sorted
    cheapest-first (tie-breaking on higher reliability2, then higher inet_down).
    """
    required_ram_mb = DEFAULT_CPU_RAM_MB_PER_GPU * cfg.gpus
    target_gpu = cfg.gpu_name.strip().lower()
    blocked_ids = set(BLOCKED_MACHINE_IDS) | set(cfg.blocked_machine_ids)
    qualified: list[dict[str, Any]] = []

    for raw in offers:
        if not isinstance(raw, Mapping):
            continue

        # Block known-broken hosts (e.g. machine_id 59247) + user --exclude-machines
        offer_machine_id = _to_int_opt(raw.get("machine_id"))
        if offer_machine_id is not None and offer_machine_id in blocked_ids:
            continue

        # Verified check (Vast uses boolean `verified` or string `verification`)
        verified_flag = raw.get("verified")
        verification_str = str(raw.get("verification") or "").strip().lower()
        if verified_flag is not True and verification_str != "verified":
            continue

        # Unrented & rentable check
        if raw.get("rentable") is not True:
            continue
        if bool(raw.get("rented", False)):
            continue

        # GPU count & name match
        if _to_int(raw.get("num_gpus"), -1) != cfg.gpus:
            continue
        offer_gpu = str(raw.get("gpu_name") or "").strip().lower()
        if target_gpu and offer_gpu != target_gpu:
            continue

        # Disk, RAM, reliability
        disk_space = _to_float(raw.get("disk_space"), 0.0)
        if disk_space < float(cfg.disk_gb):
            continue
        cpu_ram = _to_float(raw.get("cpu_ram"), 0.0)
        if cpu_ram < float(required_ram_mb):
            continue

        rel = _to_float_opt(raw.get("reliability2"))
        if rel is None:
            rel = _to_float(raw.get("reliability"), 0.0)
        if rel < DEFAULT_MIN_RELIABILITY:
            continue

        # CUDA driver compatibility check when provided (image is CUDA 12.8.1)
        cuda_max = _to_float_opt(raw.get("cuda_max_good"))
        if cuda_max is not None and cuda_max > 0 and cuda_max < 12.8:
            continue

        # Price cap check
        eff_price = compute_offer_hourly_price(raw, cfg.rent_type, cfg.disk_gb)
        if eff_price > cfg.max_price:
            continue
        if cfg.rent_type == "bid":
            min_bid = _to_float_opt(raw.get("min_bid"))
            if min_bid is not None and min_bid > cfg.max_price:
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


def compute_safe_initial_bid(min_bid: float, max_price: float) -> float:
    """
    Compute initial interruptible bid with a safe outbid margin above `min_bid`,
    strictly clamped by `max_price`.
    """
    if max_price <= 0:
        raise ValueError("max_price must be > 0")
    base = max(0.0, float(min_bid))
    return min(float(max_price), round(max(base * 1.06, base + 0.16), 2))


def is_instance_outbid_or_stopped(info: VastInstanceInfo) -> tuple[bool, str]:
    """Return `(True, reason)` if an instance is stopped/outbid on Vast.ai."""
    if info.intended_status == "stopped":
        detail = f" (status_msg={info.status_msg!r})" if info.status_msg else ""
        return True, f"intended_status='stopped'{detail}"
    msg_low = info.status_msg.lower()
    if "outbid" in msg_low:
        return True, f"status_msg={info.status_msg!r}"
    if "outbid" in info.actual_status.lower() or "outbid" in info.cur_state.lower():
        return True, f"state={info.actual_status}/{info.cur_state}"
    return False, ""


def build_pod_frpc_download_cmd(
    version: str = DEFAULT_FRPC_VERSION,
    release_url: str | None = None,
) -> str:
    """
    Build a bash script to download and verify `frpc` directly on the GPU pod
    from GitHub releases (~1-2s on pod NIC, zero Windows SFTP bottleneck).
    """
    url = release_url or (
        f"https://github.com/fatedier/frp/releases/download/"
        f"v{version}/frp_{version}_linux_amd64.tar.gz"
    )
    return (
        textwrap.dedent(
            f"""\
            set -euo pipefail
            FRPC_VER="{version}"
            FRPC_URL="{url}"
            mkdir -p /opt/frp

            if [ -x /opt/frp/frpc ]; then
                EXISTING_VER="$(/opt/frp/frpc --version 2>&1 || true)"
                case "${{EXISTING_VER}}" in
                    *"${{FRPC_VER}}"*)
                        echo "FRPC_ALREADY_OK ${{EXISTING_VER}}"
                        exit 0
                        ;;
                esac
            fi

            TMP_DIR="$(mktemp -d /tmp/frpc_dl.XXXXXX)"
            trap 'rm -rf "${{TMP_DIR}}"' EXIT

            curl -fSL --connect-timeout 15 --max-time 60 "${{FRPC_URL}}" -o "${{TMP_DIR}}/frp.tar.gz"
            tar -xzf "${{TMP_DIR}}/frp.tar.gz" -C "${{TMP_DIR}}"
            FRPC_EXTRACTED="$(find "${{TMP_DIR}}" -maxdepth 3 -type f -name frpc | head -n 1)"
            if [ -z "${{FRPC_EXTRACTED}}" ] || [ ! -f "${{FRPC_EXTRACTED}}" ]; then
                echo "ERROR: frpc binary not found in downloaded archive" >&2
                exit 1
            fi
            mv -f "${{FRPC_EXTRACTED}}" /opt/frp/frpc.tmp
            chmod +x /opt/frp/frpc.tmp
            mv -f /opt/frp/frpc.tmp /opt/frp/frpc

            VER_OUT="$(/opt/frp/frpc --version 2>&1)"
            echo "FRPC_DOWNLOADED ${{VER_OUT}}"
            case "${{VER_OUT}}" in
                *"${{FRPC_VER}}"*) ;;
                *)
                    echo "ERROR: Unexpected frpc --version output: ${{VER_OUT}}" >&2
                    exit 1
                    ;;
            esac
            """
        ).replace("\r\n", "\n")
    )


def build_pod_bootstrap_install_cmd(
    *,
    frpc_version: str = DEFAULT_FRPC_VERSION,
    frpc_release_url: str | None = None,
    giz_install_url: str = DEFAULT_GIZ_INSTALL_URL,
) -> str:
    """
    Build a bash script that installs required apt packages, then runs
    `gizlang` installation (`unset PROFILE`, `--profile ai --yes --no-modify-path`,
    locates `giz`/`gizlang` under `/opt/giz-ai` or `/root/.giz`, symlinks
    `/opt/giz-ai/bin/giz`) and `frpc v0.61.1` direct GitHub download IN PARALLEL.
    """
    url = frpc_release_url or (
        f"https://github.com/fatedier/frp/releases/download/"
        f"v{frpc_version}/frp_{frpc_version}_linux_amd64.tar.gz"
    )
    return (
        textwrap.dedent(
            f"""\
            set -euo pipefail
            export DEBIAN_FRONTEND=noninteractive
            export HOME="${{HOME:-/root}}"

            NEED_PKGS=()
            for bin_pkg in aria2c:aria2 numactl:numactl curl:curl flock:util-linux taskset:util-linux lscpu:util-linux python3:python3 tar:tar; do
                bin="${{bin_pkg%%:*}}"
                pkg="${{bin_pkg##*:}}"
                if ! command -v "${{bin}}" >/dev/null 2>&1; then
                    NEED_PKGS+=("${{pkg}}")
                fi
            done
            if [ "${{#NEED_PKGS[@]}}" -gt 0 ]; then
                apt-get update -qq
                apt-get install -y -qq ca-certificates "${{NEED_PKGS[@]}}"
            fi
            mkdir -p "{DEFAULT_GIZ_INSTALL_DIR}" "{DEFAULT_GIZ_INSTALL_DIR}/bin" "{DEFAULT_PERSISTENT_TUNE_DIR}" "{DEFAULT_MODELS_ROOT}" /opt/frp /var/log/giz

            find_giz_bin() {{
                local candidate
                for candidate in \\
                    "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" \\
                    "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" \\
                    "{DEFAULT_GIZ_INSTALL_DIR}/giz" \\
                    "{DEFAULT_GIZ_INSTALL_DIR}/gizlang" \\
                    "/root/.giz/bin/giz" \\
                    "/root/.giz/bin/gizlang" \\
                    "/root/.giz/giz" \\
                    "/root/.giz/gizlang"; do
                    if [ -x "${{candidate}}" ]; then
                        echo "${{candidate}}"
                        return 0
                    fi
                done
                local search_root
                for search_root in "{DEFAULT_GIZ_INSTALL_DIR}" /root/.giz; do
                    [ -d "${{search_root}}" ] || continue
                    candidate="$(find "${{search_root}}" -maxdepth 4 \\( -type f -o -type l \\) \\( -name giz -o -name gizlang \\) -perm -111 2>/dev/null | head -n 1 || true)"
                    if [ -n "${{candidate}}" ] && [ -x "${{candidate}}" ]; then
                        echo "${{candidate}}"
                        return 0
                    fi
                done
                return 1
            }}

            install_giz_job() {{
                local found=""
                found="$(find_giz_bin || true)"
                if [ -z "${{found}}" ]; then
                    unset PROFILE
                    curl -fsSL --connect-timeout 15 --max-time 120 "{giz_install_url}" \\
                        | env GIZ_INSTALL="{DEFAULT_GIZ_INSTALL_DIR}" GIZ_PROFILE=ai GIZ_YES=1 NO_MODIFY_PATH=1 \\
                          sh -s -- --profile ai --yes --no-modify-path
                    found="$(find_giz_bin || true)"
                fi
                if [ -z "${{found}}" ] || [ ! -x "${{found}}" ]; then
                    echo "ERROR: giz/gizlang binary not found under {DEFAULT_GIZ_INSTALL_DIR} or /root/.giz after install" >&2
                    ls -laR "{DEFAULT_GIZ_INSTALL_DIR}" /root/.giz 2>/dev/null || true
                    return 1
                fi
                mkdir -p "{DEFAULT_GIZ_INSTALL_DIR}/bin"
                if [ ! -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ] && [ "${{found}}" != "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ]; then
                    ln -sfn "${{found}}" "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz"
                fi
                local giz_bin="{DEFAULT_GIZ_INSTALL_DIR}/bin/giz"
                test -x "${{giz_bin}}"
                echo "GIZ_BIN_RESOLVED=${{found}} -> ${{giz_bin}}"
                "${{giz_bin}}" --version 2>&1 || ("${{giz_bin}}" --help 2>&1 || true) | sed -n '1,3p'
                GIZ_YES=1 {DEFAULT_GIZ_INSTALL_DIR}/bin/giz component add llm || true
            }}

            download_frpc_job() {{
                local frpc_ver="{frpc_version}"
                local frpc_url="{url}"
                if [ -x /opt/frp/frpc ]; then
                    local existing_ver=""
                    existing_ver="$(/opt/frp/frpc --version 2>&1 || true)"
                    case "${{existing_ver}}" in
                        *"${{frpc_ver}}"*)
                            echo "FRPC_ALREADY_OK ${{existing_ver}}"
                            return 0
                            ;;
                    esac
                fi
                local tmp_dir=""
                tmp_dir="$(mktemp -d /tmp/frpc_dl.XXXXXX)"
                if ! curl -fSL --connect-timeout 15 --max-time 60 "${{frpc_url}}" -o "${{tmp_dir}}/frp.tar.gz"; then
                    rm -rf "${{tmp_dir}}"
                    return 1
                fi
                if ! tar -xzf "${{tmp_dir}}/frp.tar.gz" -C "${{tmp_dir}}"; then
                    rm -rf "${{tmp_dir}}"
                    return 1
                fi
                local extracted=""
                extracted="$(find "${{tmp_dir}}" -maxdepth 3 -type f -name frpc | head -n 1 || true)"
                if [ -z "${{extracted}}" ] || [ ! -f "${{extracted}}" ]; then
                    rm -rf "${{tmp_dir}}"
                    return 1
                fi
                mv -f "${{extracted}}" /opt/frp/frpc.tmp
                chmod +x /opt/frp/frpc.tmp
                mv -f /opt/frp/frpc.tmp /opt/frp/frpc
                rm -rf "${{tmp_dir}}"
                local ver_out=""
                ver_out="$(/opt/frp/frpc --version 2>&1)"
                echo "FRPC_DOWNLOADED ${{ver_out}}"
                case "${{ver_out}}" in
                    *"${{frpc_ver}}"*) return 0 ;;
                    *) return 1 ;;
                esac
            }}

            GIZ_LOG="/tmp/giz_install.log"
            FRPC_LOG="/tmp/frpc_install.log"
            rm -f "${{GIZ_LOG}}" "${{FRPC_LOG}}"

            install_giz_job >"${{GIZ_LOG}}" 2>&1 &
            PID_GIZ=$!
            download_frpc_job >"${{FRPC_LOG}}" 2>&1 &
            PID_FRPC=$!

            RC_GIZ=0
            wait "${{PID_GIZ}}" || RC_GIZ=$?
            RC_FRPC=0
            wait "${{PID_FRPC}}" || RC_FRPC=$?

            cat "${{GIZ_LOG}}" || true
            cat "${{FRPC_LOG}}" || true
            rm -f "${{GIZ_LOG}}" "${{FRPC_LOG}}"

            if [ "${{RC_GIZ}}" -ne 0 ]; then
                echo "ERROR: giz/gizlang installation failed (rc=${{RC_GIZ}})" >&2
                exit "${{RC_GIZ}}"
            fi
            if [ "${{RC_FRPC}}" -ne 0 ]; then
                echo "WARNING: parallel frpc GitHub pre-download failed (rc=${{RC_FRPC}}); Step 5 will retry or fall back to VPS transfer." >&2
            fi
            """
        ).replace("\r\n", "\n")
    )


def build_persist_tune_cmd(*, sync_fs: bool = False) -> str:
    """
    Build a bash script that copies any generated `.tune` files to persistent
    `/opt/giz-ai/tune/` on disk (and mirrors them into `/dev/shm/giz-cache/tune/`).
    """
    sync_stmt = "sync" if sync_fs else ":"
    return (
        textwrap.dedent(
            f"""\
            set -euo pipefail
            PERSISTENT_TUNE_DIR="{DEFAULT_PERSISTENT_TUNE_DIR}"
            CACHE_ROOT="{DEFAULT_SHM_CACHE_ROOT}"
            MODEL_DIR="{DEFAULT_MODEL_DIR}"
            mkdir -p "${{PERSISTENT_TUNE_DIR}}" "${{CACHE_ROOT}}/tune"

            COPIED=0
            for search_dir in "${{CACHE_ROOT}}/tune" "${{CACHE_ROOT}}/gpu0" "${{CACHE_ROOT}}/gpu0a" "${{MODEL_DIR}}/tune" "${{MODEL_DIR}}" /root/.cache; do
                [ -d "${{search_dir}}" ] || continue
                while IFS= read -r -d '' f; do
                    bname="$(basename "${{f}}")"
                    if [ "${{f}}" != "${{PERSISTENT_TUNE_DIR}}/${{bname}}" ]; then
                        cp -au "${{f}}" "${{PERSISTENT_TUNE_DIR}}/${{bname}}"
                        COPIED=$(( COPIED + 1 ))
                    fi
                    if [ "${{f}}" != "${{CACHE_ROOT}}/tune/${{bname}}" ]; then
                        cp -au "${{f}}" "${{CACHE_ROOT}}/tune/${{bname}}"
                    fi
                done < <(find "${{search_dir}}" -maxdepth 3 -type f -name '*.tune' -print0 2>/dev/null || true)
            done
            {sync_stmt}
            FILES="$(find "${{PERSISTENT_TUNE_DIR}}" -maxdepth 1 -type f -name '*.tune' -printf '%f ' 2>/dev/null || true)"
            echo "PERSISTENT_TUNE_COPIED=${{COPIED}} FILES=${{FILES:-none}}"
            """
        ).replace("\r\n", "\n")
    )


def generate_frpc_toml(
    vps_host: str,
    frp_server_port: int,
    frp_token: str,
    cfg: DeployConfig,
) -> str:
    """Generate FRP v0.61.1 direct TLS `frpc.toml` content (LF line endings)."""
    lines: list[str] = [
        f'serverAddr = "{vps_host}"',
        f"serverPort = {frp_server_port}",
        "",
        'auth.method = "token"',
        f'auth.token = "{frp_token}"',
        "",
        "transport.tcpMux = false",
        "transport.tls.enable = true",
        f"transport.poolCount = {cfg.pool_count}",
        "",
        "loginFailExit = false",
        "",
    ]

    for idx, (local_port, remote_port, proxy_name) in enumerate(
        zip(cfg.local_gpu_ports, cfg.remote_gpu_ports, cfg.gpu_proxy_names)
    ):
        lines.extend(
            [
                "[[proxies]]",
                f'name = "{proxy_name}"',
                'type = "tcp"',
                'localIP = "127.0.0.1"',
                f"localPort = {local_port}",
                f"remotePort = {remote_port}",
                "",
            ]
        )

    lines.extend(
        [
            "[[proxies]]",
            f'name = "{cfg.ssh_proxy_name}"',
            'type = "tcp"',
            'localIP = "127.0.0.1"',
            "localPort = 22",
            f"remotePort = {cfg.ssh_remote_port}",
            "",
        ]
    )
    return "\n".join(lines)


def generate_run_frpc_sh() -> str:
    """Generate `flock`-guarded auto-restarting `/opt/frp/run_frpc.sh` supervisor."""
    return (
        textwrap.dedent(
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
    )


def generate_launch_gpu_sh(cfg: DeployConfig, effective_cache_gb: int) -> str:
    """
    Generate permanent, zero-secret, idempotent `/opt/giz-ai/launch_gpu.sh`.

    - Accepts `<gpu_idx> [slot]` (`slot` is `a`/`b` for DP=16, omitted for DP=8).
    - Reads API key at runtime from `/opt/giz-ai/api_key.txt` (`GIZ_AI_API_KEY` env var only).
    - Guards `/var/run/giz-gpu<wkey>.pid` against container-restart PID reuse by verifying
      `/proc/${OLD_PID}/cmdline` (`tr '\\0' ' '`) matches `giz.*--port[[:space:]]+${PORT}([[:space:]]|$)`;
      removes stale PID files and keeps a `pgrep -f` fallback so a live worker on that exact port
      is never double-launched even if its PID file is missing.
    - Applies NUMA-local + disjoint physical CPU core pinning (`numactl` strictly before `taskset`),
      CUDA MPS detection (live daemon process check, never stale socket alone), and dynamic `GIZLANG_AI_GB`.
    """
    cache_gb_explicit_int = 1 if cfg.cache_gb_explicit else 0
    return (
        textwrap.dedent(
            f"""\
            #!/usr/bin/env bash
            # Permanent idempotent GizLang worker launcher (DP={cfg.total_workers}: {cfg.gpus} GPUs x {cfg.workers_per_gpu} workers/GPU)
            set -u
            export HOME="${{HOME:-/root}}"
            export GIZ_YES=1
            unset PROFILE

            NUM_GPUS={cfg.gpus}
            WORKERS_PER_GPU={cfg.workers_per_gpu}
            TOTAL_WORKERS=$(( NUM_GPUS * WORKERS_PER_GPU ))
            MODEL_ALIAS="{DEFAULT_MODEL_REPO}"
            MODELS_ROOT="{DEFAULT_MODELS_ROOT}"
            MODEL_DIR="{DEFAULT_MODEL_DIR}"
            API_KEY_FILE="{DEFAULT_API_KEY_POD_PATH}"
            CACHE_ROOT="{DEFAULT_SHM_CACHE_ROOT}"
            PERSISTENT_TUNE_DIR="{DEFAULT_PERSISTENT_TUNE_DIR}"
            LOG_DIR="/var/log/giz"
            BASE_PORT={DEFAULT_LOCAL_BASE_PORT}
            SLOT_B_OFFSET={DEFAULT_DP16_LOCAL_SLOT_B_OFFSET}
            SLOT_A_RESERVE_BYTES={DEFAULT_DP16_SLOT_A_RESERVE_BYTES}
            SLOT_B_RESERVE_BYTES={DEFAULT_DP16_SLOT_B_RESERVE_BYTES}
            SLOTS={cfg.slots}
            QUEUE={cfg.queue}
            KV="{cfg.kv}"
            ROWS={cfg.rows}
            FUSE="{cfg.fuse}"
            DRAFTS={cfg.drafts}
            CONTEXT={cfg.context}
            CACHE_GB_REQ={effective_cache_gb}
            CACHE_GB_EXPLICIT={cache_gb_explicit_int}
            CUDA_MPS_PIPE_DIR="{DEFAULT_CUDA_MPS_PIPE_DIR}"
            CUDA_MPS_LOG_DIR="{DEFAULT_CUDA_MPS_LOG_DIR}"

            GPU_IDX="${{1:-0}}"
            if ! [[ "${{GPU_IDX}}" =~ ^[0-9]+$ ]] || [ "${{GPU_IDX}}" -ge "${{NUM_GPUS}}" ]; then
                echo "[launch_gpu] ERROR: invalid GPU_IDX='${{GPU_IDX}}' (expected 0..$(( NUM_GPUS - 1 )))" >&2
                exit 2
            fi

            SLOT=""
            RESERVE_BYTES=0
            if [ "${{WORKERS_PER_GPU}}" -eq 2 ]; then
                SLOT="${{2:-a}}"
                case "${{SLOT}}" in
                    a|A)
                        SLOT="a"
                        PORT=$(( BASE_PORT + GPU_IDX ))
                        RESERVE_BYTES="${{SLOT_A_RESERVE_BYTES}}"
                        ;;
                    b|B)
                        SLOT="b"
                        PORT=$(( BASE_PORT + SLOT_B_OFFSET + GPU_IDX ))
                        RESERVE_BYTES="${{SLOT_B_RESERVE_BYTES}}"
                        ;;
                    *)
                        echo "[launch_gpu] ERROR: invalid SLOT='${{SLOT}}' (expected 'a' or 'b')" >&2
                        exit 2
                        ;;
                esac
                WKEY="${{GPU_IDX}}${{SLOT}}"
            else
                PORT=$(( BASE_PORT + GPU_IDX ))
                WKEY="${{GPU_IDX}}"
            fi

            GPU_CACHE="${{CACHE_ROOT}}/gpu${{WKEY}}"
            LOG_FILE="${{LOG_DIR}}/gpu${{WKEY}}.log"
            PID_FILE="/var/run/giz-gpu${{WKEY}}.pid"

            mkdir -p "${{LOG_DIR}}" "${{CACHE_ROOT}}/weights" "${{CACHE_ROOT}}/tune" "${{PERSISTENT_TUNE_DIR}}" "${{GPU_CACHE}}" /var/log /var/run
            ln -sfn "${{CACHE_ROOT}}/weights" "${{GPU_CACHE}}/weights"
            ln -sfn "${{CACHE_ROOT}}/tune" "${{GPU_CACHE}}/tune"

            # Guard against stale PID reuse across container restarts:
            # verify /proc/<pid>/cmdline matches this exact giz worker AND --port before trusting PID_FILE.
            if [ -f "${{PID_FILE}}" ]; then
                OLD_PID="$(tr -dc '0-9' < "${{PID_FILE}}" 2>/dev/null || true)"
                if [ -n "${{OLD_PID}}" ] && [ "${{OLD_PID}}" != "$$" ] && [ -r "/proc/${{OLD_PID}}/cmdline" ] \\
                    && tr '\\0' ' ' < "/proc/${{OLD_PID}}/cmdline" 2>/dev/null | grep -qE "giz.*--port[[:space:]]+${{PORT}}([[:space:]]|$)"; then
                    echo "[launch_gpu] GPU ${{WKEY}} (:${{PORT}}) already running (verified pid=${{OLD_PID}}); skipping."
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
                echo "[launch_gpu] GPU ${{WKEY}} (:${{PORT}}) already running (pgrep pid=${{EXISTING_PID}}); skipping."
                exit 0
            fi

            # Restore persistent kernel .tune files into /dev/shm cache after container restart
            if compgen -G "${{PERSISTENT_TUNE_DIR}}/*.tune" >/dev/null 2>&1; then
                cp -au "${{PERSISTENT_TUNE_DIR}}"/*.tune "${{CACHE_ROOT}}/tune/" 2>/dev/null || true
            fi

            GIZ_BIN=""
            for candidate in \\
                "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" \\
                "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" \\
                "{DEFAULT_GIZ_INSTALL_DIR}/giz" \\
                "{DEFAULT_GIZ_INSTALL_DIR}/gizlang" \\
                "/root/.giz/bin/giz" \\
                "/root/.giz/bin/gizlang" \\
                "/root/.giz/giz" \\
                "/root/.giz/gizlang"; do
                if [ -x "${{candidate}}" ]; then
                    GIZ_BIN="${{candidate}}"
                    break
                fi
            done
            if [ -z "${{GIZ_BIN}}" ]; then
                if command -v giz >/dev/null 2>&1; then
                    GIZ_BIN="$(command -v giz)"
                elif command -v gizlang >/dev/null 2>&1; then
                    GIZ_BIN="$(command -v gizlang)"
                else
                    echo "[launch_gpu] ERROR: giz/gizlang binary not found under {DEFAULT_GIZ_INSTALL_DIR} or /root/.giz" >&2
                    exit 1
                fi
            fi

            if [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ]; then
                GIZ_YES=1 {DEFAULT_GIZ_INSTALL_DIR}/bin/giz component add llm >/dev/null 2>&1 || true
            else
                GIZ_YES=1 "${{GIZ_BIN}}" component add llm >/dev/null 2>&1 || true
            fi

            if [ ! -f "${{API_KEY_FILE}}" ]; then
                echo "[launch_gpu] ERROR: missing API key file ${{API_KEY_FILE}}" >&2
                exit 1
            fi
            API_KEY="$(tr -d '\\r\\n' < "${{API_KEY_FILE}}")"

            # Compute dynamic per-worker GIZLANG_AI_GB: ((SHM_GB * 76) / 100) / TOTAL_WORKERS, clamped 8..36
            SHM_GB="$(df -BG --output=size /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9')"
            CACHE_GB="${{CACHE_GB_REQ}}"
            if [ -n "${{SHM_GB}}" ] && [ "${{SHM_GB}}" -gt 0 ]; then
                DYN_GB=$(( (SHM_GB * {DEFAULT_CACHE_SHM_PERCENT} + (50 * TOTAL_WORKERS)) / (100 * TOTAL_WORKERS) ))
                [ "${{DYN_GB}}" -lt {DEFAULT_CACHE_GB_MIN} ] && DYN_GB={DEFAULT_CACHE_GB_MIN}
                [ "${{DYN_GB}}" -gt {DEFAULT_CACHE_GB_MAX} ] && DYN_GB={DEFAULT_CACHE_GB_MAX}
                if [ $(( DYN_GB * TOTAL_WORKERS )) -gt "${{SHM_GB}}" ]; then
                    DYN_GB=$(( (SHM_GB * {DEFAULT_CACHE_SHM_PERCENT}) / (100 * TOTAL_WORKERS) ))
                    [ "${{DYN_GB}}" -lt 1 ] && DYN_GB=1
                fi
                if [ "${{CACHE_GB_EXPLICIT}}" -eq 1 ]; then
                    [ "${{CACHE_GB}}" -gt "${{DYN_GB}}" ] && CACHE_GB="${{DYN_GB}}"
                else
                    CACHE_GB="${{DYN_GB}}"
                fi
            fi

            # Detect PCIe GPU -> NUMA node map
            declare -A GPU_NUMA
            while IFS=',' read -r gidx raw_bdf; do
                gidx="$(echo "${{gidx}}" | tr -d '[:space:]')"
                raw_bdf="$(echo "${{raw_bdf}}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')"
                [ -z "${{gidx}}" ] && continue
                bdf="${{raw_bdf#0000}}"
                node="-1"
                if [ -r "/sys/bus/pci/devices/${{bdf}}/numa_node" ]; then
                    node="$(cat "/sys/bus/pci/devices/${{bdf}}/numa_node" 2>/dev/null || echo -1)"
                elif [ -r "/sys/bus/pci/devices/${{raw_bdf}}/numa_node" ]; then
                    node="$(cat "/sys/bus/pci/devices/${{raw_bdf}}/numa_node" 2>/dev/null || echo -1)"
                fi
                if [ -z "${{node}}" ] || [ "${{node}}" -lt 0 ] 2>/dev/null; then
                    node=0
                fi
                GPU_NUMA["${{gidx}}"]="${{node}}"
            done < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>/dev/null || true)

            NODE="${{GPU_NUMA[${{GPU_IDX}}]:-0}}"

            # Compute disjoint physical CPU core slice on NODE
            expand_cpulist() {{
                local spec="$1" part a b c
                local out=() _parts=()
                IFS=',' read -r -a _parts <<< "${{spec}}"
                for part in ${{_parts[@]+"${{_parts[@]}}"}}; do
                    [ -z "${{part}}" ] && continue
                    case "${{part}}" in
                        *-*)
                            a="${{part%-*}}"
                            b="${{part#*-}}"
                            if [[ "${{a}}" =~ ^[0-9]+$ ]] && [[ "${{b}}" =~ ^[0-9]+$ ]]; then
                                for (( c=a; c<=b; c++ )); do out+=("${{c}}"); done
                            fi
                            ;;
                        *)
                            [[ "${{part}}" =~ ^[0-9]+$ ]] && out+=("${{part}}")
                            ;;
                    esac
                done
                [ "${{#out[@]}}" -gt 0 ] && printf '%s\\n' "${{out[@]}}"
            }}

            compact_cpulist() {{
                local start="" prev="" cur
                local ranges=()
                for cur in "$@"; do
                    [ -z "${{cur}}" ] && continue
                    if [ -z "${{start}}" ]; then
                        start="${{cur}}"; prev="${{cur}}"
                    elif [ "${{cur}}" -eq $(( prev + 1 )) ]; then
                        prev="${{cur}}"
                    else
                        if [ "${{start}}" -eq "${{prev}}" ]; then ranges+=("${{start}}"); else ranges+=("${{start}}-${{prev}}"); fi
                        start="${{cur}}"; prev="${{cur}}"
                    fi
                done
                if [ -n "${{start}}" ]; then
                    if [ "${{start}}" -eq "${{prev}}" ]; then ranges+=("${{start}}"); else ranges+=("${{start}}-${{prev}}"); fi
                fi
                if [ "${{#ranges[@]}}" -gt 0 ]; then
                    local IFS=','
                    printf '%s' "${{ranges[*]}}"
                fi
            }}

            declare -A ALLOWED_CPU
            HAS_ALLOWED_FILTER=0
            ALLOWED_SPEC="$(awk '/^Cpus_allowed_list:/ {{print $2}}' /proc/self/status 2>/dev/null || true)"
            if [ -n "${{ALLOWED_SPEC}}" ]; then
                while IFS= read -r _c; do
                    [ -n "${{_c}}" ] || continue
                    ALLOWED_CPU["${{_c}}"]=1
                    HAS_ALLOWED_FILTER=1
                done < <(expand_cpulist "${{ALLOWED_SPEC}}")
            fi

            NODE_CPUS=()
            declare -A SEEN_CORE
            if command -v lscpu >/dev/null 2>&1; then
                while IFS=',' read -r _cpu _core _node; do
                    [[ "${{_cpu}}" =~ ^[0-9]+$ ]] || continue
                    [[ "${{_core}}" =~ ^[0-9]+$ ]] || _core="${{_cpu}}"
                    [[ "${{_node}}" =~ ^[0-9]+$ ]] || _node=0
                    [ "${{_node}}" -eq "${{NODE}}" ] || continue
                    if [ "${{HAS_ALLOWED_FILTER}}" -eq 1 ] && [ -z "${{ALLOWED_CPU[${{_cpu}}]:-}}" ]; then
                        continue
                    fi
                    if [ -z "${{SEEN_CORE[${{_core}}]:-}}" ]; then
                        SEEN_CORE["${{_core}}"]=1
                        NODE_CPUS+=("${{_cpu}}")
                    fi
                done < <(lscpu -p=CPU,CORE,NODE 2>/dev/null | grep -v '^#' || true)
            fi
            if [ "${{#NODE_CPUS[@]}}" -eq 0 ] && [ -r "/sys/devices/system/node/node${{NODE}}/cpulist" ]; then
                _raw_list="$(cat "/sys/devices/system/node/node${{NODE}}/cpulist" 2>/dev/null || true)"
                while IFS= read -r _cpu; do
                    [ -n "${{_cpu}}" ] || continue
                    if [ "${{HAS_ALLOWED_FILTER}}" -eq 1 ] && [ -z "${{ALLOWED_CPU[${{_cpu}}]:-}}" ]; then
                        continue
                    fi
                    _core="${{_cpu}}"
                    if [ -r "/sys/devices/system/cpu/cpu${{_cpu}}/topology/core_id" ]; then
                        _core="$(cat "/sys/devices/system/cpu/cpu${{_cpu}}/topology/core_id" 2>/dev/null || echo "${{_cpu}}")"
                    fi
                    if [ -z "${{SEEN_CORE[${{_core}}]:-}}" ]; then
                        SEEN_CORE["${{_core}}"]=1
                        NODE_CPUS+=("${{_cpu}}")
                    fi
                done < <(expand_cpulist "${{_raw_list}}")
            fi

            NODE_WORKERS=0
            WORKER_RANK=0
            for (( _g=0; _g<NUM_GPUS; _g++ )); do
                [ "${{GPU_NUMA[${{_g}}]:-0}}" -eq "${{NODE}}" ] || continue
                if [ "${{WORKERS_PER_GPU}}" -eq 2 ]; then
                    for _s in a b; do
                        if [ "${{_g}}" -eq "${{GPU_IDX}}" ] && [ "${{_s}}" = "${{SLOT}}" ]; then
                            WORKER_RANK="${{NODE_WORKERS}}"
                        fi
                        NODE_WORKERS=$(( NODE_WORKERS + 1 ))
                    done
                else
                    if [ "${{_g}}" -eq "${{GPU_IDX}}" ]; then
                        WORKER_RANK="${{NODE_WORKERS}}"
                    fi
                    NODE_WORKERS=$(( NODE_WORKERS + 1 ))
                fi
            done

            CPU_LIST=""
            if [ "${{NODE_WORKERS}}" -gt 0 ] && [ "${{#NODE_CPUS[@]}}" -ge "${{NODE_WORKERS}}" ]; then
                _slice=$(( ${{#NODE_CPUS[@]}} / NODE_WORKERS ))
                _start=$(( WORKER_RANK * _slice ))
                _sub=("${{NODE_CPUS[@]:${{_start}}:${{_slice}}}}")
                CPU_LIST="$(compact_cpulist "${{_sub[@]}}")"
            fi

            # CRITICAL ORDERING: ALWAYS place taskset AFTER numactl so numactl never overwrites taskset's CPU mask!
            PIN_CMD=()
            if command -v numactl >/dev/null 2>&1; then
                if numactl "--cpunodebind=${{NODE}}" "--preferred=${{NODE}}" true >/dev/null 2>&1; then
                    PIN_CMD=(numactl "--cpunodebind=${{NODE}}" "--preferred=${{NODE}}")
                elif numactl "--cpunodebind=${{NODE}}" true >/dev/null 2>&1; then
                    PIN_CMD=(numactl "--cpunodebind=${{NODE}}")
                fi
            fi
            if [ -n "${{CPU_LIST}}" ] && command -v taskset >/dev/null 2>&1; then
                if ${{PIN_CMD[@]+"${{PIN_CMD[@]}}"}} taskset -c "${{CPU_LIST}}" true >/dev/null 2>&1; then
                    PIN_CMD+=(taskset -c "${{CPU_LIST}}")
                else
                    CPU_LIST=""
                fi
            fi

            # Attach to CUDA MPS only when the live daemon process is running (never trust stale socket alone)
            MPS_ACTIVE=0
            if [ "${{WORKERS_PER_GPU}}" -ge 2 ] \\
                && (pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1 || pgrep -f '(^|/)nvidia-cuda-mps-control([[:space:]]|$)' >/dev/null 2>&1) \\
                && [ -d "${{CUDA_MPS_PIPE_DIR}}" ]; then
                export CUDA_MPS_PIPE_DIRECTORY="${{CUDA_MPS_PIPE_DIR}}"
                export CUDA_MPS_LOG_DIRECTORY="${{CUDA_MPS_LOG_DIR}}"
                MPS_ACTIVE=1
            else
                unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
            fi

            SERVE_ARGS=(
                --host 127.0.0.1
                --port "${{PORT}}"
            )
            if [ "${{RESERVE_BYTES}}" -gt 0 ]; then
                SERVE_ARGS+=(--reserve "${{RESERVE_BYTES}}")
            fi
            SERVE_ARGS+=(
                --slots "${{SLOTS}}"
                --queue "${{QUEUE}}"
                --kv "${{KV}}"
                --rows "${{ROWS}}"
            )
            if [ -n "${{FUSE}}" ] && [ "${{FUSE}}" != "none" ]; then
                SERVE_ARGS+=(--fuse "${{FUSE}}")
            fi
            if [ "${{DRAFTS}}" -gt 0 ]; then
                SERVE_ARGS+=(--drafts "${{DRAFTS}}")
            fi
            SERVE_ARGS+=(
                --context "${{CONTEXT}}"
                "${{MODEL_ALIAS}}=${{MODEL_DIR}}"
            )

            echo "[launch_gpu] Starting GPU ${{WKEY}} on 127.0.0.1:${{PORT}} (NUMA=${{NODE}} cpus=${{CPU_LIST:-numa-only}} mps=${{MPS_ACTIVE}} reserve=${{RESERVE_BYTES}} GIZLANG_AI_GB=${{CACHE_GB}} slots=${{SLOTS}} queue=${{QUEUE}} kv=${{KV}} rows=${{ROWS}} fuse=${{FUSE}} drafts=${{DRAFTS}})..."
            HOME="${{HOME}}" \\
            GIZ_YES=1 \\
            CUDA_VISIBLE_DEVICES="${{GPU_IDX}}" \\
            GIZ_AI_API_KEY="${{API_KEY}}" \\
            GIZLANG_MODELS="${{MODELS_ROOT}}" \\
            GIZLANG_CACHE="${{GPU_CACHE}}" \\
            GIZLANG_AI_GB="${{CACHE_GB}}" \\
            nohup ${{PIN_CMD[@]+"${{PIN_CMD[@]}}"}} "${{GIZ_BIN}}" ai serve \\
                "${{SERVE_ARGS[@]}}" \\
                </dev/null >>"${{LOG_FILE}}" 2>&1 &
            LAUNCHED_PID=$!
            printf '%s\\n' "${{LAUNCHED_PID}}" > "${{PID_FILE}}"
            echo "[launch_gpu] Launched GPU ${{WKEY}} pid=${{LAUNCHED_PID}} port=${{PORT}} pid_file=${{PID_FILE}}"
            """
        ).replace("\r\n", "\n")
    )


def generate_onstart_sh(cfg: DeployConfig, effective_cache_gb: int) -> str:
    """
    Generate permanent, idempotent `/root/onstart.sh` for the GPU pod.

    - Reads API key at runtime from `/opt/giz-ai/api_key.txt` (zero secrets baked in;
      passes `GIZ_AI_API_KEY` via env var, NEVER `--api-key` in CLI args).
    - Exports `HOME="${HOME:-/root}"`, `GIZ_YES=1`, `unset PROFILE`, and runs
      `GIZ_YES=1 /opt/giz-ai/bin/giz component add llm || true` before serving.
    - Dynamically computes `GIZLANG_AI_GB` as `((SHM_GB * 76) / 100) / TOTAL_WORKERS`,
      clamped `8..36` GiB (safety-capped if `/dev/shm` is unusually small).
    - Computes disjoint per-worker physical CPU core slices per NUMA node (`lscpu` /
      `/sys/devices/system/node/node${NODE}/cpulist`, intersected with container
      `Cpus_allowed_list`) and ALWAYS runs `numactl --cpunodebind="$NODE" taskset -c "$CPU_LIST" ...`
      (`taskset` strictly AFTER `numactl` so `numactl` never overwrites the CPU mask),
      gracefully falling back to `numactl` alone if fewer physical cores exist.
    - When `workers_per_gpu == 2` (`DP=16`):
      - Starts multi-GPU CUDA MPS (`nvidia-cuda-mps-control -d`, `/tmp/nvidia-mps`,
        graceful fallback to non-MPS if unavailable/unpermitted).
      - Runs Two-Stage Ordered Boot: ALL Slot `a` (`--reserve 51539607552`, integer
        bytes) until ALL Slot `a` pass `/health` `ready:true` (persisting `.tune`
        after GPU `0a`) -> THEN ALL Slot `b` (`--reserve 1073741824`, ports
        `BASE_PORT+50+idx`) until ALL Slot `b` pass `/health` `ready:true`.
    - Ensures `sshd` and `flock`-guarded `/opt/frp/run_frpc.sh` are running.
    """
    local_ports_summary = format_port_ranges(cfg.local_gpu_ports)
    cache_gb_explicit_int = 1 if cfg.cache_gb_explicit else 0
    return (
        textwrap.dedent(
            f"""\
            #!/usr/bin/env bash
            # Permanent idempotent GizLang DP={cfg.total_workers} ({cfg.gpus} GPUs x {cfg.workers_per_gpu} workers/GPU) + Direct TLS FRP recovery script
            # Role: {cfg.role} | Prefix: {cfg.proxy_prefix} | Local: {local_ports_summary}
            set -u
            export HOME="${{HOME:-/root}}"
            export GIZ_YES=1
            unset PROFILE

            NUM_GPUS={cfg.gpus}
            WORKERS_PER_GPU={cfg.workers_per_gpu}
            TOTAL_WORKERS=$(( NUM_GPUS * WORKERS_PER_GPU ))
            MODEL_ALIAS="{DEFAULT_MODEL_REPO}"
            MODELS_ROOT="{DEFAULT_MODELS_ROOT}"
            MODEL_DIR="{DEFAULT_MODEL_DIR}"
            API_KEY_FILE="{DEFAULT_API_KEY_POD_PATH}"
            CACHE_ROOT="{DEFAULT_SHM_CACHE_ROOT}"
            PERSISTENT_TUNE_DIR="{DEFAULT_PERSISTENT_TUNE_DIR}"
            LOG_DIR="/var/log/giz"
            BASE_PORT={DEFAULT_LOCAL_BASE_PORT}
            SLOT_B_OFFSET={DEFAULT_DP16_LOCAL_SLOT_B_OFFSET}
            SLOT_A_RESERVE_BYTES={DEFAULT_DP16_SLOT_A_RESERVE_BYTES}
            SLOT_B_RESERVE_BYTES={DEFAULT_DP16_SLOT_B_RESERVE_BYTES}
            SLOTS={cfg.slots}
            QUEUE={cfg.queue}
            KV="{cfg.kv}"
            ROWS={cfg.rows}
            FUSE="{cfg.fuse}"
            DRAFTS={cfg.drafts}
            CONTEXT={cfg.context}
            CACHE_GB_REQ={effective_cache_gb}
            CACHE_GB_EXPLICIT={cache_gb_explicit_int}
            CUDA_MPS_PIPE_DIR="{DEFAULT_CUDA_MPS_PIPE_DIR}"
            CUDA_MPS_LOG_DIR="{DEFAULT_CUDA_MPS_LOG_DIR}"
            MPS_ACTIVE=0

            mkdir -p "${{LOG_DIR}}" "${{CACHE_ROOT}}/weights" "${{CACHE_ROOT}}/tune" "${{PERSISTENT_TUNE_DIR}}" /var/log /var/run

            # Belt-and-suspenders: clean stale /var/run/giz-gpu*.pid files left on container overlay across restarts
            # (Docker reuses low PIDs; never trust a PID file unless /proc/<pid>/cmdline matches a live giz worker)
            for _pidf in /var/run/giz-gpu*.pid; do
                [ -f "${{_pidf}}" ] || continue
                _old_pid="$(tr -dc '0-9' < "${{_pidf}}" 2>/dev/null || true)"
                _expected_pat='giz'
                _bname="$(basename "${{_pidf}}")"
                if [[ "${{_bname}}" =~ ^giz-gpu([0-9]+)([ab]?)\\.pid$ ]]; then
                    _gidx="${{BASH_REMATCH[1]}}"
                    _gslot="${{BASH_REMATCH[2]}}"
                    if [ "${{_gslot}}" = "b" ]; then
                        _exp_port=$(( BASE_PORT + SLOT_B_OFFSET + 10#${{_gidx}} ))
                    else
                        _exp_port=$(( BASE_PORT + 10#${{_gidx}} ))
                    fi
                    _expected_pat="giz.*--port[[:space:]]+${{_exp_port}}([[:space:]]|$)"
                fi
                if [ -z "${{_old_pid}}" ] || [ ! -r "/proc/${{_old_pid}}/cmdline" ] \\
                    || ! tr '\\0' ' ' < "/proc/${{_old_pid}}/cmdline" 2>/dev/null | grep -qE "${{_expected_pat}}"; then
                    echo "[onstart] Removing stale PID file ${{_pidf}} (pid=${{_old_pid:-empty}} not matching ${{_expected_pat}})."
                    rm -f "${{_pidf}}"
                fi
            done

            # Restore persistent kernel .tune files from disk into /dev/shm cache (and model tune dir) after container restart
            if compgen -G "${{PERSISTENT_TUNE_DIR}}/*.tune" >/dev/null 2>&1; then
                cp -au "${{PERSISTENT_TUNE_DIR}}"/*.tune "${{CACHE_ROOT}}/tune/" 2>/dev/null || true
                if [ -d "${{MODEL_DIR}}" ]; then
                    mkdir -p "${{MODEL_DIR}}/tune"
                    cp -au "${{PERSISTENT_TUNE_DIR}}"/*.tune "${{MODEL_DIR}}/tune/" 2>/dev/null || true
                fi
            fi

            persist_tune_files() {{
                mkdir -p "${{PERSISTENT_TUNE_DIR}}" "${{CACHE_ROOT}}/tune"
                local f bname copied=0
                for search_dir in "${{CACHE_ROOT}}/tune" "${{CACHE_ROOT}}/gpu0" "${{CACHE_ROOT}}/gpu0a" "${{MODEL_DIR}}/tune" "${{MODEL_DIR}}" /root/.cache; do
                    [ -d "${{search_dir}}" ] || continue
                    while IFS= read -r -d '' f; do
                        bname="$(basename "${{f}}")"
                        if [ "${{f}}" != "${{PERSISTENT_TUNE_DIR}}/${{bname}}" ]; then
                            cp -au "${{f}}" "${{PERSISTENT_TUNE_DIR}}/${{bname}}" 2>/dev/null || true
                            copied=$(( copied + 1 ))
                        fi
                        if [ "${{f}}" != "${{CACHE_ROOT}}/tune/${{bname}}" ]; then
                            cp -au "${{f}}" "${{CACHE_ROOT}}/tune/${{bname}}" 2>/dev/null || true
                        fi
                    done < <(find "${{search_dir}}" -maxdepth 3 -type f -name '*.tune' -print0 2>/dev/null || true)
                done
                if [ "${{copied}}" -gt 0 ]; then
                    echo "[onstart] Persisted ${{copied}} kernel .tune file(s) to ${{PERSISTENT_TUNE_DIR}}."
                fi
            }}

            GIZ_BIN=""
            for candidate in \\
                "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" \\
                "{DEFAULT_GIZ_INSTALL_DIR}/bin/gizlang" \\
                "{DEFAULT_GIZ_INSTALL_DIR}/giz" \\
                "{DEFAULT_GIZ_INSTALL_DIR}/gizlang" \\
                "/root/.giz/bin/giz" \\
                "/root/.giz/bin/gizlang" \\
                "/root/.giz/giz" \\
                "/root/.giz/gizlang"; do
                if [ -x "${{candidate}}" ]; then
                    GIZ_BIN="${{candidate}}"
                    break
                fi
            done
            if [ -z "${{GIZ_BIN}}" ]; then
                for search_root in "{DEFAULT_GIZ_INSTALL_DIR}" /root/.giz; do
                    [ -d "${{search_root}}" ] || continue
                    GIZ_BIN="$(find "${{search_root}}" -maxdepth 4 \\( -type f -o -type l \\) \\( -name giz -o -name gizlang \\) -perm -111 2>/dev/null | head -n 1 || true)"
                    [ -n "${{GIZ_BIN}}" ] && break
                done
            fi
            if [ -z "${{GIZ_BIN}}" ]; then
                if command -v giz >/dev/null 2>&1; then
                    GIZ_BIN="$(command -v giz)"
                elif command -v gizlang >/dev/null 2>&1; then
                    GIZ_BIN="$(command -v gizlang)"
                else
                    echo "[onstart] ERROR: giz/gizlang binary not found under {DEFAULT_GIZ_INSTALL_DIR} or /root/.giz" >&2
                    exit 1
                fi
            fi

            # Ensure @giz/llm component is installed non-interactively (idempotent on restart)
            if [ -x "{DEFAULT_GIZ_INSTALL_DIR}/bin/giz" ]; then
                GIZ_YES=1 {DEFAULT_GIZ_INSTALL_DIR}/bin/giz component add llm >/dev/null 2>&1 || true
            else
                GIZ_YES=1 "${{GIZ_BIN}}" component add llm >/dev/null 2>&1 || true
            fi

            if [ ! -f "${{API_KEY_FILE}}" ]; then
                echo "[onstart] ERROR: missing API key file ${{API_KEY_FILE}}" >&2
                exit 1
            fi
            API_KEY="$(tr -d '\\r\\n' < "${{API_KEY_FILE}}")"

            # Compute dynamic per-worker GIZLANG_AI_GB: ((SHM_GB * 76) / 100) / TOTAL_WORKERS, clamped 8..36
            SHM_GB="$(df -BG --output=size /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9')"
            CACHE_GB="${{CACHE_GB_REQ}}"
            if [ -n "${{SHM_GB}}" ] && [ "${{SHM_GB}}" -gt 0 ]; then
                DYN_GB=$(( (SHM_GB * {DEFAULT_CACHE_SHM_PERCENT} + (50 * TOTAL_WORKERS)) / (100 * TOTAL_WORKERS) ))
                if [ "${{DYN_GB}}" -lt {DEFAULT_CACHE_GB_MIN} ]; then
                    DYN_GB={DEFAULT_CACHE_GB_MIN}
                fi
                if [ "${{DYN_GB}}" -gt {DEFAULT_CACHE_GB_MAX} ]; then
                    DYN_GB={DEFAULT_CACHE_GB_MAX}
                fi
                if [ $(( DYN_GB * TOTAL_WORKERS )) -gt "${{SHM_GB}}" ]; then
                    DYN_GB=$(( (SHM_GB * {DEFAULT_CACHE_SHM_PERCENT}) / (100 * TOTAL_WORKERS) ))
                    if [ "${{DYN_GB}}" -lt 1 ]; then
                        DYN_GB=1
                    fi
                fi
                if [ "${{CACHE_GB_EXPLICIT}}" -eq 1 ]; then
                    if [ "${{CACHE_GB}}" -gt "${{DYN_GB}}" ]; then
                        CACHE_GB="${{DYN_GB}}"
                    fi
                else
                    CACHE_GB="${{DYN_GB}}"
                fi
            fi

            # Detect PCIe GPU -> NUMA node map
            declare -A GPU_NUMA
            while IFS=',' read -r gidx raw_bdf; do
                gidx="$(echo "${{gidx}}" | tr -d '[:space:]')"
                raw_bdf="$(echo "${{raw_bdf}}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')"
                [ -z "${{gidx}}" ] && continue
                bdf="${{raw_bdf#0000}}"
                node="-1"
                if [ -r "/sys/bus/pci/devices/${{bdf}}/numa_node" ]; then
                    node="$(cat "/sys/bus/pci/devices/${{bdf}}/numa_node" 2>/dev/null || echo -1)"
                elif [ -r "/sys/bus/pci/devices/${{raw_bdf}}/numa_node" ]; then
                    node="$(cat "/sys/bus/pci/devices/${{raw_bdf}}/numa_node" 2>/dev/null || echo -1)"
                fi
                if [ -z "${{node}}" ] || [ "${{node}}" -lt 0 ] 2>/dev/null; then
                    node=0
                fi
                GPU_NUMA["${{gidx}}"]="${{node}}"
            done < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>/dev/null || true)

            # Probe numactl seccomp compatibility (--preferred is often blocked in Docker)
            NUMA_MODE="none"
            if command -v numactl >/dev/null 2>&1; then
                if numactl --cpunodebind=0 --preferred=0 true >/dev/null 2>&1; then
                    NUMA_MODE="preferred"
                elif numactl --cpunodebind=0 true >/dev/null 2>&1; then
                    NUMA_MODE="cpunodebind"
                fi
            fi

            # Helpers to compute disjoint physical CPU core slices per NUMA node
            expand_cpulist() {{
                local spec="$1"
                local part a b c
                local out=()
                local _parts=()
                IFS=',' read -r -a _parts <<< "${{spec}}"
                for part in ${{_parts[@]+"${{_parts[@]}}"}}; do
                    [ -z "${{part}}" ] && continue
                    case "${{part}}" in
                        *-*)
                            a="${{part%-*}}"
                            b="${{part#*-}}"
                            if [[ "${{a}}" =~ ^[0-9]+$ ]] && [[ "${{b}}" =~ ^[0-9]+$ ]]; then
                                for (( c=a; c<=b; c++ )); do
                                    out+=("${{c}}")
                                done
                            fi
                            ;;
                        *)
                            if [[ "${{part}}" =~ ^[0-9]+$ ]]; then
                                out+=("${{part}}")
                            fi
                            ;;
                    esac
                done
                if [ "${{#out[@]}}" -gt 0 ]; then
                    printf '%s\\n' "${{out[@]}}"
                fi
            }}

            compact_cpulist() {{
                local start="" prev="" cur
                local ranges=()
                for cur in "$@"; do
                    [ -z "${{cur}}" ] && continue
                    if [ -z "${{start}}" ]; then
                        start="${{cur}}"
                        prev="${{cur}}"
                    elif [ "${{cur}}" -eq $(( prev + 1 )) ]; then
                        prev="${{cur}}"
                    else
                        if [ "${{start}}" -eq "${{prev}}" ]; then
                            ranges+=("${{start}}")
                        else
                            ranges+=("${{start}}-${{prev}}")
                        fi
                        start="${{cur}}"
                        prev="${{cur}}"
                    fi
                done
                if [ -n "${{start}}" ]; then
                    if [ "${{start}}" -eq "${{prev}}" ]; then
                        ranges+=("${{start}}")
                    else
                        ranges+=("${{start}}-${{prev}}")
                    fi
                fi
                if [ "${{#ranges[@]}}" -gt 0 ]; then
                    local IFS=','
                    printf '%s' "${{ranges[*]}}"
                fi
            }}

            # Intersect with container allowed CPUs (/proc/self/status Cpus_allowed_list)
            declare -A ALLOWED_CPU
            HAS_ALLOWED_FILTER=0
            ALLOWED_SPEC="$(awk '/^Cpus_allowed_list:/ {{print $2}}' /proc/self/status 2>/dev/null || true)"
            if [ -n "${{ALLOWED_SPEC}}" ]; then
                while IFS= read -r _c; do
                    [ -n "${{_c}}" ] || continue
                    ALLOWED_CPU["${{_c}}"]=1
                    HAS_ALLOWED_FILTER=1
                done < <(expand_cpulist "${{ALLOWED_SPEC}}")
            fi

            # Collect one primary logical CPU per physical core per NUMA node (dedup SMT siblings)
            declare -A NODE_PHYS_CPUS
            declare -A SEEN_NODE_CORE
            if command -v lscpu >/dev/null 2>&1; then
                while IFS=',' read -r _cpu _core _node; do
                    [[ "${{_cpu}}" =~ ^[0-9]+$ ]] || continue
                    [[ "${{_core}}" =~ ^[0-9]+$ ]] || _core="${{_cpu}}"
                    [[ "${{_node}}" =~ ^[0-9]+$ ]] || _node=0
                    if [ "${{HAS_ALLOWED_FILTER}}" -eq 1 ] && [ -z "${{ALLOWED_CPU[${{_cpu}}]:-}}" ]; then
                        continue
                    fi
                    _nck="${{_node}}:${{_core}}"
                    if [ -z "${{SEEN_NODE_CORE[${{_nck}}]:-}}" ]; then
                        SEEN_NODE_CORE["${{_nck}}"]=1
                        NODE_PHYS_CPUS["${{_node}}"]="${{NODE_PHYS_CPUS[${{_node}}]:-}}${{NODE_PHYS_CPUS[${{_node}}]:+ }}${{_cpu}}"
                    fi
                done < <(lscpu -p=CPU,CORE,NODE 2>/dev/null | grep -v '^#' || true)
            fi

            # Fallback to /sys/devices/system/node/node${{NODE}}/cpulist if lscpu unavailable or empty
            for _node_dir in /sys/devices/system/node/node[0-9]*; do
                [ -r "${{_node_dir}}/cpulist" ] || continue
                _node="${{_node_dir##*/node}}"
                [[ "${{_node}}" =~ ^[0-9]+$ ]] || continue
                [ -n "${{NODE_PHYS_CPUS[${{_node}}]:-}}" ] && continue
                _raw_list="$(cat "${{_node_dir}}/cpulist" 2>/dev/null || true)"
                while IFS= read -r _cpu; do
                    [ -n "${{_cpu}}" ] || continue
                    if [ "${{HAS_ALLOWED_FILTER}}" -eq 1 ] && [ -z "${{ALLOWED_CPU[${{_cpu}}]:-}}" ]; then
                        continue
                    fi
                    _core="${{_cpu}}"
                    if [ -r "/sys/devices/system/cpu/cpu${{_cpu}}/topology/core_id" ]; then
                        _core="$(cat "/sys/devices/system/cpu/cpu${{_cpu}}/topology/core_id" 2>/dev/null || echo "${{_cpu}}")"
                    fi
                    _nck="${{_node}}:${{_core}}"
                    if [ -z "${{SEEN_NODE_CORE[${{_nck}}]:-}}" ]; then
                        SEEN_NODE_CORE["${{_nck}}"]=1
                        NODE_PHYS_CPUS["${{_node}}"]="${{NODE_PHYS_CPUS[${{_node}}]:-}}${{NODE_PHYS_CPUS[${{_node}}]:+ }}${{_cpu}}"
                    fi
                done < <(expand_cpulist "${{_raw_list}}")
            done

            # Assign disjoint physical core slice to each worker on its GPU's NUMA node
            declare -A NODE_WORKER_TOTAL
            declare -A WORKER_NODE_RANK
            declare -A WORKER_CPU_LIST
            for (( _g=0; _g<NUM_GPUS; _g++ )); do
                _node="${{GPU_NUMA[${{_g}}]:-0}}"
                if [ "${{WORKERS_PER_GPU}}" -eq 2 ]; then
                    for _slot in a b; do
                        _wk="${{_g}}${{_slot}}"
                        _rank="${{NODE_WORKER_TOTAL[${{_node}}]:-0}}"
                        WORKER_NODE_RANK["${{_wk}}"]="${{_rank}}"
                        NODE_WORKER_TOTAL["${{_node}}"]=$(( _rank + 1 ))
                    done
                else
                    _wk="${{_g}}"
                    _rank="${{NODE_WORKER_TOTAL[${{_node}}]:-0}}"
                    WORKER_NODE_RANK["${{_wk}}"]="${{_rank}}"
                    NODE_WORKER_TOTAL["${{_node}}"]=$(( _rank + 1 ))
                fi
            done

            for (( _g=0; _g<NUM_GPUS; _g++ )); do
                _node="${{GPU_NUMA[${{_g}}]:-0}}"
                _nworkers="${{NODE_WORKER_TOTAL[${{_node}}]:-1}}"
                _ncpus=()
                read -r -a _ncpus <<< "${{NODE_PHYS_CPUS[${{_node}}]:-}}"
                _total_cpus="${{#_ncpus[@]}}"
                if [ "${{_total_cpus}}" -ge "${{_nworkers}}" ] && [ "${{_nworkers}}" -gt 0 ]; then
                    _slice=$(( _total_cpus / _nworkers ))
                    if [ "${{WORKERS_PER_GPU}}" -eq 2 ]; then
                        _slots=(a b)
                    else
                        _slots=("")
                    fi
                    for _slot in "${{_slots[@]}}"; do
                        _wk="${{_g}}${{_slot}}"
                        _rank="${{WORKER_NODE_RANK[${{_wk}}]:-0}}"
                        _start=$(( _rank * _slice ))
                        _sub=("${{_ncpus[@]:${{_start}}:${{_slice}}}}")
                        WORKER_CPU_LIST["${{_wk}}"]="$(compact_cpulist "${{_sub[@]}}")"
                    done
                fi
            done

            # Start multi-GPU CUDA MPS daemon when running 2 workers/GPU (DP=16)
            # NEVER trust a stale /tmp/nvidia-mps/control socket alone after container stop/restart!
            mps_daemon_running() {{
                pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1 \\
                    || pgrep -f '(^|/)nvidia-cuda-mps-control([[:space:]]|$)' >/dev/null 2>&1
            }}

            start_cuda_mps() {{
                if [ "${{WORKERS_PER_GPU}}" -lt 2 ]; then
                    unset CUDA_MPS_PIPE_DIRECTORY
                    MPS_ACTIVE=0
                    return 0
                fi
                if ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
                    echo "[onstart] WARNING: nvidia-cuda-mps-control not found; continuing without CUDA MPS." >&2
                    unset CUDA_MPS_PIPE_DIRECTORY
                    MPS_ACTIVE=0
                    return 0
                fi
                if ! mps_daemon_running; then
                    # Remove stale MPS socket/pipe dirs preserved on container overlay across stop/restart
                    rm -rf "${{CUDA_MPS_PIPE_DIR}}" "${{CUDA_MPS_LOG_DIR}}"
                    mkdir -p "${{CUDA_MPS_PIPE_DIR}}" "${{CUDA_MPS_LOG_DIR}}"
                    if env -u CUDA_VISIBLE_DEVICES \\
                        CUDA_MPS_PIPE_DIRECTORY="${{CUDA_MPS_PIPE_DIR}}" \\
                        CUDA_MPS_LOG_DIRECTORY="${{CUDA_MPS_LOG_DIR}}" \\
                        nvidia-cuda-mps-control -d >/dev/null 2>&1; then
                        sleep 1
                    fi
                else
                    echo "[onstart] CUDA MPS control daemon already running (${{CUDA_MPS_PIPE_DIR}})."
                fi
                if mps_daemon_running; then
                    echo "[onstart] Multi-GPU CUDA MPS daemon active (${{CUDA_MPS_PIPE_DIR}})."
                    export CUDA_MPS_PIPE_DIRECTORY="${{CUDA_MPS_PIPE_DIR}}"
                    MPS_ACTIVE=1
                    return 0
                fi
                echo "[onstart] WARNING: Failed to start nvidia-cuda-mps-control (container lacks MPS permissions?); falling back to non-MPS." >&2
                unset CUDA_MPS_PIPE_DIRECTORY
                MPS_ACTIVE=0
                return 0
            }}

            port_is_healthy() {{
                local port="$1"
                local body=""
                body="$(curl -fsS --max-time 3 "http://127.0.0.1:${{port}}/health" 2>/dev/null)" || return 1
                if printf '%s' "${{body}}" | grep -q '"ready"[[:space:]]*:[[:space:]]*false'; then
                    return 1
                fi
                if printf '%s' "${{body}}" | grep -q '"ready"[[:space:]]*:[[:space:]]*true'; then
                    return 0
                fi
                if [ -n "${{body}}" ]; then
                    return 0
                fi
                curl -fsS --max-time 3 -H "Authorization: Bearer ${{API_KEY}}" "http://127.0.0.1:${{port}}/v1/models" >/dev/null 2>&1 && return 0
                return 1
            }}

            port_is_listening() {{
                local port="$1"
                if pgrep -f "giz.*--port[[:space:]]+${{port}}([[:space:]]|$)" 2>/dev/null | grep -vx "$$" | grep -q .; then
                    return 0
                fi
                if command -v ss >/dev/null 2>&1; then
                    ss -H -ltn "sport = :${{port}}" 2>/dev/null | grep -q . && return 0
                fi
                port_is_healthy "${{port}}"
            }}

            start_gpu_worker() {{
                local idx="$1"
                local slot="${{2:-}}"
                local wkey="${{idx}}${{slot}}"
                local port=$(( BASE_PORT + idx ))
                local reserve_bytes=0
                if [ "${{slot}}" = "a" ]; then
                    port=$(( BASE_PORT + idx ))
                    reserve_bytes="${{SLOT_A_RESERVE_BYTES}}"
                elif [ "${{slot}}" = "b" ]; then
                    port=$(( BASE_PORT + SLOT_B_OFFSET + idx ))
                    reserve_bytes="${{SLOT_B_RESERVE_BYTES}}"
                fi

                local gpu_cache="${{CACHE_ROOT}}/gpu${{wkey}}"
                local log_file="${{LOG_DIR}}/gpu${{wkey}}.log"
                local pid_file="/var/run/giz-gpu${{wkey}}.pid"
                local node="${{GPU_NUMA[${{idx}}]:-0}}"
                local cpu_list="${{WORKER_CPU_LIST[${{wkey}}]:-}}"

                mkdir -p "${{gpu_cache}}"
                ln -sfn "${{CACHE_ROOT}}/weights" "${{gpu_cache}}/weights"
                ln -sfn "${{CACHE_ROOT}}/tune" "${{gpu_cache}}/tune"

                # Verify PID file against /proc/<pid>/cmdline (prevents stale PID reuse across container restarts)
                if [ -f "${{pid_file}}" ]; then
                    local old_pid
                    old_pid="$(tr -dc '0-9' < "${{pid_file}}" 2>/dev/null || true)"
                    if [ -n "${{old_pid}}" ] && [ "${{old_pid}}" != "$$" ] && [ -r "/proc/${{old_pid}}/cmdline" ] \\
                        && tr '\\0' ' ' < "/proc/${{old_pid}}/cmdline" 2>/dev/null | grep -qE "giz.*--port[[:space:]]+${{port}}([[:space:]]|$)"; then
                        echo "[onstart] GPU ${{wkey}} (:${{port}}) already running (verified pid=${{old_pid}}); skipping."
                        return 0
                    else
                        echo "[onstart] Removing stale PID file ${{pid_file}} (pid=${{old_pid:-empty}} is dead or does not match giz --port ${{port}})."
                        rm -f "${{pid_file}}"
                    fi
                fi

                # Fallback pgrep guard so a live worker on this exact port is never double-launched even if PID file is missing
                local existing_pid
                existing_pid="$(pgrep -f "giz.*--port[[:space:]]+${{port}}([[:space:]]|$)" 2>/dev/null | grep -vx "$$" | head -n 1 || true)"
                if [ -n "${{existing_pid}}" ]; then
                    printf '%s\\n' "${{existing_pid}}" > "${{pid_file}}"
                    echo "[onstart] GPU ${{wkey}} (:${{port}}) already running (pgrep pid=${{existing_pid}}); skipping."
                    return 0
                fi

                if port_is_listening "${{port}}"; then
                    echo "[onstart] GPU ${{wkey}} (:${{port}}) already running; skipping."
                    return 0
                fi

                # CRITICAL ORDERING: ALWAYS place taskset AFTER numactl so numactl never overwrites taskset's CPU mask!
                local pin_cmd=()
                if [ "${{NUMA_MODE}}" = "preferred" ] && numactl "--cpunodebind=${{node}}" "--preferred=${{node}}" true >/dev/null 2>&1; then
                    pin_cmd=(numactl "--cpunodebind=${{node}}" "--preferred=${{node}}")
                elif [ "${{NUMA_MODE}}" != "none" ] && numactl "--cpunodebind=${{node}}" true >/dev/null 2>&1; then
                    pin_cmd=(numactl "--cpunodebind=${{node}}")
                fi
                if [ -n "${{cpu_list}}" ] && command -v taskset >/dev/null 2>&1; then
                    if ${{pin_cmd[@]+"${{pin_cmd[@]}}"}} taskset -c "${{cpu_list}}" true >/dev/null 2>&1; then
                        pin_cmd+=(taskset -c "${{cpu_list}}")
                    else
                        echo "[onstart] WARNING: taskset -c ${{cpu_list}} unavailable for GPU ${{wkey}}; falling back to numactl alone." >&2
                        cpu_list=""
                    fi
                fi

                local serve_args=(
                    --host 127.0.0.1
                    --port "${{port}}"
                )
                if [ "${{reserve_bytes}}" -gt 0 ]; then
                    serve_args+=(--reserve "${{reserve_bytes}}")
                fi
                serve_args+=(
                    --slots "${{SLOTS}}"
                    --queue "${{QUEUE}}"
                    --kv "${{KV}}"
                    --rows "${{ROWS}}"
                )
                if [ -n "${{FUSE}}" ] && [ "${{FUSE}}" != "none" ]; then
                    serve_args+=(--fuse "${{FUSE}}")
                fi
                if [ "${{DRAFTS}}" -gt 0 ]; then
                    serve_args+=(--drafts "${{DRAFTS}}")
                fi
                serve_args+=(
                    --context "${{CONTEXT}}"
                    "${{MODEL_ALIAS}}=${{MODEL_DIR}}"
                )

                echo "[onstart] Starting GPU ${{wkey}} on 127.0.0.1:${{port}} (NUMA=${{node}} cpus=${{cpu_list:-numa-only}} mps=${{MPS_ACTIVE}} reserve=${{reserve_bytes}} GIZLANG_AI_GB=${{CACHE_GB}} slots=${{SLOTS}} queue=${{QUEUE}} kv=${{KV}} rows=${{ROWS}} fuse=${{FUSE}} drafts=${{DRAFTS}})..."
                HOME="${{HOME}}" \\
                GIZ_YES=1 \\
                CUDA_VISIBLE_DEVICES="${{idx}}" \\
                GIZ_AI_API_KEY="${{API_KEY}}" \\
                GIZLANG_MODELS="${{MODELS_ROOT}}" \\
                GIZLANG_CACHE="${{gpu_cache}}" \\
                GIZLANG_AI_GB="${{CACHE_GB}}" \\
                nohup ${{pin_cmd[@]+"${{pin_cmd[@]}}"}} "${{GIZ_BIN}}" ai serve \\
                    "${{serve_args[@]}}" \\
                    </dev/null >>"${{log_file}}" 2>&1 &
                printf '%s\\n' "$!" > "${{pid_file}}"
            }}

            wait_for_port() {{
                local port="$1"
                local deadline=$(( $(date +%s) + 240 ))
                while [ "$(date +%s)" -lt "${{deadline}}" ]; do
                    if port_is_healthy "${{port}}"; then
                        return 0
                    fi
                    sleep 2
                done
                return 1
            }}

            # Poll a stage's ports in parallel using explicit PID tracking (NEVER bare `wait`!)
            STAGE_READY_PORTS=()
            STAGE_FAILED_PORTS=()
            wait_ports_stage() {{
                local status_dir
                status_dir="$(mktemp -d /tmp/onstart_wait.XXXXXX)"
                local wait_pids=()
                local port
                for port in "$@"; do
                    (
                        if wait_for_port "${{port}}"; then
                            printf '1\\n' > "${{status_dir}}/${{port}}"
                        else
                            printf '0\\n' > "${{status_dir}}/${{port}}"
                        fi
                    ) &
                    wait_pids+=($!)
                done
                if [ "${{#wait_pids[@]}}" -gt 0 ]; then
                    wait "${{wait_pids[@]}}" || true
                fi
                STAGE_READY_PORTS=()
                STAGE_FAILED_PORTS=()
                for port in "$@"; do
                    if [ "$(cat "${{status_dir}}/${{port}}" 2>/dev/null || echo 0)" = "1" ]; then
                        STAGE_READY_PORTS+=("${{port}}")
                    else
                        STAGE_FAILED_PORTS+=("${{port}}")
                    fi
                done
                rm -rf "${{status_dir}}"
            }}

            # Always launch run_frpc.sh detached in a subshell (setsid) so it is NEVER a child job of onstart.sh
            start_frpc_detached() {{
                if [ -x /opt/frp/run_frpc.sh ] && [ -f /opt/frp/frpc.toml ]; then
                    if command -v setsid >/dev/null 2>&1; then
                        (setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)
                    else
                        (nohup /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)
                    fi
                fi
            }}

            # Ensure sshd is alive for FRP SSH tunnel recovery
            if ! pgrep -x sshd >/dev/null 2>&1; then
                (service ssh start || /usr/sbin/sshd) >/dev/null 2>&1 || true
            fi

            # Start flock-guarded FRP client supervisor detached early so tunnels register immediately
            start_frpc_detached

            # Start CUDA MPS daemon before workers when running 2 workers/GPU (DP=16)
            start_cuda_mps

            # Sync any pre-existing tune files into persistent disk dir before checking HAS_TUNE
            persist_tune_files

            HAS_TUNE=0
            if compgen -G "${{PERSISTENT_TUNE_DIR}}/*.tune" >/dev/null 2>&1 \\
               || compgen -G "${{MODEL_DIR}}/tune/*.tune" >/dev/null 2>&1 \\
               || compgen -G "${{CACHE_ROOT}}/tune/*.tune" >/dev/null 2>&1; then
                HAS_TUNE=1
            fi

            if [ "${{WORKERS_PER_GPU}}" -eq 2 ]; then
                # TWO-STAGE ORDERED BOOT (DP=16): ALL Slot a (--reserve 51539607552) ready:true BEFORE ANY Slot b (--reserve 1073741824)
                echo "[onstart] Stage 1/2: Booting Slot a workers (0a..$(( NUM_GPUS - 1 ))a, --reserve ${{SLOT_A_RESERVE_BYTES}})..."
                start_gpu_worker 0 a
                if [ "${{HAS_TUNE}}" -eq 0 ]; then
                    echo "[onstart] Waiting for GPU 0a warmup so kernel tune cache is created and persisted to ${{PERSISTENT_TUNE_DIR}}..."
                    wait_for_port "${{BASE_PORT}}" || echo "[onstart] WARNING: GPU 0a health wait timed out; continuing." >&2
                    persist_tune_files
                fi

                SLOT_A_PORTS=("${{BASE_PORT}}")
                for (( i=1; i<NUM_GPUS; i++ )); do
                    start_gpu_worker "${{i}}" a
                    SLOT_A_PORTS+=("$(( BASE_PORT + i ))")
                done

                wait_ports_stage "${{SLOT_A_PORTS[@]}}"
                declare -A SLOT_A_READY
                for (( i=0; i<NUM_GPUS; i++ )); do
                    SLOT_A_READY["${{i}}"]=0
                done
                for p in ${{STAGE_READY_PORTS[@]+"${{STAGE_READY_PORTS[@]}}"}}; do
                    SLOT_A_READY["$(( p - BASE_PORT ))"]=1
                done
                for p in ${{STAGE_FAILED_PORTS[@]+"${{STAGE_FAILED_PORTS[@]}}"}}; do
                    echo "[onstart] WARNING: GPU $(( p - BASE_PORT ))a (:${{p}}) did not pass /health ready:true within timeout" >&2
                done
                HEALTHY_A="${{#STAGE_READY_PORTS[@]}}"
                persist_tune_files
                echo "[onstart] Stage 1/2 complete: Slot a healthy ${{HEALTHY_A}}/${{NUM_GPUS}}."

                echo "[onstart] Stage 2/2: Booting Slot b workers (0b..$(( NUM_GPUS - 1 ))b, --reserve ${{SLOT_B_RESERVE_BYTES}})..."
                SLOT_B_PORTS=()
                for (( i=0; i<NUM_GPUS; i++ )); do
                    if [ "${{SLOT_A_READY[${{i}}]:-0}}" -eq 1 ]; then
                        start_gpu_worker "${{i}}" b
                        SLOT_B_PORTS+=("$(( BASE_PORT + SLOT_B_OFFSET + i ))")
                    else
                        echo "[onstart] WARNING: Skipping GPU ${{i}}b because GPU ${{i}}a is not ready (preventing VRAM race)." >&2
                    fi
                done

                HEALTHY_B=0
                if [ "${{#SLOT_B_PORTS[@]}}" -gt 0 ]; then
                    wait_ports_stage "${{SLOT_B_PORTS[@]}}"
                    HEALTHY_B="${{#STAGE_READY_PORTS[@]}}"
                    for p in ${{STAGE_FAILED_PORTS[@]+"${{STAGE_FAILED_PORTS[@]}}"}}; do
                        echo "[onstart] WARNING: GPU $(( p - BASE_PORT - SLOT_B_OFFSET ))b (:${{p}}) did not pass /health ready:true within timeout" >&2
                    done
                fi
                persist_tune_files
                HEALTHY=$(( HEALTHY_A + HEALTHY_B ))
                echo "[onstart] Gizlang workers healthy: ${{HEALTHY}}/${{TOTAL_WORKERS}} (Slot a: ${{HEALTHY_A}}/${{NUM_GPUS}}, Slot b: ${{HEALTHY_B}}/${{NUM_GPUS}})"
            else
                # SINGLE-WORKER PER GPU BOOT (DP=8)
                start_gpu_worker 0 ""
                if [ "${{HAS_TUNE}}" -eq 0 ]; then
                    echo "[onstart] Waiting for GPU 0 warmup so kernel tune cache is created and persisted to ${{PERSISTENT_TUNE_DIR}}..."
                    wait_for_port "${{BASE_PORT}}" || echo "[onstart] WARNING: GPU 0 health wait timed out; continuing." >&2
                    persist_tune_files
                fi

                ALL_PORTS=("${{BASE_PORT}}")
                for (( i=1; i<NUM_GPUS; i++ )); do
                    start_gpu_worker "${{i}}" ""
                    ALL_PORTS+=("$(( BASE_PORT + i ))")
                done

                wait_ports_stage "${{ALL_PORTS[@]}}"
                HEALTHY="${{#STAGE_READY_PORTS[@]}}"
                for p in ${{STAGE_FAILED_PORTS[@]+"${{STAGE_FAILED_PORTS[@]}}"}}; do
                    echo "[onstart] WARNING: GPU $(( p - BASE_PORT )) (:${{p}}) did not pass /health ready:true within timeout" >&2
                done
                persist_tune_files
                echo "[onstart] Gizlang workers healthy: ${{HEALTHY}}/${{NUM_GPUS}}"
            fi

            # Ensure flock-guarded FRP client supervisor is running detached (idempotent no-op if already running)
            start_frpc_detached
            """
        ).replace("\r\n", "\n")
    )


def compute_bidder_bounds(
    min_bid: float | None,
    dph_base: float | None,
    max_price: float,
    max_price_explicit: bool,
) -> dict[str, float]:
    """
    Compute safe vast_dynamic_bidder guardrails relative to host `min_bid`.

    Guarantees:
      - `idle_bid <= active_bid <= peak_bid <= max_bid`
      - `idle_bid >= floor + 0.05` (when within cap) so preemption risk stays minimal
      - Automatically scales `max_bid` above `floor` for higher-tier GPUs (e.g.,
        8x RTX PRO 6000 WS) when `--max-price` was left at its RTX 5090 default.
    """
    floor = 0.0
    if min_bid is not None and min_bid > 0:
        floor = float(min_bid)
    elif dph_base is not None and dph_base > 0:
        floor = float(dph_base)
    else:
        floor = max(0.50, round(max_price * 0.75, 2))

    cap = round(max_price, 2)
    if not max_price_explicit and cap < round(floor + 0.35, 2):
        cap = round(max(floor * 1.25, floor + 0.70), 2)
    elif cap < round(floor + 0.05, 2):
        cap = round(floor + 0.15, 2)

    idle = round(min(cap, max(floor + 0.11, floor * 1.04)), 2)
    active = round(min(cap, max(idle + 0.10, floor + 0.23)), 2)
    peak = round(min(cap, max(active + 0.15, floor + 0.43)), 2)

    # Guarantee monotonic ordering inside cap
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


def build_recovery_ssh_cmd(
    ssh_remote_port: int,
    direct_host: str | None,
    direct_port: int | None,
    proxy_host: str | None,
    proxy_port: int | None,
    vps_pod_key_path: str = DEFAULT_VPS_POD_SSH_KEY,
) -> str:
    """Build dual-path SSH recovery command (FRP SSH tunnel first, direct/proxy fallback)."""
    base_opts = (
        f"ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=no "
        f"-i {vps_pod_key_path}"
    )
    tunnel_cmd = f"{base_opts} -p {ssh_remote_port} root@127.0.0.1 'bash /root/onstart.sh'"

    fallback_target: tuple[str, int] | None = None
    if direct_host and direct_port:
        fallback_target = (direct_host, int(direct_port))
    elif proxy_host and proxy_port:
        fallback_target = (proxy_host, int(proxy_port))

    if fallback_target is None:
        return tunnel_cmd

    fb_host, fb_port = fallback_target
    fallback_cmd = f"{base_opts} -p {fb_port} root@{fb_host} 'bash /root/onstart.sh'"
    return f"({tunnel_cmd}) || ({fallback_cmd})"


def detect_vps_ssh_key_from_unit(existing_unit: str | None) -> str:
    """Extract existing `-i <key_path>` from current bidder systemd unit if present."""
    if not existing_unit:
        return DEFAULT_VPS_POD_SSH_KEY
    m = re.search(r"-i\s+(/[^\s\"']+)", existing_unit)
    if m:
        return m.group(1)
    return DEFAULT_VPS_POD_SSH_KEY


def patch_bidder_unit_content(
    existing_unit: str | None,
    *,
    instance_id: int,
    remote_gpu_ports: Sequence[int],
    bounds: Mapping[str, float],
    recovery_ssh_cmd: str,
    state_file: str = DEFAULT_VPS_BIDDER_STATE,
) -> str:
    """Generate clean, updated `vast-dynamic-bidder-pod4.service` systemd unit file."""
    urls_csv = ",".join(f"http://127.0.0.1:{p}" for p in remote_gpu_ports)

    # Preserve non-ExecStart fields from existing unit where available
    working_dir = "/opt/vast-bidder"
    env_file = "/opt/vast-bidder/.env"
    if existing_unit:
        m_wd = re.search(r"^WorkingDirectory=(.+)$", existing_unit, flags=re.M)
        if m_wd:
            working_dir = m_wd.group(1).strip()
        m_ef = re.search(r"^EnvironmentFile=(.+)$", existing_unit, flags=re.M)
        if m_ef:
            env_file = m_ef.group(1).strip()

    escaped_recovery = recovery_ssh_cmd.replace('"', '\\"')
    exec_start = (
        f"/usr/bin/python3 /opt/vast-bidder/vast_dynamic_bidder.py "
        f"--instance-id {instance_id} "
        f"--sglang-urls {urls_csv} "
        f"--sglang-health-urls {urls_csv} "
        f"--sglang-api-key-file {DEFAULT_VPS_API_KEY_PATH} "
        f"--sglang-timeout 5.0 "
        f"--sglang-health-timeout 15.0 "
        f"--recovery-fail-threshold 3 "
        f"--newapi-db {DEFAULT_VPS_NEWAPI_DB} "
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

    return (
        textwrap.dedent(
            f"""\
            [Unit]
            Description=Vast.ai Dynamic Interruptible Bidder & Auto-Recovery (Pod #{instance_id})
            After=network-online.target frps.service new-api.service
            Wants=network-online.target

            [Service]
            Type=simple
            WorkingDirectory={working_dir}
            EnvironmentFile={env_file}
            ExecStart={exec_start}
            Restart=always
            RestartSec=10

            [Install]
            WantedBy=multi-user.target
            """
        ).replace("\r\n", "\n")
    )


def build_backup_channel_upsert_script(
    remote_port: int,
    channel_name: str = DEFAULT_BACKUP_CHANNEL_NAME,
    db_path: str = DEFAULT_VPS_NEWAPI_DB,
    api_key_file: str = DEFAULT_VPS_API_KEY_PATH,
) -> str:
    """
    Build a self-contained Python 3 script to run on VPS for `--role backup`.

    - Creates a WAL-safe online backup via `sqlite3.Connection.backup()` (`chmod 600`).
    - Upserts ONLY the backup channel (`priority=15`, `type=63`, `status=1`,
      `base_url='http://127.0.0.1:<remote_port>'`) using template column values
      copied from existing active channel `#4` (or `#2`) so schema constraints match.
    - Syncs `abilities` ONLY for that backup channel's `id`.
    - NEVER touches primary channels `#1`, `#2`, `#3`, `#4`, or `vast-dynamic-bidder-pod4`.
    """
    base_url = f"http://127.0.0.1:{remote_port}"
    return textwrap.dedent(
        f"""\
        import datetime as dt
        import json
        import os
        import sqlite3
        import time

        DB_PATH = {db_path!r}
        API_KEY_FILE = {api_key_file!r}
        CHANNEL_NAME = {channel_name!r}
        BASE_URL = {base_url!r}
        MODELS_CSV = {DEFAULT_CHANNEL_MODELS!r}
        MODEL_MAPPING = {DEFAULT_MODEL_MAPPING_JSON!r}
        TEST_MODEL = {DEFAULT_MODEL_REPO!r}
        BACKUP_PRIORITY = 15
        BACKUP_TYPE = 63

        with open(API_KEY_FILE, "r", encoding="utf-8") as fh:
            api_key = fh.read().strip()
        if not api_key:
            raise SystemExit("ERROR: Empty Gizlang API key file on VPS")

        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bak_path = f"{{DB_PATH}}.bak.backup_upsert.{{ts}}"

        src = sqlite3.connect(DB_PATH, timeout=30.0)
        dst = sqlite3.connect(bak_path)
        try:
            src.backup(dst)
        finally:
            dst.close()
        os.chmod(bak_path, 0o600)

        src.row_factory = sqlite3.Row
        cur = src.cursor()
        cur.execute("PRAGMA busy_timeout = 15000")
        cur.execute("BEGIN IMMEDIATE")

        try:
            chan_cols_info = cur.execute("PRAGMA table_info(channels)").fetchall()
            chan_cols = [r["name"] for r in chan_cols_info]

            # Read template from channel #4 (or #2, or any type=63 channel) for non-null defaults
            tpl = cur.execute(
                "SELECT * FROM channels WHERE id IN (4, 2) ORDER BY CASE WHEN id=4 THEN 0 ELSE 1 END LIMIT 1"
            ).fetchone()
            if tpl is None:
                tpl = cur.execute("SELECT * FROM channels ORDER BY id DESC LIMIT 1").fetchone()

            existing = cur.execute(
                "SELECT * FROM channels WHERE name = ? ORDER BY id ASC LIMIT 1",
                (CHANNEL_NAME,),
            ).fetchone()

            now_ts = int(time.time())
            group_str = (tpl["group"] if (tpl is not None and "group" in chan_cols and tpl["group"]) else "default")

            updates = {{
                "type": BACKUP_TYPE,
                "key": api_key,
                "status": 1,
                "name": CHANNEL_NAME,
                "weight": 1,
                "base_url": BASE_URL,
                "models": MODELS_CSV,
                "group": group_str,
                "model_mapping": MODEL_MAPPING,
                "priority": BACKUP_PRIORITY,
                "test_model": TEST_MODEL,
            }}

            if existing is not None:
                channel_id = int(existing["id"])
                set_cols = [c for c in updates.keys() if c in chan_cols]
                sql = "UPDATE channels SET " + ", ".join(f'"{{c}}" = ?' for c in set_cols) + " WHERE id = ?"
                cur.execute(sql, [updates[c] for c in set_cols] + [channel_id])
                action = "UPDATED"
            else:
                row_data = {{}}
                for col_info in chan_cols_info:
                    cname = col_info["name"]
                    if cname == "id":
                        continue
                    if cname in updates:
                        row_data[cname] = updates[cname]
                    elif cname == "created_time":
                        row_data[cname] = now_ts
                    elif cname in ("used_quota", "response_time", "test_time", "balance", "balance_updated_time", "auto_ban"):
                        row_data[cname] = 0
                    elif tpl is not None and cname in tpl.keys():
                        val = tpl[cname]
                        row_data[cname] = val
                    elif col_info["dflt_value"] is not None:
                        continue
                    elif col_info["notnull"]:
                        ctype = (col_info["type"] or "").upper()
                        row_data[cname] = 0 if ("INT" in ctype or "REAL" in ctype) else ""

                ins_cols = list(row_data.keys())
                placeholders = ", ".join("?" for _ in ins_cols)
                col_list = ", ".join(f'"{{c}}"' for c in ins_cols)
                cur.execute(f"INSERT INTO channels ({{col_list}}) VALUES ({{placeholders}})", [row_data[c] for c in ins_cols])
                channel_id = int(cur.lastrowid)
                action = "INSERTED"

            # Sync abilities table ONLY for this backup channel
            ab_cols_info = cur.execute("PRAGMA table_info(abilities)").fetchall()
            ab_cols = [r["name"] for r in ab_cols_info]
            cur.execute("DELETE FROM abilities WHERE channel_id = ?", (channel_id,))

            groups = [g.strip() for g in str(group_str).split(",") if g.strip()] or ["default"]
            models = [m.strip() for m in MODELS_CSV.split(",") if m.strip()]

            for grp in groups:
                for mdl in models:
                    ab_row = {{
                        "group": grp,
                        "model": mdl,
                        "channel_id": channel_id,
                        "enabled": 1,
                        "priority": BACKUP_PRIORITY,
                        "weight": 1,
                        "tag": (existing["tag"] if existing is not None and "tag" in chan_cols else "") or "",
                    }}
                    use_cols = [c for c in ab_row.keys() if c in ab_cols]
                    ph = ", ".join("?" for _ in use_cols)
                    cl = ", ".join(f'"{{c}}"' for c in use_cols)
                    cur.execute(f"INSERT INTO abilities ({{cl}}) VALUES ({{ph}})", [ab_row[c] for c in use_cols])

            src.commit()
            print(json.dumps({{
                "action": action,
                "channel_id": channel_id,
                "name": CHANNEL_NAME,
                "type": BACKUP_TYPE,
                "priority": BACKUP_PRIORITY,
                "base_url": BASE_URL,
                "backup_db": bak_path,
                "abilities_count": len(groups) * len(models),
            }}))
        except Exception:
            src.rollback()
            raise
        finally:
            src.close()
        """
    ).replace("\r\n", "\n")


def patch_sticky_proxy_unit_content(
    existing_unit: str | None,
    *,
    remote_gpu_ports: Sequence[int],
    overload_delta: int = DEFAULT_OVERLOAD_DELTA,
    api_key_file: str = DEFAULT_VPS_API_KEY_PATH,
) -> str:
    """
    Generate or patch `/etc/systemd/system/sglang-sticky-proxy.service` to wire
    all `remote_gpu_ports` (e.g. 16 backends `30031..30038` + `30051..30058` for
    DP=16, or 8 backends for DP=8) with `--overload-delta <overload_delta>`.
    """
    if not remote_gpu_ports:
        raise ValueError("remote_gpu_ports must be non-empty")
    urls_csv = ",".join(f"http://127.0.0.1:{int(p)}" for p in remote_gpu_ports)

    if existing_unit and "ExecStart=" in existing_unit:
        # Collapse any systemd backslash-newline continuations cleanly
        normalized = existing_unit.replace("\r\n", "\n")
        normalized = re.sub(r"\\\n[ \t]*", " ", normalized)
        out_lines: list[str] = []
        patched = False
        for line in normalized.splitlines():
            if line.startswith("ExecStart=") and not patched:
                raw_cmd = line[len("ExecStart=") :].strip()
                tokens = shlex.split(raw_cmd)
                new_tokens: list[str] = []
                saw_backends = False
                saw_overload = False
                i = 0
                while i < len(tokens):
                    tok = tokens[i]
                    if tok == "--backends":
                        new_tokens.extend(["--backends", urls_csv])
                        saw_backends = True
                        i += 2 if (i + 1 < len(tokens)) else 1
                    elif tok.startswith("--backends="):
                        new_tokens.extend(["--backends", urls_csv])
                        saw_backends = True
                        i += 1
                    elif tok == "--overload-delta":
                        new_tokens.extend(["--overload-delta", str(overload_delta)])
                        saw_overload = True
                        i += 2 if (i + 1 < len(tokens)) else 1
                    elif tok.startswith("--overload-delta="):
                        new_tokens.extend(["--overload-delta", str(overload_delta)])
                        saw_overload = True
                        i += 1
                    else:
                        new_tokens.append(tok)
                        i += 1
                if not saw_backends:
                    new_tokens.extend(["--backends", urls_csv])
                if not saw_overload:
                    new_tokens.extend(["--overload-delta", str(overload_delta)])
                out_lines.append("ExecStart=" + " ".join(shlex.quote(t) for t in new_tokens))
                patched = True
            else:
                out_lines.append(line)
        if patched:
            return "\n".join(out_lines).rstrip() + "\n"

    exec_start = (
        f"/usr/bin/python3 /opt/sglang/sglang_sticky_proxy.py "
        f"--host 127.0.0.1 "
        f"--port 30000 "
        f"--backends {urls_csv} "
        f"--api-key-file {api_key_file} "
        f"--overload-delta {overload_delta}"
    )
    return (
        textwrap.dedent(
            f"""\
            [Unit]
            Description=Gizlang Sticky Prefix-Cache Affinity Reverse Proxy (DP={len(remote_gpu_ports)})
            After=network-online.target frps.service
            Wants=network-online.target

            [Service]
            Type=simple
            WorkingDirectory=/opt/sglang
            ExecStart={exec_start}
            Restart=always
            RestartSec=2

            [Install]
            WantedBy=multi-user.target
            """
        ).replace("\r\n", "\n")
    )


def build_disable_legacy_bypass_channels_script(
    *,
    db_path: str = DEFAULT_VPS_NEWAPI_DB,
    legacy_channel_ids: Sequence[int] = LEGACY_BYPASS_CHANNEL_IDS,
    proxy_channel_id: int = STICKY_PROXY_CHANNEL_ID,
) -> str:
    """
    Build a self-contained Python 3 script to run on VPS that:
      - Creates a WAL-safe online SQLite backup (`chmod 600`).
      - Disables legacy direct-GPU bypass Channels `#2`/`#3`
        (`channels.status = 2`, `abilities.enabled = 0`) so they never bypass
        `sglang-sticky-proxy` (`:30000`) or hammer GPU 0/1.
      - Ensures sticky-proxy Channel `#4` (`127.0.0.1:30000`) remains active.
    """
    legacy_ids_list = [int(cid) for cid in legacy_channel_ids]
    return textwrap.dedent(
        f"""\
        import datetime as dt
        import json
        import os
        import sqlite3

        DB_PATH = {db_path!r}
        LEGACY_IDS = {legacy_ids_list!r}
        PROXY_CHANNEL_ID = {int(proxy_channel_id)!r}

        if not os.path.isfile(DB_PATH):
            print(json.dumps({{"skipped": "db_missing", "db_path": DB_PATH}}))
            raise SystemExit(0)

        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bak_path = f"{{DB_PATH}}.bak.disable_legacy.{{ts}}"

        src = sqlite3.connect(DB_PATH, timeout=30.0)
        dst = sqlite3.connect(bak_path)
        try:
            src.backup(dst)
        finally:
            dst.close()
        os.chmod(bak_path, 0o600)

        cur = src.cursor()
        cur.execute("PRAGMA busy_timeout = 15000")
        cur.execute("BEGIN IMMEDIATE")
        try:
            disabled_channels = 0
            disabled_abilities = 0
            for cid in LEGACY_IDS:
                cur.execute("UPDATE channels SET status = 2 WHERE id = ?", (cid,))
                disabled_channels += cur.rowcount
                cur.execute("UPDATE abilities SET enabled = 0 WHERE channel_id = ?", (cid,))
                disabled_abilities += cur.rowcount

            proxy_row = cur.execute(
                "SELECT id, base_url, status FROM channels WHERE id = ?",
                (PROXY_CHANNEL_ID,),
            ).fetchone()
            proxy_enabled = False
            if proxy_row is not None and "127.0.0.1:30000" in str(proxy_row[1] or ""):
                cur.execute("UPDATE channels SET status = 1 WHERE id = ?", (PROXY_CHANNEL_ID,))
                cur.execute("UPDATE abilities SET enabled = 1 WHERE channel_id = ?", (PROXY_CHANNEL_ID,))
                proxy_enabled = True

            src.commit()
            print(json.dumps({{
                "disabled_legacy_ids": LEGACY_IDS,
                "disabled_channel_rows": disabled_channels,
                "disabled_ability_rows": disabled_abilities,
                "proxy_channel_id": PROXY_CHANNEL_ID,
                "proxy_channel_enabled": proxy_enabled,
                "backup_db": bak_path,
            }}))
        except Exception:
            src.rollback()
            raise
        finally:
            src.close()
        """
    ).replace("\r\n", "\n")


def format_dry_run_plan(cfg: DeployConfig, warnings: Sequence[str]) -> str:
    """Format a complete, offline-safe dry-run plan with zero secrets."""
    remote_ports_csv = ",".join(str(p) for p in cfg.remote_gpu_ports)
    local_ports_range = format_port_ranges(cfg.local_gpu_ports)
    remote_ports_range = format_port_ranges(cfg.remote_gpu_ports)

    sample_frpc = generate_frpc_toml(
        vps_host=cfg.vps_host or "<VPS_HOST>",
        frp_server_port=cfg.frp_server_port,
        frp_token="<FETCHED_IN_MEMORY_FROM_VPS_/opt/frp/token.txt>",
        cfg=cfg,
    )

    fuse_cli = f" --fuse {cfg.fuse}" if cfg.fuse and cfg.fuse != "none" else ""
    drafts_cli = f" --drafts {cfg.drafts}" if cfg.drafts > 0 else ""
    reserve_cli = (
        f" (Slot a --reserve {DEFAULT_DP16_SLOT_A_RESERVE_BYTES}, "
        f"Slot b --reserve {DEFAULT_DP16_SLOT_B_RESERVE_BYTES}, CUDA MPS)"
        if cfg.workers_per_gpu >= 2
        else ""
    )
    blocked_sorted = sorted(set(BLOCKED_MACHINE_IDS) | set(cfg.blocked_machine_ids))
    workers_mode_desc = (
        f"{cfg.workers_per_gpu} worker(s)/GPU -> DP={cfg.total_workers}"
        + (
            f" (auto: live preflight VRAM >= {DEFAULT_VRAM_DP16_THRESHOLD_MIB} MiB selects DP={cfg.gpus * 2} + MPS + --kv 8 --slots {DEFAULT_SLOTS_DP16} --queue {DEFAULT_QUEUE_DP16} poolCount={DEFAULT_DP16_POOL_COUNT}; <{DEFAULT_VRAM_DP16_THRESHOLD_MIB} MiB selects DP={cfg.gpus} + --kv nv4 --slots {DEFAULT_SLOTS_DP8} --queue {DEFAULT_QUEUE_DP8} poolCount={DEFAULT_PRIMARY_POOL_COUNT})"
            if cfg.workers_per_gpu_spec == "auto"
            else " (explicit)"
        )
    )
    cache_desc = (
        f"GIZLANG_AI_GB={cfg.cache_gb_per_gpu} explicit (capped safely on pod)"
        if cfg.cache_gb_explicit
        else f"Dynamic ((SHM_GB * {DEFAULT_CACHE_SHM_PERCENT}) / 100) / {cfg.total_workers}, clamped {DEFAULT_CACHE_GB_MIN}..{DEFAULT_CACHE_GB_MAX} GiB"
    )
    proxy_total = len(cfg.all_proxy_names)

    if cfg.stop_after_stage:
        cutover_desc = "SKIPPED + STOP POD AS WARM BACKUP (--stop-after-stage)"
    elif cfg.skip_cutover:
        cutover_desc = "SKIPPED (--skip-cutover)"
    elif cfg.role == "primary":
        if cfg.workers_per_gpu >= 2:
            cutover_desc = (
                f"Patch sglang-sticky-proxy.service ({cfg.total_workers} backends: {remote_ports_range}, "
                f"--overload-delta {cfg.overload_delta}) + disable legacy bypass Channels #2/#3 + "
                f"update vast-dynamic-bidder-pod4.service"
            )
        else:
            cutover_desc = (
                f"cutover_gizlang_dp8.sh --ports {remote_ports_csv} + enforce --overload-delta {cfg.overload_delta} "
                f"& disable legacy bypass Channels #2/#3 + update vast-dynamic-bidder-pod4.service"
            )
    else:
        cutover_desc = (
            f"Upsert new-api backup channel {DEFAULT_BACKUP_CHANNEL_NAME} "
            f"(priority=15, type=63, http://127.0.0.1:{cfg.base_remote_port}) ONLY"
        )

    lines: list[str] = [
        "=" * 72,
        "DRY-RUN EXECUTION PLAN (100% OFFLINE — ZERO API / SSH / REMOTE CALLS)",
        "=" * 72,
        f"Mode              : {cfg.mode}",
        f"Target            : {'Instance #' + str(cfg.instance_id) if cfg.mode == 'instance' else 'Auto-rent cheapest verified ' + cfg.gpu_name}",
        f"Role              : {cfg.role}",
        f"GPUs / Workers    : {cfg.gpus} GPUs x {workers_mode_desc}",
        f"Port Mapping      : local {local_ports_range} -> VPS {remote_ports_range}",
        f"SSH Recovery FRP  : pod :22 -> VPS 127.0.0.1:{cfg.ssh_remote_port}",
        f"FRP Proxy Prefix  : {cfg.proxy_prefix} ({len(cfg.gpu_proxy_names)} worker proxies + {cfg.ssh_proxy_name} = {proxy_total} total)",
        f"FRP Transport     : Direct TLS v0.61.1 (tcpMux=false, tls=true, poolCount={cfg.pool_count})",
        f"GizLang Engine    : {DEFAULT_MODEL_REPO} (--slots {cfg.slots} --queue {cfg.queue} --kv {cfg.kv} --rows {cfg.rows}{fuse_cli}{drafts_cli} --context {cfg.context}){reserve_cli}",
        f"Sticky Proxy Opt  : --overload-delta {cfg.overload_delta} (legacy bypass Channels #2/#3 disabled on cutover)",
        f"Shared Cache Cap  : {cache_desc}",
        f"Blocked Machines  : {blocked_sorted}",
        f"VPS Control Plane : {cfg.vps_user}@{cfg.vps_host or '<UNSET>'}:{cfg.vps_port} (FRP :{cfg.frp_server_port})",
        f"Public API URL    : {cfg.public_api_url}",
        f"Cutover Action    : {cutover_desc}",
        "",
        "Credentials Status (values never printed):",
        f"  .env file         : {cfg.env_file} ({'found' if cfg.env_file.is_file() else 'not found'})",
        f"  VAST_API_KEY      : {'SET' if not _is_placeholder_secret(cfg.vast_api_key) else 'MISSING/PLACEHOLDER'}",
        f"  VPS_HOST          : {cfg.vps_host if cfg.vps_host else 'MISSING'}",
        f"  VPS Auth          : {'VPS_SSH_KEY' if (cfg.vps_ssh_key and not _is_placeholder_secret(cfg.vps_ssh_key)) else ('VPS_PASSWORD' if not _is_placeholder_secret(cfg.vps_password) else 'MISSING')}",
        f"  POD_SSH_KEY_PATH  : {cfg.pod_ssh_key_path} ({'exists' if Path(cfg.pod_ssh_key_path).expanduser().is_file() else 'missing'})",
    ]

    if cfg.mode == "auto-rent":
        lines.extend(
            [
                "",
                "Step 0 — Vast.ai Auto-Rent Filter (POST /api/v0/bundles/):",
                f"  GPU={cfg.gpu_name} | count={cfg.gpus} | type={cfg.rent_type} | max_price=${cfg.max_price:.2f}/hr",
                f"  disk>={cfg.disk_gb} GB | cpu_ram>={DEFAULT_CPU_RAM_MB_PER_GPU * cfg.gpus} MB | reliability2>={DEFAULT_MIN_RELIABILITY}",
                f"  exclude_machine_ids={blocked_sorted}",
                f"  bid_margin=min(max_price, round(max(min_bid*1.06, min_bid+0.16), 2)) | auto-delete orphan & failover across top {MAX_AUTO_RENT_CANDIDATES} offers",
                f"  image={DEFAULT_DOCKER_IMAGE}",
            ]
        )
    else:
        lines.extend(
            [
                "",
                f"Step 0 — Existing Vast.ai Instance #{cfg.instance_id}:",
                "  Inspect GET /api/v1/instances/, start if stopped, connect via direct SSH (fallback Vast proxy).",
                "  Preflight accepts ANY NVIDIA GPU (RTX 5090, RTX PRO 6000 WS/S/Max-Q, H100, H200, B200, B300, etc.).",
            ]
        )

    boot_step_desc = (
        f"start CUDA MPS ({DEFAULT_CUDA_MPS_PIPE_DIR}), Two-Stage Ordered Boot: ALL Slot a (--reserve {DEFAULT_DP16_SLOT_A_RESERVE_BYTES}) ready:true & persist .tune -> THEN ALL Slot b (--reserve {DEFAULT_DP16_SLOT_B_RESERVE_BYTES}) ready:true, numactl->taskset physical core pinning, verify {cfg.total_workers}/{cfg.total_workers} /health + /v1/models + GPU 0a coding smoke test"
        if cfg.workers_per_gpu >= 2
        else f"boot GPU 0 first & persist .tune files to {DEFAULT_PERSISTENT_TUNE_DIR}/ BEFORE GPUs 1..{cfg.gpus - 1}, numactl->taskset physical core pinning, verify {cfg.total_workers}/{cfg.total_workers} /health + /v1/models + GPU 0 coding smoke test"
    )

    lines.extend(
        [
            "",
            "Planned Execution Steps:",
            "  [1/6] Fetch ONLY /opt/frp/token.txt and /opt/sglang/api_key.txt from VPS in memory via fast SSH exec_command (timeout=15s, zero SFTP).",
            f"  [2/6] Pod preflight: nvidia-smi ({cfg.gpus} clean GPUs, VRAM-aware auto DP=8/DP=16 resolution at >= {DEFAULT_VRAM_DP16_THRESHOLD_MIB} MiB, 0 rogue compute apps), PCIe NUMA map, RAM/shm/disk, TCP RTT to VPS:{cfg.frp_server_port}.",
            "  [3/6] Install gizlang (unset PROFILE, --profile ai --yes --no-modify-path, symlink /opt/giz-ai/bin/giz, GIZ_YES=1 component add llm) + frpc v0.61.1 IN PARALLEL + aria2/numactl/util-linux, parallel download model (aria2c -x 16 -s 16 -j 6) + sha256sum -c SHA256SUMS.txt.",
            f"  [4/6] Write /opt/giz-ai/api_key.txt (0600, GIZ_AI_API_KEY env var only), setup /dev/shm/giz-cache + shared weights symlink, {boot_step_desc}.",
            f"  [5/6] Download & verify frpc v{DEFAULT_FRPC_VERSION} directly on pod from GitHub (fallback: chunked VPS transfer w/ 60s timeout), write /opt/frp/frpc.toml (0600, poolCount={cfg.pool_count}) & flock /opt/frp/run_frpc.sh (0755), verify {proxy_total}/{proxy_total} proxies & VPS loopback ports {remote_ports_range} HTTP 200, persist & bash -n /root/onstart.sh.",
        ]
    )

    if cfg.stop_after_stage:
        lines.append(
            f"  [6/6] SKIP VPS cutover, persist .tune files to {DEFAULT_PERSISTENT_TUNE_DIR}/ + sync, STOP instance (--stop-after-stage) via PUT /api/v0/instances/<id>/ "
            "{'state':'stopped'}, and verify intended_status=='stopped' so pod sits staged as a warm backup."
        )
    elif cfg.skip_cutover:
        lines.append(
            f"  [6/6] SKIPPED (--skip-cutover). Live VPS traffic untouched! Staged ports: {remote_ports_csv}"
        )
    elif cfg.role == "primary":
        lines.append(
            f"  [6/6] Wire all {cfg.total_workers} remote ports ({remote_ports_range}) into {DEFAULT_VPS_STICKY_PROXY_SERVICE} "
            f"(--overload-delta {cfg.overload_delta}), disable legacy bypass Channels #2/#3 (status=2, abilities.enabled=0), "
            f"update {DEFAULT_VPS_BIDDER_SERVICE} (new instance ID, ports {remote_ports_range}, SSH :{cfg.ssh_remote_port} + direct IP), "
            f"verify :30000/healthz {cfg.total_workers}/{cfg.total_workers} & {cfg.public_api_url}/v1/messages."
        )
    else:
        lines.append(
            f"  [6/6] Backup {DEFAULT_VPS_NEWAPI_DB}, upsert channel '{DEFAULT_BACKUP_CHANNEL_NAME}' "
            f"(priority=15, type=63, base_url=http://127.0.0.1:{cfg.base_remote_port}) + abilities, restart new-api, verify :{cfg.base_remote_port} HTTP 200 (primary channels & bidder untouched)."
        )

    if warnings:
        lines.append("")
        lines.append("Configuration Warnings (must be resolved before live run):")
        for w in warnings:
            lines.append(f"  - {w}")

    lines.extend(
        [
            "",
            "Generated /opt/frp/frpc.toml Preview:",
            "-" * 72,
            sample_frpc.rstrip(),
            "-" * 72,
            "Dry-run completed cleanly with ZERO network calls and ZERO remote mutations.",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# Vast.ai REST API Client (stdlib urllib only — called ONLY in live mode)
# =============================================================================


class VastApiClient:
    """Minimal stdlib-only Vast.ai REST API client."""

    def __init__(
        self,
        api_key: str,
        api_base: str = DEFAULT_VAST_API_BASE,
        timeout: float = 25.0,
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
        retries: int = 2,
    ) -> Any:
        url = f"{self._api_base}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "gizlang-auto-deploy/1.0",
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
                    f"Vast API {method} {path} failed with HTTP {exc.code}: {err_body}",
                    status_code=exc.code,
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                if attempt < retries:
                    attempt += 1
                    time.sleep(min(6.0, float(2 ** attempt)))
                    continue
                raise VastApiError(f"Vast API {method} {path} failed: {exc}") from None

    def search_bundles(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        data = self._request_json("POST", "/api/v0/bundles/", payload=payload, retries=2)
        if isinstance(data, dict):
            raw = data.get("offers", [])
        elif isinstance(data, list):
            raw = data
        else:
            raw = []
        return [o for o in raw if isinstance(o, dict)]

    def rent_offer(self, offer_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Submit `PUT /api/v0/asks/{offer_id}/` and return the raw response dict.

        Callers MUST inspect `resp.get("success") is True` and delete any
        orphan `new_contract` created when `success` is not True.
        """
        data = self._request_json(
            "PUT", f"/api/v0/asks/{offer_id}/", payload=payload, retries=0
        )
        if not isinstance(data, dict):
            raise VastApiError(f"Unexpected rent response for offer {offer_id}: {data!r}")
        return data

    @staticmethod
    def _parse_instance_item(item: Mapping[str, Any]) -> VastInstanceInfo:
        direct_port: int | None = None
        ports = item.get("ports")
        if isinstance(ports, Mapping):
            tcp22 = ports.get("22/tcp")
            if isinstance(tcp22, list) and tcp22 and isinstance(tcp22[0], Mapping):
                direct_port = _to_int_opt(tcp22[0].get("HostPort"))
        if direct_port is None:
            direct_port = _to_int_opt(item.get("direct_port_start"))

        actual = str(item.get("actual_status") or "").lower()
        cur = str(item.get("cur_state") or actual or "").lower()
        return VastInstanceInfo(
            instance_id=_to_int(item.get("id"), 0),
            actual_status=actual,
            cur_state=cur,
            intended_status=str(item.get("intended_status") or "").lower(),
            gpu_name=str(item.get("gpu_name") or ""),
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
            geolocation=str(item.get("geolocation") or ""),
            status_msg=str(item.get("status_msg") or "").strip(),
        )

    def get_instance(self, instance_id: int) -> VastInstanceInfo:
        data = self._request_json("GET", "/api/v1/instances/", retries=2)
        instances = data.get("instances", []) if isinstance(data, dict) else (
            data if isinstance(data, list) else []
        )
        for item in instances:
            if isinstance(item, Mapping) and _to_int_opt(item.get("id")) == instance_id:
                return self._parse_instance_item(item)
        raise VastApiError(f"Instance #{instance_id} not found in Vast.ai account.")

    def start_instance(self, instance_id: int) -> None:
        self._request_json(
            "PUT",
            f"/api/v0/instances/{instance_id}/",
            payload={"state": "running"},
            retries=1,
        )

    def stop_instance(self, instance_id: int) -> None:
        self._request_json(
            "PUT",
            f"/api/v0/instances/{instance_id}/",
            payload={"state": "stopped"},
            retries=1,
        )

    def delete_instance(self, instance_id: int) -> None:
        self._request_json(
            "DELETE",
            f"/api/v0/instances/{instance_id}/",
            payload=None,
            retries=2,
        )

    def wait_for_stopped(
        self,
        instance_id: int,
        timeout_sec: int = 90,
        poll_sec: int = 4,
    ) -> VastInstanceInfo:
        deadline = time.monotonic() + timeout_sec
        last_info: VastInstanceInfo | None = None
        while True:
            info = self.get_instance(instance_id)
            last_info = info
            if info.intended_status == "stopped":
                LOG.info(
                    "Verified Vast instance #%d stopped state: intended_status=%s actual_status=%s cur_state=%s.",
                    instance_id,
                    info.intended_status,
                    info.actual_status or "?",
                    info.cur_state or "?",
                )
                return info
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_sec)

        raise DeployError(
            f"Timed out waiting {timeout_sec}s for Vast instance #{instance_id} to reach "
            f"intended_status='stopped' (last intended={last_info.intended_status if last_info else '?'}, "
            f"actual={last_info.actual_status if last_info else '?'})."
        )

    def attach_ssh_key(self, instance_id: int, public_key_text: str) -> None:
        self._request_json(
            "POST",
            f"/api/v0/instances/{instance_id}/ssh/",
            payload={"ssh_key": public_key_text.strip()},
            retries=1,
        )

    def wait_for_running(
        self,
        instance_id: int,
        timeout_sec: int = 600,
        poll_sec: int = 8,
        fail_on_outbid_or_stopped: bool = False,
    ) -> VastInstanceInfo:
        start_mono = time.monotonic()
        deadline = start_mono + timeout_sec
        last_state = ""
        while time.monotonic() < deadline:
            try:
                info = self.get_instance(instance_id)
            except VastApiError as exc:
                if (
                    fail_on_outbid_or_stopped
                    and "not found" in str(exc).lower()
                    and (time.monotonic() - start_mono) < 25.0
                ):
                    time.sleep(min(poll_sec, 4))
                    continue
                raise

            if fail_on_outbid_or_stopped:
                bad, reason = is_instance_outbid_or_stopped(info)
                if bad:
                    raise OutbidOrStoppedError(instance_id, reason)

            state_tag = f"{info.actual_status}/{info.cur_state}/{info.intended_status}"
            if state_tag != last_state:
                LOG.info(
                    "Vast instance #%d status: actual=%s cur=%s intended=%s gpu=%dx %s ip=%s:%s proxy=%s:%s%s",
                    instance_id,
                    info.actual_status or "?",
                    info.cur_state or "?",
                    info.intended_status or "?",
                    info.num_gpus,
                    info.gpu_name or "unknown",
                    info.public_ipaddr or "-",
                    info.direct_ssh_port or "-",
                    info.ssh_host or "-",
                    info.ssh_port or "-",
                    f" msg={info.status_msg!r}" if info.status_msg else "",
                )
                last_state = state_tag

            has_ssh_endpoint = bool(
                (info.public_ipaddr and info.direct_ssh_port)
                or (info.ssh_host and info.ssh_port)
            )
            if (
                info.actual_status == "running"
                and info.intended_status != "stopped"
                and has_ssh_endpoint
            ):
                return info
            time.sleep(poll_sec)

        raise DeployError(
            f"Timed out waiting {timeout_sec}s for Vast instance #{instance_id} to reach running state."
        )


# =============================================================================
# Paramiko SSH / SFTP Session Wrapper (Lazy Import — Offline-Safe)
# =============================================================================


def _import_paramiko() -> Any:
    try:
        import paramiko  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DeployError(
            "Missing required dependency 'paramiko'. Install it with:\n"
            "  pip install paramiko"
        ) from exc
    return paramiko


def _load_private_key(paramiko_mod: Any, key_path: str) -> Any:
    resolved = str(Path(key_path).expanduser())
    pkey_cls = getattr(paramiko_mod, "PKey", None)
    if pkey_cls is not None and hasattr(pkey_cls, "from_path"):
        try:
            return pkey_cls.from_path(resolved)
        except Exception:
            pass

    last_exc: Exception | None = None
    for cls_name in ("Ed25519Key", "ECDSAKey", "RSAKey"):
        cls = getattr(paramiko_mod, cls_name, None)
        if cls is None:
            continue
        try:
            return cls.from_private_key_file(resolved)
        except Exception as exc:
            last_exc = exc
    raise DeployError(f"Failed to load SSH private key '{resolved}': {last_exc}")


class SshSession:
    """Thin Paramiko SSH + SFTP helper with strict channel timeouts and atomic uploads."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        username: str,
        password: str | None = None,
        key_path: str | None = None,
        connect_timeout: float = 15.0,
        sftp_timeout: float = DEFAULT_SFTP_TIMEOUT_SEC,
        label: str = "ssh",
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.password = password or None
        self.key_path = key_path or None
        self.connect_timeout = connect_timeout
        self.sftp_timeout = max(5.0, float(sftp_timeout))
        self.label = label
        self._client: Any = None
        self._sftp: Any = None

    def connect(self) -> SshSession:
        paramiko = _import_paramiko()
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        kwargs: dict[str, Any] = {
            "hostname": self.host,
            "port": self.port,
            "username": self.username,
            "timeout": self.connect_timeout,
            "banner_timeout": 30.0,
            "auth_timeout": 20.0,
            "allow_agent": False,
            "look_for_keys": False,
        }
        if self.key_path:
            kwargs["pkey"] = _load_private_key(paramiko, self.key_path)
        elif self.password:
            kwargs["password"] = self.password
        else:
            raise DeployError(f"[{self.label}] Neither SSH key nor password provided.")

        client.connect(**kwargs)
        transport = client.get_transport()
        if transport is not None:
            transport.set_keepalive(20)
        self._client = client
        return self

    def _reset_sftp(self) -> None:
        if self._sftp is not None:
            try:
                self._sftp.close()
            except Exception:
                pass
            self._sftp = None

    def close(self) -> None:
        self._reset_sftp()
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def __enter__(self) -> SshSession:
        return self.connect()

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _get_sftp(self, timeout: float | None = None) -> Any:
        if self._client is None:
            raise DeployError(f"[{self.label}] SSH session is not connected.")
        eff_timeout = max(1.0, float(timeout if timeout is not None else self.sftp_timeout))
        if self._sftp is None:
            get_transport = getattr(self._client, "get_transport", None)
            transport = get_transport() if callable(get_transport) else None
            if transport is not None and hasattr(transport, "open_session"):
                paramiko = _import_paramiko()
                chan = transport.open_session(timeout=min(eff_timeout, 30.0))
                if chan is None:
                    raise DeployError(f"[{self.label}] Failed to open SFTP session channel.")
                chan.settimeout(eff_timeout)
                chan.invoke_subsystem("sftp")
                self._sftp = paramiko.SFTPClient(chan)
            else:
                self._sftp = self._client.open_sftp()
        get_chan = getattr(self._sftp, "get_channel", None)
        chan = get_chan() if callable(get_chan) else None
        if chan is not None:
            chan.settimeout(eff_timeout)
        return self._sftp

    def run(
        self,
        command: str,
        *,
        timeout: float = 300.0,
        check: bool = True,
        stream_output: bool = False,
    ) -> tuple[int, str, str]:
        if self._client is None:
            raise DeployError(f"[{self.label}] SSH session is not connected.")

        eff_timeout = max(1.0, float(timeout))
        wrapped = f"bash -lc {shlex.quote(command)}"
        stdin, stdout, stderr = self._client.exec_command(wrapped, timeout=eff_timeout)
        try:
            stdin.close()
        except Exception:
            pass
        chan = stdout.channel
        chan.settimeout(eff_timeout)

        out_chunks: list[str] = []
        err_chunks: list[str] = []
        deadline = time.monotonic() + eff_timeout

        try:
            while True:
                got_data = False
                while chan.recv_ready():
                    chunk = chan.recv(8192).decode("utf-8", errors="replace")
                    out_chunks.append(chunk)
                    got_data = True
                    if stream_output:
                        for line in chunk.splitlines():
                            if line.strip():
                                LOG.info("[%s] %s", self.label, REDACTOR.redact(line))
                while chan.recv_stderr_ready():
                    chunk = chan.recv_stderr(8192).decode("utf-8", errors="replace")
                    err_chunks.append(chunk)
                    got_data = True
                    if stream_output:
                        for line in chunk.splitlines():
                            if line.strip():
                                LOG.info("[%s:err] %s", self.label, REDACTOR.redact(line))

                if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DeployError(
                        f"[{self.label}] Command timed out after {eff_timeout:.0f}s."
                    )
                chan.settimeout(max(1.0, min(remaining, eff_timeout)))
                if not got_data:
                    time.sleep(0.1)

            chan.settimeout(max(1.0, min(5.0, deadline - time.monotonic())))
            rc = chan.recv_exit_status()
        except TimeoutError:
            raise DeployError(
                f"[{self.label}] Command timed out after {eff_timeout:.0f}s."
            ) from None
        finally:
            try:
                chan.close()
            except Exception:
                pass

        out_str = "".join(out_chunks)
        err_str = "".join(err_chunks)
        if check and rc != 0:
            snippet = REDACTOR.redact((err_str or out_str).strip())[-800:]
            raise DeployError(
                f"[{self.label}] Command exited with rc={rc}: {snippet}"
            )
        return rc, out_str, err_str

    def read_text(
        self,
        remote_path: str,
        *,
        timeout: float = DEFAULT_EXEC_SECRET_TIMEOUT_SEC,
    ) -> str:
        """
        Read a small remote text file via fast SSH `exec_command` (`cat`) with
        explicit channel timeout — avoids opening Paramiko SFTP channels.
        """
        _, out, _ = self.run(
            f"cat -- {shlex.quote(remote_path)}",
            timeout=timeout,
            check=True,
            stream_output=False,
        )
        return out

    def read_bytes(
        self,
        remote_path: str,
        *,
        timeout: float = DEFAULT_SFTP_TIMEOUT_SEC,
        chunk_size: int = 262144,
    ) -> bytes:
        """Read a remote binary file via chunked SFTP with strict socket timeout."""
        eff_timeout = max(5.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        buf = bytearray()
        try:
            sftp = self._get_sftp(timeout=eff_timeout)
            with sftp.open(remote_path, "rb") as fh:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"SFTP read of {remote_path} timed out after {eff_timeout:.0f}s "
                            f"({len(buf)} bytes read)"
                        )
                    get_chan = getattr(sftp, "get_channel", None)
                    chan = get_chan() if callable(get_chan) else None
                    if chan is not None:
                        chan.settimeout(max(1.0, min(remaining, eff_timeout)))
                    chunk = fh.read(chunk_size)
                    if not chunk:
                        break
                    buf.extend(chunk)
        except Exception as exc:
            self._reset_sftp()
            if isinstance(exc, DeployError):
                raise
            raise DeployError(
                f"[{self.label}] SFTP read failed for {remote_path}: {exc}"
            ) from exc
        return bytes(buf)

    def _write_bytes_via_exec_stdin(
        self,
        remote_path: str,
        data: bytes,
        mode: int,
        timeout: float,
    ) -> None:
        """Atomic write over SSH exec_command stdin (never puts file contents in argv)."""
        if self._client is None:
            raise DeployError(f"[{self.label}] SSH session is not connected.")
        eff_timeout = max(5.0, float(timeout))
        parent = posixpath.dirname(remote_path) or "/"
        tmp_path = f"{remote_path}.tmp.{os.getpid()}.{int(time.time() * 1000)}"
        octal_mode = f"{mode:o}"
        remote_cmd = (
            f"umask 077 && mkdir -p {shlex.quote(parent)} && "
            f"cat > {shlex.quote(tmp_path)} && "
            f"chmod {octal_mode} {shlex.quote(tmp_path)} && "
            f"mv -f {shlex.quote(tmp_path)} {shlex.quote(remote_path)} && "
            f"chmod {octal_mode} {shlex.quote(remote_path)}"
        )
        wrapped = f"bash -lc {shlex.quote(remote_cmd)}"
        stdin, stdout, _stderr = self._client.exec_command(wrapped, timeout=eff_timeout)
        chan = stdout.channel
        chan.settimeout(eff_timeout)
        deadline = time.monotonic() + eff_timeout
        try:
            view = memoryview(data)
            offset = 0
            chunk_size = 65536
            while offset < len(view):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"exec stdin write to {remote_path} timed out after {eff_timeout:.0f}s"
                    )
                chan.settimeout(max(1.0, min(remaining, eff_timeout)))
                end = min(offset + chunk_size, len(view))
                stdin.write(view[offset:end])
                offset = end
            stdin.flush()
            stdin.close()
            if hasattr(chan, "shutdown_write"):
                chan.shutdown_write()

            err_chunks: list[str] = []
            while True:
                while chan.recv_ready():
                    chan.recv(8192)
                while chan.recv_stderr_ready():
                    err_chunks.append(
                        chan.recv_stderr(8192).decode("utf-8", errors="replace")
                    )
                if (
                    chan.exit_status_ready()
                    and not chan.recv_ready()
                    and not chan.recv_stderr_ready()
                ):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"exec stdin finalize for {remote_path} timed out after {eff_timeout:.0f}s"
                    )
                chan.settimeout(max(1.0, min(remaining, eff_timeout)))
                time.sleep(0.05)

            chan.settimeout(max(1.0, min(5.0, deadline - time.monotonic())))
            rc = chan.recv_exit_status()
            if rc != 0:
                err_msg = REDACTOR.redact("".join(err_chunks).strip())[-500:]
                raise DeployError(
                    f"[{self.label}] exec stdin write to {remote_path} failed (rc={rc}): {err_msg}"
                )
        except TimeoutError as exc:
            raise DeployError(f"[{self.label}] {exc}") from None
        finally:
            try:
                stdin.close()
            except Exception:
                pass
            try:
                chan.close()
            except Exception:
                pass

    def write_bytes(
        self,
        remote_path: str,
        data: bytes,
        mode: int = 0o600,
        *,
        timeout: float = DEFAULT_SFTP_TIMEOUT_SEC,
        chunk_size: int = 262144,
    ) -> None:
        """
        Atomically write bytes via chunked SFTP with strict socket timeout,
        falling back to SSH exec_command stdin pipe if SFTP stalls/fails.
        """
        eff_timeout = max(5.0, float(timeout))
        parent = posixpath.dirname(remote_path)
        if parent and parent != "/":
            self.run(f"mkdir -p {shlex.quote(parent)}", timeout=min(eff_timeout, 30.0), check=True)

        deadline = time.monotonic() + eff_timeout
        tmp_path = f"{remote_path}.tmp.{os.getpid()}.{int(time.time() * 1000)}"
        try:
            sftp = self._get_sftp(timeout=eff_timeout)
            with sftp.open(tmp_path, "wb") as fh:
                view = memoryview(data)
                offset = 0
                while offset < len(view):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"SFTP write of {remote_path} timed out after {eff_timeout:.0f}s"
                        )
                    get_chan = getattr(sftp, "get_channel", None)
                    chan = get_chan() if callable(get_chan) else None
                    if chan is not None:
                        chan.settimeout(max(1.0, min(remaining, eff_timeout)))
                    end = min(offset + chunk_size, len(view))
                    fh.write(view[offset:end])
                    offset = end
            sftp.chmod(tmp_path, mode)
            sftp.posix_rename(tmp_path, remote_path)
            sftp.chmod(remote_path, mode)
            return
        except Exception as exc:
            self._reset_sftp()
            LOG.warning(
                "[%s] SFTP write to %s failed (%s); falling back to SSH exec_command stdin pipe...",
                self.label,
                remote_path,
                exc,
            )
            self._write_bytes_via_exec_stdin(
                remote_path=remote_path,
                data=data,
                mode=mode,
                timeout=eff_timeout,
            )

    def write_text(
        self,
        remote_path: str,
        text: str,
        mode: int = 0o600,
        *,
        timeout: float = 30.0,
    ) -> None:
        normalized = text.replace("\r\n", "\n").encode("utf-8")
        self.write_bytes(remote_path, normalized, mode=mode, timeout=timeout)


def connect_to_pod_with_retry(
    vast: VastApiClient,
    inst: VastInstanceInfo,
    pod_key_path: str,
    timeout_sec: int = 210,
) -> tuple[SshSession, str, int]:
    """
    Connect to GPU pod via Paramiko: tries direct IP:port first, falls back to
    Vast.ai SSH proxy host:port, and auto-attaches local `.pub` key once if
    auth is rejected on a freshly provisioned container.
    """
    endpoints: list[tuple[str, str, int]] = []
    if inst.public_ipaddr and inst.direct_ssh_port:
        endpoints.append(("direct", inst.public_ipaddr, inst.direct_ssh_port))
    if inst.ssh_host and inst.ssh_port:
        endpoints.append(("proxy", inst.ssh_host, inst.ssh_port))
    if not endpoints:
        raise DeployError(f"Instance #{inst.instance_id} has no SSH endpoints yet.")

    deadline = time.monotonic() + timeout_sec
    attached_pubkey = False
    last_err: Exception | None = None

    while time.monotonic() < deadline:
        for kind, host, port in endpoints:
            try:
                LOG.info(
                    "Connecting to pod #%d via %s SSH (%s:%d)...",
                    inst.instance_id,
                    kind,
                    host,
                    port,
                )
                sess = SshSession(
                    host=host,
                    port=port,
                    username="root",
                    key_path=pod_key_path,
                    connect_timeout=15.0,
                    label=f"pod-{inst.instance_id}",
                ).connect()
                rc, out, _ = sess.run("echo SSH_READY", timeout=15.0, check=False)
                if rc == 0 and "SSH_READY" in out:
                    LOG.info("Connected to pod #%d (%s %s:%d).", inst.instance_id, kind, host, port)
                    return sess, host, port
                sess.close()
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if (
                    not attached_pubkey
                    and ("authentication" in msg or "auth" in msg)
                ):
                    pub_path = Path(f"{Path(pod_key_path).expanduser()}.pub")
                    if pub_path.is_file():
                        try:
                            LOG.info(
                                "SSH auth rejected on fresh pod #%d; attaching %s via Vast API...",
                                inst.instance_id,
                                pub_path.name,
                            )
                            vast.attach_ssh_key(
                                inst.instance_id,
                                pub_path.read_text(encoding="utf-8").strip(),
                            )
                            attached_pubkey = True
                        except Exception as attach_exc:
                            LOG.warning("Could not attach SSH pubkey via API: %s", attach_exc)
        time.sleep(6)

    raise DeployError(
        f"Failed to connect via SSH to pod #{inst.instance_id} within {timeout_sec}s: {last_err}"
    )


# =============================================================================
# Live Deployment Phases (Steps 0..6)
# =============================================================================


def _confirm_prompt(prompt_text: str, auto_yes: bool) -> bool:
    if auto_yes:
        LOG.info("%s -> auto-confirmed (--yes)", prompt_text)
        return True
    if not sys.stdin.isatty():
        raise DeployError(
            "Confirmation required in non-interactive shell; re-run with --yes."
        )
    ans = input(f"{prompt_text} [y/N]: ").strip().lower()
    return ans in ("y", "yes")


def _cleanup_orphan_instance(
    vast: VastApiClient,
    instance_id: int,
    *,
    reason: str,
) -> None:
    """Immediately DELETE an outbid/stopped orphan pod so it never leaks storage fees."""
    LOG.warning(
        "Deleting orphan Vast.ai instance #%d immediately (%s) to prevent storage fee leaks...",
        instance_id,
        reason,
    )
    try:
        vast.delete_instance(instance_id)
        LOG.info("Deleted orphan Vast.ai instance #%d cleanly.", instance_id)
    except Exception as exc:
        LOG.error(
            "CRITICAL: Failed to delete orphan Vast.ai instance #%d (%s): %s — delete manually in Vast.ai console!",
            instance_id,
            reason,
            exc,
        )


def acquire_pod_instance(
    vast: VastApiClient,
    cfg: DeployConfig,
) -> tuple[VastInstanceInfo, DeployConfig]:
    """Step 0: Acquire or start target Vast.ai instance and wait until running."""
    if cfg.mode == "auto-rent":
        LOG.info(
            "[STEP 0/6] Searching Vast.ai bundles (%dx %s, %s, <=$%.2f/hr, >=%d GB disk, >=%d MB RAM, rel>=%.2f)...",
            cfg.gpus,
            cfg.gpu_name,
            cfg.rent_type,
            cfg.max_price,
            cfg.disk_gb,
            DEFAULT_CPU_RAM_MB_PER_GPU * cfg.gpus,
            DEFAULT_MIN_RELIABILITY,
        )
        raw_offers = vast.search_bundles(build_vast_search_payload(cfg))
        ranked = filter_and_rank_offers(raw_offers, cfg)
        if not ranked:
            raise DeployError(
                f"No verified unrented Vast.ai offers matched {cfg.gpus}x {cfg.gpu_name} "
                f"({cfg.rent_type}, <=${cfg.max_price:.2f}/hr, disk>={cfg.disk_gb} GB, "
                f"RAM>={DEFAULT_CPU_RAM_MB_PER_GPU * cfg.gpus} MB, reliability2>={DEFAULT_MIN_RELIABILITY})."
            )

        candidates = ranked[:MAX_AUTO_RENT_CANDIDATES]

        print("")
        print("Top matching Vast.ai offers:")
        print(
            f"{'#':<3} {'OfferID':<10} {'MachID':<8} {'GPU':<18} {'RAM(GB)':<8} "
            f"{'Disk(GB)':<9} {'Rel':<6} {'Down(Mbps)':<11} {'$/hr':<8} {'Location'}"
        )
        for rank_idx, offer in enumerate(candidates, 1):
            print(
                f"{rank_idx:<3} {str(offer.get('id', '?')):<10} "
                f"{str(offer.get('machine_id', '?')):<8} "
                f"{str(offer.get('gpu_name', '?'))[:17]:<18} "
                f"{_to_float(offer.get('cpu_ram')) / 1024.0:<8.0f} "
                f"{_to_float(offer.get('disk_space')):<9.0f} "
                f"{offer['_reliability']:<6.3f} "
                f"{offer['_inet_down']:<11.0f} "
                f"${offer['_effective_price']:<7.3f} "
                f"{offer.get('geolocation', '')}"
            )
        print("")

        top_offer = candidates[0]
        top_offer_id = _to_int(top_offer.get("id"), 0)
        top_eff_price = float(top_offer["_effective_price"])
        if not _confirm_prompt(
            f"Rent offer #{top_offer_id} ({cfg.gpus}x {top_offer.get('gpu_name')} @ ${top_eff_price:.3f}/hr, "
            f"{top_offer.get('geolocation')}; automatic failover across top {len(candidates)} offers <= ${cfg.max_price:.2f}/hr)?",
            cfg.yes,
        ):
            raise DeployError("Deployment cancelled by user before renting.")

        attempt_errors: list[str] = []
        for rank_idx, chosen in enumerate(candidates, 1):
            offer_id = _to_int(chosen.get("id"), 0)
            eff_price = float(chosen["_effective_price"])
            rent_payload: dict[str, Any] = {
                "client_id": "me",
                "image": DEFAULT_DOCKER_IMAGE,
                "disk": int(cfg.disk_gb),
                "runtype": "ssh",
                "env": {},
                "onstart": "mkdir -p /opt/giz-ai /opt/giz-ai/tune /opt/giz-models /opt/frp",
                "label": f"gizlang-{cfg.role}-{cfg.gpus}x",
            }
            if cfg.rent_type == "bid":
                raw_min_bid = _to_float_opt(chosen.get("min_bid"))
                offer_min_bid = (
                    raw_min_bid
                    if (raw_min_bid is not None and raw_min_bid > 0)
                    else eff_price
                )
                initial_bid = compute_safe_initial_bid(offer_min_bid, cfg.max_price)
                rent_payload["price"] = initial_bid
                LOG.info(
                    "Attempting offer %d/%d: #%d (%dx %s, min_bid=$%.3f -> initial_bid=$%.2f, cap=$%.2f)...",
                    rank_idx,
                    len(candidates),
                    offer_id,
                    cfg.gpus,
                    chosen.get("gpu_name", cfg.gpu_name),
                    offer_min_bid,
                    initial_bid,
                    cfg.max_price,
                )
            else:
                LOG.info(
                    "Attempting offer %d/%d: #%d (%dx %s, on-demand $%.3f/hr)...",
                    rank_idx,
                    len(candidates),
                    offer_id,
                    cfg.gpus,
                    chosen.get("gpu_name", cfg.gpu_name),
                    eff_price,
                )

            try:
                resp = vast.rent_offer(offer_id, rent_payload)
            except VastApiError as exc:
                msg = f"offer #{offer_id}: API error: {exc}"
                LOG.warning(
                    "Offer %d/%d failed (%s); advancing to next ranked offer...",
                    rank_idx,
                    len(candidates),
                    msg,
                )
                attempt_errors.append(msg)
                continue

            new_contract = _to_int_opt(resp.get("new_contract") or resp.get("instance_id"))
            resp_success = resp.get("success") is True
            resp_intended = str(resp.get("intended_status") or "").strip().lower()
            resp_msg = str(resp.get("status_msg") or resp.get("msg") or "").strip()

            if (
                not resp_success
                or resp_intended == "stopped"
                or "outbid" in resp_msg.lower()
            ):
                reason = (
                    f"success={resp.get('success')!r}, "
                    f"intended_status={resp_intended or 'n/a'!r}, "
                    f"msg={resp_msg or 'none'!r}"
                )
                LOG.warning(
                    "Offer %d/%d (#%d) rejected/outbid (%s; new_contract=%s); advancing to next offer...",
                    rank_idx,
                    len(candidates),
                    offer_id,
                    reason,
                    new_contract,
                )
                if new_contract:
                    _cleanup_orphan_instance(
                        vast,
                        new_contract,
                        reason=f"offer #{offer_id} rent response {reason}",
                    )
                attempt_errors.append(f"offer #{offer_id}: {reason}")
                continue

            if not new_contract:
                msg = f"offer #{offer_id}: rent response missing new_contract ID: {resp}"
                LOG.warning(
                    "Offer %d/%d failed (%s); advancing to next ranked offer...",
                    rank_idx,
                    len(candidates),
                    msg,
                )
                attempt_errors.append(msg)
                continue

            LOG.info(
                "Rented new Vast.ai instance #%d (from offer #%d); verifying initial status...",
                new_contract,
                offer_id,
            )

            try:
                initial_info = vast.get_instance(new_contract)
            except VastApiError as exc:
                LOG.debug(
                    "Initial get_instance(#%d) not indexed yet (%s); proceeding to startup poll.",
                    new_contract,
                    exc,
                )
                initial_info = None

            if initial_info is not None:
                bad, bad_reason = is_instance_outbid_or_stopped(initial_info)
                if bad:
                    LOG.warning(
                        "Instance #%d (offer #%d) immediately entered %s; deleting orphan pod and trying next offer...",
                        new_contract,
                        offer_id,
                        bad_reason,
                    )
                    _cleanup_orphan_instance(vast, new_contract, reason=bad_reason)
                    attempt_errors.append(
                        f"offer #{offer_id} (pod #{new_contract}): {bad_reason}"
                    )
                    continue

            try:
                inst = vast.wait_for_running(
                    new_contract,
                    fail_on_outbid_or_stopped=True,
                )
            except OutbidOrStoppedError as exc:
                LOG.warning(
                    "Instance #%d (offer #%d) became outbid/stopped during startup (%s); deleting orphan pod and trying next offer...",
                    new_contract,
                    offer_id,
                    exc.reason,
                )
                _cleanup_orphan_instance(vast, new_contract, reason=exc.reason)
                attempt_errors.append(
                    f"offer #{offer_id} (pod #{new_contract}): {exc.reason}"
                )
                continue

            bad_after, bad_after_reason = is_instance_outbid_or_stopped(inst)
            if bad_after:
                _cleanup_orphan_instance(vast, new_contract, reason=bad_after_reason)
                attempt_errors.append(
                    f"offer #{offer_id} (pod #{new_contract}): {bad_after_reason}"
                )
                continue

            return inst, cfg

        raise DeployError(
            f"All {len(candidates)} top Vast.ai offers failed or were outbid: "
            + "; ".join(attempt_errors)
        )

    # Existing instance ID
    assert cfg.instance_id is not None
    LOG.info("[STEP 0/6] Inspecting existing Vast.ai instance #%d...", cfg.instance_id)
    inst = vast.get_instance(cfg.instance_id)
    LOG.info(
        "Found instance #%d: %dx %s | state=%s/%s | dph_total=$%.3f/hr | loc=%s",
        inst.instance_id,
        inst.num_gpus,
        inst.gpu_name,
        inst.actual_status,
        inst.cur_state,
        inst.dph_total,
        inst.geolocation,
    )

    # If --gpus was not explicitly passed, align with the actual instance GPU count
    if not cfg.gpus_explicit and inst.num_gpus != cfg.gpus:
        LOG.info(
            "Adjusting GPU count from role default %d to instance's %d GPUs.",
            cfg.gpus,
            inst.num_gpus,
        )
        cfg = replace(cfg, gpus=inst.num_gpus)
        validate_deploy_config(cfg, require_live_credentials=True)

    if inst.cur_state in ("stopped", "exited", "inactive") or inst.actual_status in (
        "exited",
        "stopped",
    ):
        LOG.info("Instance #%d is stopped; starting via Vast.ai API...", inst.instance_id)
        vast.start_instance(inst.instance_id)

    inst = vast.wait_for_running(inst.instance_id)
    return inst, cfg


def fetch_vps_secrets(vps: SshSession) -> tuple[str, str]:
    """
    Step 1: Fetch ONLY the tiny text files (/opt/frp/token.txt and
    /opt/sglang/api_key.txt) from VPS via fast SSH exec_command (timeout=15s,
    zero SFTP).
    """
    LOG.info(
        "[STEP 1/6] Fetching FRP token and Gizlang API key from VPS via fast SSH exec_command (timeout=%.0fs, no SFTP)...",
        DEFAULT_EXEC_SECRET_TIMEOUT_SEC,
    )
    frp_token = vps.read_text(
        DEFAULT_VPS_FRP_TOKEN_PATH,
        timeout=DEFAULT_EXEC_SECRET_TIMEOUT_SEC,
    ).strip()
    giz_api_key = vps.read_text(
        DEFAULT_VPS_API_KEY_PATH,
        timeout=DEFAULT_EXEC_SECRET_TIMEOUT_SEC,
    ).strip()
    if not frp_token:
        raise DeployError(f"Empty FRP token at VPS {DEFAULT_VPS_FRP_TOKEN_PATH}")
    if not giz_api_key:
        raise DeployError(f"Empty Gizlang API key at VPS {DEFAULT_VPS_API_KEY_PATH}")

    REDACTOR.add(frp_token)
    REDACTOR.add(giz_api_key)

    LOG.info(
        "Fetched secrets into memory via SSH exec_command (token len=%d, api_key len=%d).",
        len(frp_token),
        len(giz_api_key),
    )
    return frp_token, giz_api_key


def run_pod_preflight(pod: SshSession, cfg: DeployConfig) -> PodPreflightReport:
    """
    Step 2: Preflight GPU pod (accepts ANY NVIDIA GPU: RTX 5090, RTX PRO 6000 WS, etc.),
    detect PCIe NUMA map, check RAM / /dev/shm / disk, and measure TCP RTT to VPS:7000.
    """
    LOG.info("[STEP 2/6] Running pod preflight (GPUs, rogue apps, PCIe NUMA, RAM, /dev/shm, disk, VPS RTT)...")
    _, smi_out, _ = pod.run(
        "nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id,driver_version --format=csv,noheader,nounits",
        timeout=30.0,
    )
    gpus = parse_nvidia_smi_gpus(smi_out)
    if len(gpus) != cfg.gpus:
        raise DeployError(
            f"GPU count mismatch on pod: expected {cfg.gpus}, nvidia-smi reported {len(gpus)}."
        )

    for g in gpus:
        LOG.info(
            "  GPU %d: %s | %d MiB VRAM | PCI %s | driver %s",
            g.index,
            g.name,
            g.memory_mib,
            g.pci_bus_id,
            g.driver_version,
        )

    # VRAM-aware auto DP=8 / DP=16 profile resolution based on detected gpus[0].memory_mib
    resolved_cfg = resolve_vram_profile(cfg, gpus[0].memory_mib)
    validate_deploy_config(resolved_cfg, require_live_credentials=True)
    LOG.info(
        "  VRAM profile  : %d MiB (>= %d MiB = %s) -> workers_per_gpu=%d (DP=%d), kv=%s, slots=%d, queue=%d, rows=%d, fuse=%s, drafts=%d, frpc poolCount=%d",
        gpus[0].memory_mib,
        DEFAULT_VRAM_DP16_THRESHOLD_MIB,
        gpus[0].memory_mib >= DEFAULT_VRAM_DP16_THRESHOLD_MIB,
        resolved_cfg.workers_per_gpu,
        resolved_cfg.total_workers,
        resolved_cfg.kv,
        resolved_cfg.slots,
        resolved_cfg.queue,
        resolved_cfg.rows,
        resolved_cfg.fuse,
        resolved_cfg.drafts,
        resolved_cfg.pool_count,
    )

    # Check compute processes (allow re-deploying over existing giz/MPS processes; block rogue apps)
    _, apps_out, _ = pod.run(
        "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits",
        timeout=20.0,
    )
    apps = parse_nvidia_smi_compute_apps(apps_out)
    rogue: list[ComputeApp] = []
    existing_giz_pids: list[int] = []
    mps_pids: list[int] = []
    for app in apps:
        base_pname = posixpath.basename(app.process_name.strip()).lower()
        if base_pname in ("giz", "gizlang"):
            existing_giz_pids.append(app.pid)
        elif base_pname == "nvidia-cuda-mps-server":
            mps_pids.append(app.pid)
        else:
            rogue.append(app)
    if rogue:
        details = ", ".join(
            f"pid={a.pid}({a.process_name}, {a.used_memory_mib}MiB)" for a in rogue
        )
        raise DeployError(
            f"Preflight aborted: found {len(rogue)} rogue GPU compute process(es): {details}"
        )
    if existing_giz_pids:
        LOG.warning(
            "Found %d existing giz worker process(es) (PIDs %s); will cleanly restart them during launch.",
            len(existing_giz_pids),
            existing_giz_pids,
        )
    if mps_pids:
        LOG.info(
            "Found existing CUDA MPS server process(es) (PIDs %s).",
            mps_pids,
        )

    # Detect PCIe GPU -> NUMA mapping, RAM, /dev/shm, disk, and TCP RTT to VPS:7000
    # Uses pure bash + coreutils so preflight succeeds even on minimal CUDA base images
    # before python3 is installed in Step 3.
    gpu_bdf_lines = "\n".join(f"{g.index} {g.pci_bus_id}" for g in gpus)
    probe_bash = textwrap.dedent(
        f"""\
        set -u
        while read -r idx bdf; do
            [ -z "$idx" ] && continue
            node="-1"
            if [ -r "/sys/bus/pci/devices/${{bdf}}/numa_node" ]; then
                node="$(cat "/sys/bus/pci/devices/${{bdf}}/numa_node" 2>/dev/null || echo -1)"
            elif [ -r "/sys/bus/pci/devices/0000${{bdf}}/numa_node" ]; then
                node="$(cat "/sys/bus/pci/devices/0000${{bdf}}/numa_node" 2>/dev/null || echo -1)"
            fi
            if [ -z "$node" ] || [ "$node" -lt 0 ] 2>/dev/null; then
                node=0
            fi
            echo "NUMA:$idx:$node"
        done <<'BDFEOF'
        __GPU_BDF_LINES__
        BDFEOF

        MEM_TOT_KB="$(awk '/^MemTotal:/ {{print $2}}' /proc/meminfo 2>/dev/null || echo 0)"
        MEM_AVL_KB="$(awk '/^MemAvailable:/ {{print $2}}' /proc/meminfo 2>/dev/null || echo 0)"
        echo "RAM_KB:${{MEM_TOT_KB:-0}}:${{MEM_AVL_KB:-0}}"

        SHM_LINE="$(df -BK --output=size,avail /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9 ')"
        echo "SHM_KB:${{SHM_LINE}}"

        DISK_TARGET="/opt"
        [ -d /opt ] || DISK_TARGET="/"
        DISK_AVL_KB="$(df -BK --output=avail "$DISK_TARGET" 2>/dev/null | tail -n 1 | tr -dc '0-9')"
        echo "DISK_KB:${{DISK_AVL_KB:-0}}"

        NUMA_MODE="none"
        if command -v numactl >/dev/null 2>&1; then
            if numactl --cpunodebind=0 --preferred=0 true >/dev/null 2>&1; then
                NUMA_MODE="preferred"
            elif numactl --cpunodebind=0 true >/dev/null 2>&1; then
                NUMA_MODE="cpunodebind"
            fi
        fi
        echo "NUMACTL_MODE:${{NUMA_MODE}}"

        for _i in 1 2 3 4 5; do
            t0="$(date +%s%3N)"
            if timeout 5 bash -c "exec 3<>/dev/tcp/{cfg.vps_host}/{cfg.frp_server_port}" 2>/dev/null; then
                t1="$(date +%s%3N)"
                echo "RTT_MS:$(( t1 - t0 ))"
            fi
            sleep 0.15
        done
        """
    ).replace("__GPU_BDF_LINES__", gpu_bdf_lines)
    _, probe_out, _ = pod.run(probe_bash, timeout=45.0)

    numa_by_idx: dict[int, int] = {}
    total_ram_gb = 0.0
    avail_ram_gb = 0.0
    shm_total_gb = 0.0
    shm_avail_gb = 0.0
    disk_avail_gb = 0.0
    numactl_mode = "none"
    rtts: list[float] = []

    for line in probe_out.splitlines():
        ln = line.strip()
        if ln.startswith("NUMA:"):
            parts = ln.split(":")
            if len(parts) == 3:
                numa_by_idx[_to_int(parts[1], 0)] = max(0, _to_int(parts[2], 0))
        elif ln.startswith("RAM_KB:"):
            parts = ln.split(":")
            if len(parts) == 3:
                total_ram_gb = round(_to_float(parts[1]) / (1024.0 * 1024.0), 2)
                avail_ram_gb = round(_to_float(parts[2]) / (1024.0 * 1024.0), 2)
        elif ln.startswith("SHM_KB:"):
            nums = ln.split(":", 1)[1].split()
            if len(nums) >= 2:
                shm_total_gb = round(_to_float(nums[0]) / (1024.0 * 1024.0), 2)
                shm_avail_gb = round(_to_float(nums[1]) / (1024.0 * 1024.0), 2)
        elif ln.startswith("DISK_KB:"):
            disk_avail_gb = round(_to_float(ln.split(":", 1)[1]) / (1024.0 * 1024.0), 2)
        elif ln.startswith("NUMACTL_MODE:"):
            numactl_mode = ln.split(":", 1)[1].strip() or "none"
        elif ln.startswith("RTT_MS:"):
            val = _to_float_opt(ln.split(":", 1)[1])
            if val is not None and val >= 0:
                rtts.append(val)

    enriched_gpus = [
        GpuInfo(
            index=g.index,
            name=g.name,
            memory_mib=g.memory_mib,
            pci_bus_id=g.pci_bus_id,
            driver_version=g.driver_version,
            numa_node=numa_by_idx.get(g.index, 0),
        )
        for g in gpus
    ]
    effective_cache_gb = compute_dynamic_cache_gb(
        shm_total_gb,
        resolved_cfg.total_workers,
        requested_gb=(resolved_cfg.cache_gb_per_gpu if resolved_cfg.cache_gb_explicit else None),
    )

    numa_summary = ", ".join(f"GPU{g.index}->NUMA{g.numa_node}" for g in enriched_gpus)
    LOG.info("  NUMA topology : %s (numactl=%s)", numa_summary, numactl_mode)
    LOG.info(
        "  Memory/Disk   : RAM %.1f/%.1f GiB avail | /dev/shm %.1f/%.1f GiB avail | disk %.1f GiB free",
        avail_ram_gb,
        total_ram_gb,
        shm_avail_gb,
        shm_total_gb,
        disk_avail_gb,
    )
    if resolved_cfg.cache_gb_explicit and effective_cache_gb < resolved_cfg.cache_gb_per_gpu:
        LOG.warning(
            "  Auto-capped explicit GIZLANG_AI_GB from %d -> %d GiB/worker (%d%% of %.1f GiB /dev/shm across %d workers).",
            resolved_cfg.cache_gb_per_gpu,
            effective_cache_gb,
            DEFAULT_CACHE_SHM_PERCENT,
            shm_total_gb,
            resolved_cfg.total_workers,
        )
    else:
        LOG.info(
            "  Cache budget  : GIZLANG_AI_GB=%d GiB/worker (%d GiB total across %d workers on %.1f GiB /dev/shm)",
            effective_cache_gb,
            effective_cache_gb * resolved_cfg.total_workers,
            resolved_cfg.total_workers,
            shm_total_gb,
        )

    if not rtts:
        raise DeployError(
            f"Pod cannot reach VPS FRP port {resolved_cfg.vps_host}:{resolved_cfg.frp_server_port} (0/5 TCP connects succeeded)."
        )
    LOG.info(
        "  VPS TCP RTT   : %s:%d -> %d/5 ok (min=%.1fms avg=%.1fms max=%.1fms)",
        resolved_cfg.vps_host,
        resolved_cfg.frp_server_port,
        len(rtts),
        min(rtts),
        sum(rtts) / len(rtts),
        max(rtts),
    )

    return PodPreflightReport(
        gpus=enriched_gpus,
        total_ram_gb=total_ram_gb,
        avail_ram_gb=avail_ram_gb,
        shm_total_gb=shm_total_gb,
        shm_avail_gb=shm_avail_gb,
        disk_avail_gb=disk_avail_gb,
        effective_cache_gb=effective_cache_gb,
        rtt_samples_ms=rtts,
        existing_giz_pids=existing_giz_pids,
        numactl_mode=numactl_mode,
        resolved_cfg=resolved_cfg,
    )


def install_giz_and_download_model(
    pod: SshSession,
    preflight: PodPreflightReport,
) -> None:
    """
    Step 3: Install gizlang (`unset PROFILE`, `--profile ai --yes --no-modify-path`,
    symlink `/opt/giz-ai/bin/giz`) + download `frpc v0.61.1` IN PARALLEL, install
    aria2/numactl, parallel-download model, and enforce SHA-256.
    """
    LOG.info(
        "[STEP 3/6] Installing gizlang + frpc v%s in parallel (+ aria2/numactl) and downloading %s...",
        DEFAULT_FRPC_VERSION,
        DEFAULT_MODEL_REPO,
    )

    pod.run(
        build_pod_bootstrap_install_cmd(frpc_version=DEFAULT_FRPC_VERSION),
        timeout=300.0,
        stream_output=True,
    )

    # Check if model is already intact
    rc_sha, _, _ = pod.run(
        f"test -f {shlex.quote(DEFAULT_MODEL_DIR + '/SHA256SUMS.txt')} && "
        f"cd {shlex.quote(DEFAULT_MODEL_DIR)} && sha256sum -c SHA256SUMS.txt",
        timeout=240.0,
        check=False,
    )
    if rc_sha == 0:
        LOG.info("Model already present at %s and passed sha256sum -c SHA256SUMS.txt.", DEFAULT_MODEL_DIR)
        return

    if preflight.disk_avail_gb < 40.0:
        raise DeployError(
            f"Insufficient free disk space ({preflight.disk_avail_gb:.1f} GiB) to download "
            f"{DEFAULT_MODEL_REPO} (~33.65 GB required)."
        )

    download_script = textwrap.dedent(
        f"""\
        set -euo pipefail
        MODEL_REPO="{DEFAULT_MODEL_REPO}"
        MODEL_DIR="{DEFAULT_MODEL_DIR}"
        URL_LIST="/tmp/giz_aria2_urls.txt"
        mkdir -p "${{MODEL_DIR}}"

        python3 - <<'PYEOF'
        import json, urllib.request
        repo = {DEFAULT_MODEL_REPO!r}
        api_url = f"https://huggingface.co/api/models/{{repo}}"
        req = urllib.request.Request(api_url, headers={{"User-Agent": "gizlang-auto-deploy/1.0"}})
        with urllib.request.urlopen(req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        siblings = meta.get("siblings", [])
        if not siblings:
            raise SystemExit("HuggingFace API returned zero files for " + repo)
        lines = []
        for s in siblings:
            rf = s.get("rfilename", "").strip()
            if not rf or rf.startswith("."):
                continue
            lines.append(f"https://huggingface.co/{{repo}}/resolve/main/{{rf}}")
            lines.append(f"  out={{rf}}")
        with open("/tmp/giz_aria2_urls.txt", "w", encoding="utf-8") as fh:
            fh.write("\\n".join(lines) + "\\n")
        print(f"Queued {{len(lines)//2}} files from {{repo}}")
        PYEOF

        aria2c -i "${{URL_LIST}}" -d "${{MODEL_DIR}}" \
            -x 16 -s 16 -j 6 \
            --file-allocation=none \
            --continue=true \
            --auto-file-renaming=false \
            --max-tries=5 \
            --retry-wait=3 \
            --summary-interval=20

        cd "${{MODEL_DIR}}"
        if ! sha256sum -c SHA256SUMS.txt; then
            echo "[download] SHA256 mismatch detected; removing failed files and retrying once..."
            sha256sum -c SHA256SUMS.txt 2>/dev/null | awk -F: '/FAILED$/ {{print $1}}' | xargs -r rm -f
            aria2c -i "${{URL_LIST}}" -d "${{MODEL_DIR}}" \
                -x 16 -s 16 -j 6 \
                --file-allocation=none \
                --continue=true \
                --auto-file-renaming=false \
                --max-tries=5 \
                --retry-wait=3
            sha256sum -c SHA256SUMS.txt
        fi
        rm -f "${{URL_LIST}}"
        echo "ALL_SHA256_OK"
        """
    )
    pod.run(download_script, timeout=1800.0, stream_output=True)
    LOG.info("Model downloaded and verified 100%% via sha256sum -c SHA256SUMS.txt.")


def persist_pod_tune_cache_and_sync(
    pod: SshSession,
    *,
    sync_fs: bool = False,
) -> str:
    """Copy any generated `.tune` files to persistent `/opt/giz-ai/tune/` on disk."""
    _, out, _ = pod.run(
        build_persist_tune_cmd(sync_fs=sync_fs),
        timeout=30.0,
    )
    summary = out.strip().splitlines()[-1] if out.strip() else "PERSISTENT_TUNE_COPIED=0"
    LOG.info("Persistent tune cache sync (%s): %s", DEFAULT_PERSISTENT_TUNE_DIR, summary)
    return summary


def launch_gizlang_dp_workers(
    pod: SshSession,
    cfg: DeployConfig,
    preflight: PodPreflightReport,
    giz_api_key: str,
) -> None:
    """
    Step 4: Write API key (chmod 600), prepare /dev/shm/giz-cache + shared weights
    symlink, persist /root/onstart.sh (chmod 755, bash -n verified), run ordered boot
    (DP=8: GPU 0 first + .tune persist -> GPUs 1..N-1; DP=16: CUDA MPS + ALL Slot a
    ready:true + .tune persist -> ALL Slot b ready:true), verify all workers pass
    /health (ready:true) + /v1/models and run 1 coding smoke test on GPU 0.
    """
    LOG.info(
        "[STEP 4/6] Launching DP=%d (%dx%d) NUMA/taskset-pinned Gizlang workers "
        "(slots=%d, queue=%d, kv=%s, rows=%d, fuse=%s, drafts=%d, ctx=%d, GIZLANG_AI_GB=%d)...",
        cfg.total_workers,
        cfg.gpus,
        cfg.workers_per_gpu,
        cfg.slots,
        cfg.queue,
        cfg.kv,
        cfg.rows,
        cfg.fuse,
        cfg.drafts,
        cfg.context,
        preflight.effective_cache_gb,
    )

    # Write API key strictly over SFTP / stdin pipe (chmod 600, never echoed in shell command)
    pod.write_text(DEFAULT_API_KEY_POD_PATH, giz_api_key + "\n", mode=0o600)

    # Write permanent idempotent /opt/giz-ai/launch_gpu.sh & /root/onstart.sh and syntax-check both with bash -n
    launch_gpu_content = generate_launch_gpu_sh(cfg, preflight.effective_cache_gb)
    pod.write_text(f"{DEFAULT_GIZ_INSTALL_DIR}/launch_gpu.sh", launch_gpu_content, mode=0o755)
    pod.run(f"bash -n {DEFAULT_GIZ_INSTALL_DIR}/launch_gpu.sh", timeout=15.0)
    LOG.info("Wrote permanent %s/launch_gpu.sh (0755, bash -n OK).", DEFAULT_GIZ_INSTALL_DIR)

    onstart_content = generate_onstart_sh(cfg, preflight.effective_cache_gb)
    pod.write_text("/root/onstart.sh", onstart_content, mode=0o755)
    pod.run("bash -n /root/onstart.sh", timeout=15.0)
    LOG.info("Wrote permanent /root/onstart.sh (0755, bash -n OK).")

    # Stop any pre-existing giz/gizlang workers cleanly so all workers launch with uniform config
    if preflight.existing_giz_pids:
        pod.run(
            "pkill -f 'giz(lang)?[[:space:]].*serve' || true; sleep 2; pkill -9 -f 'giz(lang)?[[:space:]].*serve' || true",
            timeout=30.0,
            check=False,
        )

    # Execute /root/onstart.sh with HOME, GIZ_YES=1 exported & PROFILE unset
    pod.run(
        'unset PROFILE; export HOME="${HOME:-/root}" GIZ_YES=1 && bash /root/onstart.sh',
        timeout=720.0 if cfg.workers_per_gpu >= 2 else 600.0,
        stream_output=True,
    )

    # Verify all worker ports /health (ready != false) + /v1/models (HTTP 200) + 1 coding smoke test on GPU 0
    verify_py = textwrap.dedent(
        f"""\
        import json, time, urllib.request

        api_key = open({DEFAULT_API_KEY_POD_PATH!r}, encoding="utf-8").read().strip()
        ports = {list(cfg.local_gpu_ports)!r}
        model_id = {DEFAULT_MODEL_REPO!r}

        for p in ports:
            # GET /health (enforce HTTP 200 and ready != false)
            with urllib.request.urlopen(f"http://127.0.0.1:{{p}}/health", timeout=10) as r:
                if r.status != 200:
                    raise SystemExit(f"Port {{p}} /health returned HTTP {{r.status}}")
                hraw = r.read().decode("utf-8", errors="replace").strip()
                if hraw.startswith("{{"):
                    try:
                        hbody = json.loads(hraw)
                    except Exception:
                        hbody = {{}}
                    if isinstance(hbody, dict) and hbody.get("ready") is False:
                        raise SystemExit(f"Port {{p}} /health reported ready=false: {{hbody}}")
            # GET /v1/models (Bearer auth)
            req = urllib.request.Request(
                f"http://127.0.0.1:{{p}}/v1/models",
                headers={{"Authorization": f"Bearer {{api_key}}"}},
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status != 200:
                    raise SystemExit(f"Port {{p}} /v1/models returned HTTP {{r.status}}")
                body = json.loads(r.read().decode("utf-8"))
                ids = [m.get("id") for m in body.get("data", [])]
                if model_id not in ids:
                    raise SystemExit(f"Port {{p}} /v1/models missing {{model_id}}: {{ids}}")

        # Coding smoke test on GPU 0 (127.0.0.1:30001)
        payload = json.dumps({{
            "model": model_id,
            "temperature": 0,
            "max_tokens": 96,
            "messages": [
                {{"role": "user", "content": "Write a Python function `def add(a, b):` that returns a + b. Output code only."}}
            ],
        }}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{{ports[0]}}/v1/chat/completions",
            data=payload,
            method="POST",
            headers={{
                "Authorization": f"Bearer {{api_key}}",
                "Content-Type": "application/json",
            }},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60) as r:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if r.status != 200:
                raise SystemExit(f"GPU 0 coding smoke test returned HTTP {{r.status}}")
            resp = json.loads(r.read().decode("utf-8"))
        content = resp["choices"][0]["message"].get("content", "")
        if "def add" not in content:
            raise SystemExit(f"GPU 0 coding smoke test unexpected output: {{content[:200]!r}}")
        print(json.dumps({{
            "healthy_workers": len(ports),
            "smoke_ms": round(elapsed_ms, 1),
            "usage": resp.get("usage", {{}}),
        }}))
        """
    )
    _, ver_out, _ = pod.run(
        f"python3 - <<'PYEOF'\n{verify_py}\nPYEOF",
        timeout=120.0,
    )
    summary = json.loads(ver_out.strip().splitlines()[-1])
    LOG.info(
        "Verified %d/%d workers HTTP 200 (/health ready & /v1/models) + GPU 0 coding smoke test PASSED (%.1f ms).",
        summary["healthy_workers"],
        cfg.total_workers,
        summary["smoke_ms"],
    )

    # Persist any `.tune` files generated during warmup or first inference to `/opt/giz-ai/tune/`
    persist_pod_tune_cache_and_sync(pod, sync_fs=False)


def ensure_pod_frpc_binary(
    pod: SshSession,
    vps: SshSession,
    *,
    version: str = DEFAULT_FRPC_VERSION,
) -> str:
    """
    Ensure `/opt/frp/frpc` (v0.61.1) is installed and verified directly on the
    GPU pod via fast GitHub download (`curl -fSL --connect-timeout 15 --max-time 60`).

    ONLY if GitHub download fails on the pod, falls back to chunked VPS -> Pod
    transfer with a strict 60s socket timeout.
    """
    rc_dl, out_dl, err_dl = pod.run(
        build_pod_frpc_download_cmd(version=version),
        timeout=90.0,
        check=False,
    )
    if rc_dl == 0:
        last_line = (out_dl.strip().splitlines()[-1] if out_dl.strip() else "OK")
        LOG.info("Pod /opt/frp/frpc ready via direct pod GitHub download: %s", last_line)
        return "pod-github"

    snippet = REDACTOR.redact((err_dl or out_dl).strip())[-300:]
    LOG.warning(
        "Direct GitHub download of frpc v%s failed on pod (rc=%d: %s); "
        "falling back to chunked VPS -> Pod transfer (strict %.0fs socket timeout)...",
        version,
        rc_dl,
        snippet,
        DEFAULT_SFTP_TIMEOUT_SEC,
    )
    frpc_bytes = vps.read_bytes(
        DEFAULT_VPS_FRPC_BIN_PATH,
        timeout=DEFAULT_SFTP_TIMEOUT_SEC,
    )
    if len(frpc_bytes) < 1_000_000 or not frpc_bytes.startswith(b"\x7fELF"):
        raise DeployError(
            f"VPS {DEFAULT_VPS_FRPC_BIN_PATH} does not look like a valid Linux ELF binary "
            f"(size={len(frpc_bytes)} bytes)."
        )
    frpc_sha = hashlib.sha256(frpc_bytes).hexdigest()[:12]
    LOG.info(
        "Uploading fallback frpc binary (%.2f MB, sha256=%s...) to pod /opt/frp/frpc...",
        len(frpc_bytes) / (1024 * 1024),
        frpc_sha,
    )
    pod.write_bytes(
        "/opt/frp/frpc",
        frpc_bytes,
        mode=0o755,
        timeout=DEFAULT_SFTP_TIMEOUT_SEC,
    )
    _, ver_out, _ = pod.run("/opt/frp/frpc --version", timeout=15.0)
    LOG.info("Verified fallback pod /opt/frp/frpc --version: %s", ver_out.strip())
    return "vps-fallback"


def wire_tls_frp_and_verify_vps_ports(
    pod: SshSession,
    vps: SshSession,
    cfg: DeployConfig,
    frp_token: str,
) -> None:
    """
    Step 5: Ensure frpc v0.61.1 directly on pod (GitHub first, chunked VPS fallback),
    write frpc.toml (0600) & flock run_frpc.sh (0755), start supervisor, verify all
    worker + SSH proxies registered, and verify all VPS loopback ports return HTTP 200.
    """
    LOG.info(
        "[STEP 5/6] Wiring direct TLS FRP (%s, poolCount=%d: %s -> VPS %s, SSH :22 -> VPS :%d)...",
        cfg.proxy_prefix,
        cfg.pool_count,
        format_port_ranges(cfg.local_gpu_ports),
        format_port_ranges(cfg.remote_gpu_ports),
        cfg.ssh_remote_port,
    )

    ensure_pod_frpc_binary(pod, vps, version=DEFAULT_FRPC_VERSION)

    # Write /opt/frp/frpc.toml (0600) & /opt/frp/run_frpc.sh (0755)
    frpc_toml = generate_frpc_toml(
        vps_host=cfg.vps_host,
        frp_server_port=cfg.frp_server_port,
        frp_token=frp_token,
        cfg=cfg,
    )
    pod.write_text("/opt/frp/frpc.toml", frpc_toml, mode=0o600)
    pod.write_text("/opt/frp/run_frpc.sh", generate_run_frpc_sh(), mode=0o755)
    pod.run("bash -n /opt/frp/run_frpc.sh", timeout=15.0)

    # Restart frpc cleanly and record log offset so we only inspect fresh registrations
    pod.run(
        textwrap.dedent(
            """\
            pkill -f '/opt/frp/run_frpc.sh' || true
            pkill -x frpc || true
            sleep 1
            rm -f /var/run/frpc.lock
            : > /var/log/frpc.log
            if command -v setsid >/dev/null 2>&1; then
                (setsid /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)
            else
                (nohup /opt/frp/run_frpc.sh </dev/null >/dev/null 2>&1 &)
            fi
            """
        ),
        timeout=30.0,
    )

    # Wait up to 35s for all worker + SSH proxy names to report `start proxy success`
    expected_proxies = list(cfg.all_proxy_names)
    wait_frp_py = textwrap.dedent(
        f"""\
        import time
        expected = {expected_proxies!r}
        deadline = time.monotonic() + 35.0
        while time.monotonic() < deadline:
            try:
                log_txt = open("/var/log/frpc.log", encoding="utf-8", errors="replace").read()
            except OSError:
                log_txt = ""
            ok = [p for p in expected if f"[{{p}}] start proxy success" in log_txt]
            if len(ok) == len(expected):
                print(f"ALL_PROXIES_OK {{len(ok)}}/{{len(expected)}}")
                raise SystemExit(0)
            time.sleep(1.0)
        missing = [p for p in expected if f"[{{p}}] start proxy success" not in log_txt]
        raise SystemExit(f"FRP proxies missing after 35s: {{missing}} | log tail: {{log_txt[-600:]}}")
        """
    )
    pod.run(f"python3 - <<'PYEOF'\n{wait_frp_py}\nPYEOF", timeout=45.0)
    LOG.info("All %d/%d FRP proxies registered cleanly on frps.", len(expected_proxies), len(expected_proxies))

    # Verify every VPS loopback worker port returns HTTP 200 on /health & /v1/models
    vps_verify_py = textwrap.dedent(
        f"""\
        import json, socket, urllib.request

        api_key = open({DEFAULT_VPS_API_KEY_PATH!r}, encoding="utf-8").read().strip()
        ports = {list(cfg.remote_gpu_ports)!r}
        ssh_port = {cfg.ssh_remote_port}

        for p in ports:
            with urllib.request.urlopen(f"http://127.0.0.1:{{p}}/health", timeout=15) as r:
                if r.status != 200:
                    raise SystemExit(f"VPS 127.0.0.1:{{p}}/health -> HTTP {{r.status}}")
                hraw = r.read().decode("utf-8", errors="replace").strip()
                if hraw.startswith("{{"):
                    try:
                        hbody = json.loads(hraw)
                    except Exception:
                        hbody = {{}}
                    if isinstance(hbody, dict) and hbody.get("ready") is False:
                        raise SystemExit(f"VPS 127.0.0.1:{{p}}/health reported ready=false: {{hbody}}")
            req = urllib.request.Request(
                f"http://127.0.0.1:{{p}}/v1/models",
                headers={{"Authorization": f"Bearer {{api_key}}"}},
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                if r.status != 200:
                    raise SystemExit(f"VPS 127.0.0.1:{{p}}/v1/models -> HTTP {{r.status}}")

        with socket.create_connection(("127.0.0.1", ssh_port), timeout=10) as s:
            banner = s.recv(64).decode("utf-8", errors="replace").strip()
        print(json.dumps({{"vps_worker_ports_ok": len(ports), "ssh_banner": banner}}))
        """
    )
    _, vps_out, _ = vps.run(f"python3 - <<'PYEOF'\n{vps_verify_py}\nPYEOF", timeout=120.0)
    vps_res = json.loads(vps_out.strip().splitlines()[-1])
    LOG.info(
        "VPS loopback verification PASSED: %d/%d worker ports HTTP 200, SSH tunnel :%d (%s).",
        vps_res["vps_worker_ports_ok"],
        cfg.total_workers,
        cfg.ssh_remote_port,
        vps_res["ssh_banner"],
    )


def execute_vps_cutover_and_bidder(
    vps: SshSession,
    cfg: DeployConfig,
    inst: VastInstanceInfo,
) -> None:
    """Step 6: Execute VPS cutover & bidder update (primary) or backup channel upsert (backup)."""
    remote_ports_csv = ",".join(str(p) for p in cfg.remote_gpu_ports)
    remote_ports_summary = format_port_ranges(cfg.remote_gpu_ports)

    if cfg.skip_cutover:
        flag_label = "--stop-after-stage" if cfg.stop_after_stage else "--skip-cutover"
        LOG.info("[STEP 6/6] Skipping VPS cutover & bidder update (%s).", flag_label)
        LOG.info(
            "Pod #%d is staged and verified on VPS ports %s (DP=%d, SSH :%d, prefix '%s').",
            inst.instance_id,
            remote_ports_summary,
            cfg.total_workers,
            cfg.ssh_remote_port,
            cfg.proxy_prefix,
        )
        if cfg.role == "primary":
            LOG.info(
                "Staged backend port list for later cutover (%d backends, --overload-delta %d): %s",
                cfg.total_workers,
                cfg.overload_delta,
                remote_ports_csv,
            )
        return

    if cfg.role == "primary":
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        LOG.info(
            "[STEP 6/6] Executing primary VPS cutover (DP=%d, ports %s, --overload-delta %d) & updating %s...",
            cfg.total_workers,
            remote_ports_summary,
            cfg.overload_delta,
            DEFAULT_VPS_BIDDER_SERVICE,
        )

        # For DP=8 (workers_per_gpu == 1), run legacy cutover script if present on VPS first,
        # then enforce exact backends + --overload-delta and disable legacy bypass channels #2/#3.
        # For DP=16 (workers_per_gpu == 2), patch sglang-sticky-proxy.service directly with all 16 ports
        # (30031..30038 + 30051..30058) + --overload-delta 5 and disable legacy bypass channels #2/#3.
        if cfg.workers_per_gpu == 1:
            rc_has_cutover, _, _ = vps.run(
                f"test -x {shlex.quote(DEFAULT_VPS_CUTOVER_SCRIPT)}",
                timeout=10.0,
                check=False,
            )
            if rc_has_cutover == 0:
                vps.run(
                    f"{shlex.quote(DEFAULT_VPS_CUTOVER_SCRIPT)} --ports {shlex.quote(remote_ports_csv)}",
                    timeout=180.0,
                    stream_output=True,
                )

        # Patch /etc/systemd/system/sglang-sticky-proxy.service cleanly for all remote_gpu_ports + --overload-delta
        existing_proxy_unit: str | None = None
        rc_proxy, out_proxy, _ = vps.run(
            f"cat {shlex.quote(DEFAULT_VPS_STICKY_PROXY_SERVICE)}",
            timeout=15.0,
            check=False,
        )
        if rc_proxy == 0 and out_proxy.strip():
            existing_proxy_unit = out_proxy

        new_proxy_unit = patch_sticky_proxy_unit_content(
            existing_proxy_unit,
            remote_gpu_ports=cfg.remote_gpu_ports,
            overload_delta=cfg.overload_delta,
            api_key_file=DEFAULT_VPS_API_KEY_PATH,
        )
        if existing_proxy_unit != new_proxy_unit:
            vps.run(
                f"test -f {shlex.quote(DEFAULT_VPS_STICKY_PROXY_SERVICE)} && "
                f"cp -a {shlex.quote(DEFAULT_VPS_STICKY_PROXY_SERVICE)} "
                f"{shlex.quote(DEFAULT_VPS_STICKY_PROXY_SERVICE + '.bak.' + ts)} || true",
                timeout=20.0,
            )
            vps.write_text(DEFAULT_VPS_STICKY_PROXY_SERVICE, new_proxy_unit, mode=0o644)
            vps.run(
                "systemctl daemon-reload && systemctl enable sglang-sticky-proxy.service && "
                "systemctl restart sglang-sticky-proxy.service && "
                "systemctl is-active sglang-sticky-proxy.service",
                timeout=45.0,
            )
            LOG.info(
                "Updated %s -> %d backends (%s, --overload-delta %d).",
                DEFAULT_VPS_STICKY_PROXY_SERVICE,
                cfg.total_workers,
                remote_ports_summary,
                cfg.overload_delta,
            )

        # Disable legacy direct-GPU bypass Channels #2/#3 (status=2, abilities.enabled=0)
        # so all traffic flows cleanly through Channel #4 (:30000 sticky proxy) without hammering GPU 0/1.
        disable_legacy_py = build_disable_legacy_bypass_channels_script(
            db_path=DEFAULT_VPS_NEWAPI_DB,
            legacy_channel_ids=LEGACY_BYPASS_CHANNEL_IDS,
            proxy_channel_id=STICKY_PROXY_CHANNEL_ID,
        )
        _, disable_out, _ = vps.run(
            f"python3 - <<'PYEOF'\n{disable_legacy_py}\nPYEOF",
            timeout=45.0,
        )
        LOG.info(
            "Disabled legacy bypass Channels #2/#3 (Channel #4 sticky proxy active): %s",
            disable_out.strip().splitlines()[-1],
        )

        # Read existing bidder unit (if present) to preserve WorkingDirectory/EnvironmentFile/-i key path
        existing_unit: str | None = None
        rc_unit, out_unit, _ = vps.run(
            f"cat {shlex.quote(DEFAULT_VPS_BIDDER_SERVICE)}",
            timeout=15.0,
            check=False,
        )
        if rc_unit == 0 and out_unit.strip():
            existing_unit = out_unit

        vps_pod_key = detect_vps_ssh_key_from_unit(existing_unit)
        bounds = compute_bidder_bounds(
            min_bid=inst.min_bid,
            dph_base=inst.dph_base,
            max_price=cfg.max_price,
            max_price_explicit=cfg.max_price_explicit,
        )
        recovery_cmd = build_recovery_ssh_cmd(
            ssh_remote_port=cfg.ssh_remote_port,
            direct_host=inst.public_ipaddr or None,
            direct_port=inst.direct_ssh_port,
            proxy_host=inst.ssh_host or None,
            proxy_port=inst.ssh_port,
            vps_pod_key_path=vps_pod_key,
        )
        new_unit = patch_bidder_unit_content(
            existing_unit,
            instance_id=inst.instance_id,
            remote_gpu_ports=cfg.remote_gpu_ports,
            bounds=bounds,
            recovery_ssh_cmd=recovery_cmd,
            state_file=DEFAULT_VPS_BIDDER_STATE,
        )

        vps.run(
            f"test -f {shlex.quote(DEFAULT_VPS_BIDDER_SERVICE)} && "
            f"cp -a {shlex.quote(DEFAULT_VPS_BIDDER_SERVICE)} {shlex.quote(DEFAULT_VPS_BIDDER_SERVICE + '.bak.' + ts)} || true; "
            f"test -f {shlex.quote(DEFAULT_VPS_BIDDER_STATE)} && "
            f"mv {shlex.quote(DEFAULT_VPS_BIDDER_STATE)} {shlex.quote(DEFAULT_VPS_BIDDER_STATE + '.bak.' + ts)} || true",
            timeout=20.0,
        )
        vps.write_text(DEFAULT_VPS_BIDDER_SERVICE, new_unit, mode=0o644)
        vps.run(
            "systemctl daemon-reload && systemctl enable vast-dynamic-bidder-pod4.service && "
            "systemctl restart vast-dynamic-bidder-pod4.service && "
            "systemctl is-active vast-dynamic-bidder-pod4.service",
            timeout=45.0,
        )
        LOG.info(
            "Updated vast-dynamic-bidder-pod4.service -> instance #%d (%d ports, idle=$%.2f active=$%.2f peak=$%.2f max=$%.2f).",
            inst.instance_id,
            cfg.total_workers,
            bounds["idle_bid"],
            bounds["active_bid"],
            bounds["peak_bid"],
            bounds["max_bid"],
        )

        # Verify sticky proxy :30000/healthz (all N workers healthy) and public PUBLIC_API_URL/v1/messages
        post_verify_py = textwrap.dedent(
            f"""\
            import json, sqlite3, time, urllib.request

            # 1. Poll :30000/healthz up to 20s until all {cfg.total_workers}/{cfg.total_workers} backends are healthy
            expected_total = {cfg.total_workers}
            deadline = time.monotonic() + 20.0
            last_hz = None
            last_err = None
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen("http://127.0.0.1:30000/healthz", timeout=10) as r:
                        hz = json.loads(r.read().decode("utf-8"))
                    last_hz = hz
                    healthy = hz.get("healthy_backends", hz.get("healthy", 0))
                    total = hz.get("total_backends", hz.get("total", 0))
                    if healthy == expected_total and total == expected_total:
                        break
                except Exception as exc:
                    last_err = exc
                time.sleep(1.0)
            else:
                raise SystemExit(f":30000/healthz mismatch after 20s (expected {{expected_total}}/{{expected_total}}): last={{last_hz}} err={{last_err}}")

            # 2. Public /v1/messages smoke test using active token read strictly in memory on VPS
            public_url = {cfg.public_api_url!r}.rstrip("/") + "/v1/messages"
            conn = sqlite3.connect(f"file:{DEFAULT_VPS_NEWAPI_DB}?mode=ro", uri=True, timeout=5.0)
            row = conn.execute(
                "SELECT key FROM tokens WHERE status = 1 AND (expired_time = -1 OR expired_time > strftime('%s','now')) ORDER BY id ASC LIMIT 1"
            ).fetchone()
            conn.close()
            if not row or not row[0]:
                print(json.dumps({{"healthz": f"{{healthy}}/{{total}}", "public_check": "skipped_no_active_token"}}))
                raise SystemExit(0)

            token = str(row[0]).strip()
            if not token.startswith("sk-"):
                token = "sk-" + token
            payload = json.dumps({{
                "model": {DEFAULT_MODEL_REPO!r},
                "max_tokens": 16,
                "messages": [{{"role": "user", "content": "Reply with OK only."}}],
            }}).encode("utf-8")
            req = urllib.request.Request(
                public_url,
                data=payload,
                method="POST",
                headers={{
                    "x-api-key": token,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                }},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=45) as r:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if r.status != 200:
                    raise SystemExit(f"Public {{public_url}} returned HTTP {{r.status}}")
                body = json.loads(r.read().decode("utf-8"))
            print(json.dumps({{
                "healthz": f"{{healthy}}/{{total}}",
                "public_http": 200,
                "public_ms": round(elapsed_ms, 1),
                "stop_reason": body.get("stop_reason", ""),
            }}))
            """
        )
        _, post_out, _ = vps.run(f"python3 - <<'PYEOF'\n{post_verify_py}\nPYEOF", timeout=90.0)
        LOG.info("Post-cutover verification PASSED: %s", post_out.strip().splitlines()[-1])
        return

    # Role == "backup": upsert backup channel WITHOUT touching primary #2/#3/#4 or bidder!
    LOG.info(
        "[STEP 6/6] Upserting new-api backup channel '%s' (priority=15, type=63, http://127.0.0.1:%d)...",
        DEFAULT_BACKUP_CHANNEL_NAME,
        cfg.base_remote_port,
    )
    upsert_py = build_backup_channel_upsert_script(
        remote_port=cfg.base_remote_port,
        channel_name=DEFAULT_BACKUP_CHANNEL_NAME,
        db_path=DEFAULT_VPS_NEWAPI_DB,
        api_key_file=DEFAULT_VPS_API_KEY_PATH,
    )
    _, upsert_out, _ = vps.run(f"python3 - <<'PYEOF'\n{upsert_py}\nPYEOF", timeout=60.0)
    LOG.info("SQLite backup channel upsert: %s", upsert_out.strip().splitlines()[-1])

    vps.run("systemctl restart new-api.service && systemctl is-active new-api.service", timeout=45.0)
    vps.run(
        f"curl -fsS --max-time 10 http://127.0.0.1:{cfg.base_remote_port}/health >/dev/null && "
        f"echo BACKUP_PORT_{cfg.base_remote_port}_OK",
        timeout=20.0,
    )
    LOG.info(
        "Backup failover channel active on http://127.0.0.1:%d (primary DP=8 channels & bidder untouched).",
        cfg.base_remote_port,
    )


# =============================================================================
# Main Entrypoint
# =============================================================================


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _configure_stdio_and_logging(args.log_level)

    # Interactive menu fallback when neither --instance-id nor --auto-rent provided
    if args.instance_id is None and not args.auto_rent:
        if args.dry_run and not sys.stdin.isatty():
            args.auto_rent = True
        else:
            try:
                args = run_interactive_menu(args)
            except SystemExit as exc:
                return int(exc.code or 0)
            except ValueError as exc:
                LOG.error("%s", exc)
                return 2

    # Load .env.deploy.local into a copy of os.environ (process env takes precedence)
    script_dir = Path(__file__).resolve().parent
    env_path = (
        Path(args.env_file).expanduser().resolve()
        if args.env_file.strip()
        else (script_dir / ".env.deploy.local")
    )
    merged_env = dict(os.environ)
    load_dotenv_file(env_path, merged_env)

    try:
        cfg = resolve_deploy_config(args, merged_env)
        warnings = validate_deploy_config(cfg, require_live_credentials=not cfg.dry_run)
    except ValueError as exc:
        LOG.error("Configuration error: %s", exc)
        return 2

    # Register local secrets with log redactor
    REDACTOR.add(cfg.vast_api_key)
    REDACTOR.add(cfg.vps_password)

    # Offline-safe dry-run: zero network/API/SSH calls
    if cfg.dry_run:
        print(format_dry_run_plan(cfg, warnings))
        return 0

    try:
        vast = VastApiClient(api_key=cfg.vast_api_key, api_base=cfg.vast_api_base)
        inst, cfg = acquire_pod_instance(vast, cfg)

        vps_auth_key = cfg.vps_ssh_key if (cfg.vps_ssh_key and not _is_placeholder_secret(cfg.vps_ssh_key)) else None
        vps_auth_pwd = None if vps_auth_key else cfg.vps_password

        with SshSession(
            host=cfg.vps_host,
            port=cfg.vps_port,
            username=cfg.vps_user,
            password=vps_auth_pwd,
            key_path=vps_auth_key,
            label="vps",
        ) as vps:
            frp_token, giz_api_key = fetch_vps_secrets(vps)

            pod, connected_host, connected_port = connect_to_pod_with_retry(
                vast=vast,
                inst=inst,
                pod_key_path=cfg.pod_ssh_key_path,
            )
            try:
                preflight = run_pod_preflight(pod, cfg)
                if preflight.resolved_cfg is not None:
                    cfg = preflight.resolved_cfg
                install_giz_and_download_model(pod, preflight)
                launch_gizlang_dp_workers(pod, cfg, preflight, giz_api_key)
                wire_tls_frp_and_verify_vps_ports(pod, vps, cfg, frp_token)
                if cfg.stop_after_stage:
                    persist_pod_tune_cache_and_sync(pod, sync_fs=True)
            finally:
                pod.close()

            execute_vps_cutover_and_bidder(vps, cfg, inst)

        if cfg.stop_after_stage:
            LOG.info(
                "[STEP 6/6] Stopping staged Vast.ai instance #%d (--stop-after-stage) to sit as warm backup...",
                inst.instance_id,
            )
            vast.stop_instance(inst.instance_id)
            stopped_info = vast.wait_for_stopped(inst.instance_id)
            if stopped_info.intended_status != "stopped":
                raise DeployError(
                    f"Failed to verify stop for instance #{inst.instance_id}: "
                    f"intended_status={stopped_info.intended_status!r}"
                )
            LOG.info(
                "WARM BACKUP STAGED & STOPPED: Pod #%d (%dx %s, DP=%d, intended_status=%s, actual_status=%s). "
                "Set backup_instance_id=%d in /opt/vast-failover/config.json on VPS.",
                inst.instance_id,
                cfg.gpus,
                inst.gpu_name,
                cfg.total_workers,
                stopped_info.intended_status,
                stopped_info.actual_status or "?",
                inst.instance_id,
            )
            return 0

        LOG.info(
            "DEPLOYMENT COMPLETE: Pod #%d (%dx %s, DP=%d, role=%s, SSH=%s:%d, VPS ports=%s, SSH FRP=:%d).",
            inst.instance_id,
            cfg.gpus,
            inst.gpu_name,
            cfg.total_workers,
            cfg.role,
            connected_host,
            connected_port,
            format_port_ranges(cfg.remote_gpu_ports),
            cfg.ssh_remote_port,
        )
        return 0

    except KeyboardInterrupt:
        LOG.error("Interrupted by user.")
        return 130
    except DeployError as exc:
        LOG.error("Deployment failed: %s", REDACTOR.redact(str(exc)))
        return 1
    except Exception as exc:
        LOG.exception("Unexpected error: %s", REDACTOR.redact(str(exc)))
        return 1


if __name__ == "__main__":
    sys.exit(main())
