#!/usr/bin/env python3
# Copyright (c) 2026 Harbin Institute of Technology.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Server arguments data class for ZMQ Triton Bench Server
"""
import argparse
import dataclasses
from pathlib import Path
from typing import List, Optional


VALID_HACK_LEVELS = (1, 2, 3, 4)

# Written by scripts/deploy.sh into every tree it places.
DEPLOYED_REV_FILE = "DEPLOYED_REV"


def read_deployed_revision(root):
    """Which revision this tree is, as recorded when it was deployed.

    Returns a dict, or None when the tree carries no marker - which means it was
    put there by something other than scripts/deploy.sh, and the running version
    cannot be named. That is worth logging, not worth refusing to start over.

    A marker that exists but carries no revision is a different matter: it claims
    the tree is identified when it is not, so it raises. Nothing is worse than a
    version string that is confidently wrong.
    """
    marker = Path(root) / DEPLOYED_REV_FILE
    if not marker.exists():
        return None
    info = {}
    for line in marker.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        info[key.strip()] = value.strip()
    if not info.get("rev"):
        raise ValueError(
            f"{marker} exists but names no revision; the tree claims to be "
            f"identified and is not. Re-run scripts/deploy.sh.")
    info["dirty"] = info.get("dirty", "").lower() == "true"
    return info


def resolve_hack_policy(task_config, server_detect: bool, server_level: int):
    """Effective (hack_detect, hack_level) for one task.

    A task may override the server default through its `config`. Screening a
    benchmark has to switch detection off - it evaluates the reference model,
    which is built from torch operators and would be rejected as a fallback by
    the very rule that makes the check meaningful for generated kernels. Scoring
    one batch under two policies needs the same lever.

    Anything that does not ask keeps the server's policy.
    """
    cfg = task_config or {}
    detect = cfg.get("hack_detect", server_detect)
    level = cfg.get("hack_level", server_level)
    if not isinstance(level, int) or isinstance(level, bool) or level not in VALID_HACK_LEVELS:
        raise ValueError(
            f"hack_level must be one of {VALID_HACK_LEVELS}, got {level!r}")
    return bool(detect), level


@dataclasses.dataclass
class ServerArgs:
    """Server configuration arguments"""
    port: int = 5555
    device_ids: Optional[List[str]] = None
    codespace_root: Optional[str] = None
    max_queue_size: int = 50
    gpu_arch: str = "auto"
    backend: str = "auto"
    # None sizes the pool by the cards it serves; see worker_pool.warm_pool_size.
    warm_workers: Optional[int] = None
    hack_detect: bool = True
    # Strictest: reject severity >= 1. A torch fallback scores severity 4 and is
    # refused at every level, so this only adds the minor cases - but it is the
    # level the distillation and RL pipelines are described as running under, and
    # a default nobody has to remember to pass is the one that stays true.
    hack_level: int = 4
    # Where to publish the address a client should dial, once this server is
    # actually listening. Both are needed or neither is used: the file alone
    # cannot name a host, and a host with nowhere to write it reaches no one.
    addr_file: Optional[str] = None
    advertise_host: Optional[str] = None

    def __post_init__(self):
        """Process and validate arguments after initialization"""
        # Resolve codespace_root path if provided
        if self.codespace_root is not None:
            self.codespace_root = str(Path(self.codespace_root).resolve())

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):
        """Add command line arguments to parser"""
        parser.add_argument("--port", type=int, default=ServerArgs.port,
                          help="Port to bind to")
        parser.add_argument("--devices", nargs="+", dest="device_ids",
                          help="Device IDs to use (e.g., 0 1 2 or MIG-xxx)")
        parser.add_argument("--codespace", dest="codespace_root",
                          help="Root directory for persisted files")
        parser.add_argument("--max-queue", type=int, default=ServerArgs.max_queue_size,
                          dest="max_queue_size", help="Maximum number of queued tasks")
        parser.add_argument("--backend", default=ServerArgs.backend, dest="backend",
                          choices=["auto", "cuda", "ascend"],
                          help="Accelerator backend; 'auto' detects Ascend then NVIDIA")
        parser.add_argument("--warm-workers", type=int, default=ServerArgs.warm_workers,
                          dest="warm_workers",
                          help="Pre-warmed eval processes kept ready (0 disables; "
                               "default: a fixed number per card). Each has paid the "
                               "torch import before it is given a card")
        parser.add_argument("--gpu-arch", default=ServerArgs.gpu_arch, dest="gpu_arch",
                          help="Compilation arch: 'auto', CUDA arch name (Ampere) or "
                               "capability (8.0), or Ascend soc name (Ascend910B3)")
        parser.add_argument("--hack-detect", action="store_true", default=ServerArgs.hack_detect,
                          dest="hack_detect", help="Enable hack/fallback detection before eval")
        parser.add_argument("--hack-level", type=int, default=ServerArgs.hack_level,
                          dest="hack_level", choices=[1, 2, 3, 4],
                          help="Hack filter strictness: 1=loose 2=moderate 3=strict 4=strictest")
        parser.add_argument("--addr-file", dest="addr_file", default=ServerArgs.addr_file,
                          help="Write the dialable address here once listening, so a "
                               "trainer on another pod can find this one")
        parser.add_argument("--advertise-host", dest="advertise_host",
                          default=ServerArgs.advertise_host,
                          help="The host a client should dial, usually this pod's IP")

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> 'ServerArgs':
        """Create ServerArgs from parsed command line arguments"""
        kwargs = {}

        # Get all dataclass field names
        for field in dataclasses.fields(cls):
            if hasattr(args, field.name):
                kwargs[field.name] = getattr(args, field.name)

        return cls(**kwargs)


def parse_server_args(argv=None) -> ServerArgs:
    """Parse server arguments from command line"""
    parser = argparse.ArgumentParser(description="ZMQ Triton Bench Server")
    ServerArgs.add_cli_args(parser)
    raw_args = parser.parse_args(argv)
    return ServerArgs.from_cli_args(raw_args)
