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

"""When the sandbox's address becomes visible to the trainer.

Pods get dynamic addresses and a BATCH job has no DNS name, so the sandbox
writes its own address to a file on the shared filesystem and the trainer waits
for that file to appear. The trainer stops waiting the moment it exists.

The launch script used to write it, one line before starting the server. The
server needs to bring up a warm worker pool over eight cards before it binds -
tens of seconds - so for that whole window the file pointed at a port nothing
was listening on. Every request in it failed with ConnectionRefusedError, which
for a training run means every rollout in the first steps scores a transport
failure rather than its kernel.

The server binds after the pool is up, so the server is the only thing that
knows when the address is true. It publishes it.
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.server_args import ServerArgs, parse_server_args  # noqa: E402
from layers.zmq_server import publish_address  # noqa: E402


def test_the_published_address_is_the_one_a_client_can_dial(tmp_path):
    target = tmp_path / "sandbox_addr.txt"
    addr = publish_address(target, "192.0.2.10", 20111)
    assert addr == "tcp://192.0.2.10:20111"
    assert target.read_text(encoding="utf-8").strip() == addr


def test_publishing_creates_the_directory_the_trainer_watches(tmp_path):
    target = tmp_path / "rl" / "sandbox_addr.txt"
    publish_address(target, "10.0.0.1", 5555)
    assert target.is_file()


def test_nothing_is_published_without_a_file_to_publish_to():
    assert publish_address(None, "10.0.0.1", 5555) is None


def test_nothing_is_published_without_a_host_to_advertise(tmp_path):
    """A half-known address is worse than none: it would be dialled."""
    target = tmp_path / "sandbox_addr.txt"
    assert publish_address(target, None, 5555) is None
    assert not target.exists()


def test_the_server_takes_both_from_the_command_line():
    args = parse_server_args([
        "--backend", "ascend", "--port", "20111",
        "--addr-file", "/work/rl/sandbox_addr.txt",
        "--advertise-host", "192.0.2.10",
    ])
    assert args.addr_file == "/work/rl/sandbox_addr.txt"
    assert args.advertise_host == "192.0.2.10"


def test_both_are_optional_so_a_local_run_needs_neither():
    args = parse_server_args(["--backend", "ascend"])
    assert args.addr_file is None
    assert args.advertise_host is None
