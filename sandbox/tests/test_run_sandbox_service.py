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

"""Starting the reward sandbox from a clone of this example.

The service used to refuse to start unless the tree carried a DEPLOYED_REV
marker written by an internal deployment script that is not part of this
example. A clone therefore could not start the sandbox at all, which is the
only source of reward for the whole RL run.

Naming the running revision is still worth doing, but it belongs to the server
(layers/server_args.py decides what an unmarked tree means, and zmq_server logs
it). This script must not hold a second, stricter copy of that rule.
"""
import os
import subprocess
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "run_sandbox_service.sh"
SERVICE_SRC = Path(__file__).resolve().parent.parent / "service"


def run(**env):
    """Run the script in dry-run mode; returns (output, exit code, published?)."""
    with tempfile.TemporaryDirectory() as tmp:
        addr_file = Path(tmp) / "sandbox_addr.txt"
        base = {"DRY_RUN": "1", "ROOT": tmp, "ADDR_FILE": str(addr_file)}
        proc = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True,
                              env={**os.environ, **base, **env})
        run.published = addr_file.exists()
        return proc.stdout + proc.stderr, proc.returncode


def test_a_clone_can_start_the_sandbox_without_a_deployment_marker():
    """The example ships its own sandbox source; nothing deploys it here."""
    out, code = run()
    assert code == 0, out
    assert "DEPLOYED_REV" not in out, out


def test_it_serves_the_source_that_ships_with_the_example():
    out, code = run()
    assert code == 0, out
    assert str(SERVICE_SRC) in out, out


def test_it_runs_the_server_over_every_card_by_default():
    out, code = run()
    assert "run_server.py" in out, out
    assert "--devices 0 1 2 3 4 5 6 7" in out, out
    assert "--backend ascend" in out, out


def test_it_publishes_no_address_until_the_server_is_actually_up():
    """run_grpo_triton.sh stops waiting the moment the address file appears, so
    publishing one for a server that was never started sends a whole run at a
    sandbox that does not exist and scores every rollout a transport failure."""
    out, code = run()
    assert code == 0, out
    assert run.published is False, out


def test_an_explicit_source_tree_is_honoured(tmp_path):
    (tmp_path / "run_server.py").write_text("")
    out, code = run(SRC=str(tmp_path))
    assert code == 0, out
    assert str(tmp_path) in out, out


def test_it_refuses_a_source_tree_that_has_no_server():
    """A wrong SRC must fail loudly, not start and serve nothing."""
    with tempfile.TemporaryDirectory() as empty:
        out, code = run(SRC=empty)
    assert code != 0, out
    assert "run_server.py" in out, out


def test_the_server_replaces_the_shell_rather_than_running_under_it():
    """The script is a pod's entrypoint. Started as a child of bash, the server
    never sees the SIGTERM that bash gets on pod shutdown, so it keeps its
    worker pool - and its cards - until the kernel kills it. Two of these
    overlapping on one node made every evaluation fail with a null CANN
    context, four seconds in, for reasons nothing in the log explained.
    """
    source = SCRIPT.read_text(encoding="utf-8")
    assert "exec python3 run_server.py" in source, \
        "the server must exec, so signals reach it directly"


def test_the_address_is_handed_to_the_server_not_written_here():
    """Only the server knows when the address is dialable: it binds after the
    warm pool is up. Written here, the file appeared tens of seconds early and
    the trainer - which stops waiting the moment it exists - dialled a port
    nothing was listening on."""
    out, code = run()
    assert code == 0, out
    assert "--addr-file" in out, out
    assert "--advertise-host" in out, out


def test_preview_preserves_an_existing_service_address(tmp_path):
    address = tmp_path / "address"
    address.write_text("live")
    _, code = run(ADDR_FILE=str(address))
    assert code == 0 and address.read_text() == "live"


def test_launchers_do_not_remove_shared_worktrees():
    for path in [SCRIPT, SERVICE_SRC / "ascend_bench/stress_entry.sh"]:
        source = path.read_text()
        assert 'rm -rf "$LOCAL"' not in source
        assert "mktemp -d" in source
