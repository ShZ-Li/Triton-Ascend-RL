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

"""Where the evaluation tools look for the code they import.

The sandbox client and the reward function ship with this example, so their
location is known from this file's own path. They used to default to an absolute
path under a working directory that only existed on the cluster this was
developed on, which made `python3 eval/screen_npu.py` fail in a fresh clone
with an import error pointing at a directory the user had never heard of.

Run-time artefacts are different: the address file is written by whichever pod
runs the sandbox and read by another, so it lives under the shared working
directory and is driven by ROOT - the same variable the shell scripts use.
"""
import os
import sys
from pathlib import Path

ADAPTERS = Path(__file__).resolve().parent.parent
if str(ADAPTERS) not in sys.path:
    sys.path.insert(0, str(ADAPTERS))

from adapters.paths import (  # noqa: E402
    EXAMPLE_ROOT, REWARD_SRC, SANDBOX_SRC, default_addr_file,
)


def test_the_sandbox_client_ships_with_the_example():
    assert (SANDBOX_SRC / "client.py").is_file(), SANDBOX_SRC
    assert (SANDBOX_SRC / "run_server.py").is_file(), SANDBOX_SRC


def test_the_reward_function_ships_with_the_example():
    assert (REWARD_SRC / "sandbox_reward.py").is_file(), REWARD_SRC


def test_both_are_inside_this_clone_not_on_some_other_machine():
    for path in (SANDBOX_SRC, REWARD_SRC):
        assert EXAMPLE_ROOT in path.parents or path.parent == EXAMPLE_ROOT, path


def test_the_address_file_follows_the_working_directory():
    """The sandbox publishes it under $ROOT/rl; the trainer and the evaluator
    both read it from there. One variable drives all three."""
    os.environ["ROOT"] = "/some/work/dir"
    try:
        assert default_addr_file() == Path("/some/work/dir/rl/sandbox_addr.txt")
    finally:
        del os.environ["ROOT"]


def test_the_address_file_has_a_default_when_root_is_unset():
    os.environ.pop("ROOT", None)
    assert default_addr_file().name == "sandbox_addr.txt"
