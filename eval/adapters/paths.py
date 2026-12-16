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

"""Where the evaluation tools find the code and the artefacts they need.

Two kinds of path meet here and they resolve differently.

Code that ships with this example - the sandbox client, the reward function -
is located from this file's own path, so a clone works wherever it is unpacked.

Artefacts that one process writes and another reads - the sandbox address -
live under the working directory the whole run shares, named by ROOT. The shell
scripts read the same variable, so the trainer, the sandbox and the evaluator
agree on one location without any of them hard-coding it.
"""
import os
from pathlib import Path

EXAMPLE_ROOT = Path(__file__).resolve().parent.parent.parent

SANDBOX_SRC = EXAMPLE_ROOT / "sandbox" / "service"
REWARD_SRC = EXAMPLE_ROOT / "reward"

DEFAULT_ROOT = "/workspace/triton_rl"


def default_addr_file() -> Path:
    """The address the sandbox publishes, under the shared working directory.

    Read at call time, not at import: a caller may set ROOT before invoking a
    tool, and a value frozen at import would silently ignore it.
    """
    return Path(os.environ.get("ROOT", DEFAULT_ROOT)) / "rl" / "sandbox_addr.txt"
