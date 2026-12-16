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

"""Tests for the --backend CLI plumbing (plan phase 5)."""
import argparse
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.server_args import ServerArgs  # noqa: E402


def _parse(argv):
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    return ServerArgs.from_cli_args(parser.parse_args(argv))


def test_backend_defaults_to_auto():
    assert _parse([]).backend == "auto"


def test_backend_accepts_cuda_and_ascend():
    assert _parse(["--backend", "cuda"]).backend == "cuda"
    assert _parse(["--backend", "ascend"]).backend == "ascend"


def test_backend_rejects_unknown_value():
    with pytest.raises(SystemExit):
        _parse(["--backend", "rocm"])


def test_gpu_arch_accepts_ascend_soc_name():
    """--gpu-arch is backend-neutral: CUDA capability or Ascend soc name."""
    assert _parse(["--gpu-arch", "Ascend910B3"]).gpu_arch == "Ascend910B3"
    assert _parse(["--gpu-arch", "8.0"]).gpu_arch == "8.0"


def test_devices_are_passed_through_unchanged():
    args = _parse(["--devices", "0", "3", "--backend", "ascend"])
    assert args.device_ids == ["0", "3"]
