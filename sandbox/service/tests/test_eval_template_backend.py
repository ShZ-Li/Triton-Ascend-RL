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

"""Tests for the backend-driven eval subprocess (plan phase 2).

The eval template runs as a standalone script from the codespace, so these
tests exercise it the way the scheduler does: through the files PersistLayer
lays down, without importing the layers package into the subprocess.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.persist import PersistLayer  # noqa: E402

TEMPLATE = PROJECT_ROOT / "layers" / "templates" / "eval_template.py"


def test_persist_layer_copies_backend_next_to_template(temp_codespace):
    """Without this the eval subprocess cannot import the backend at all."""
    PersistLayer(codespace_root=temp_codespace)
    root = Path(temp_codespace)

    assert (root / "eval_template.py").exists()
    assert (root / "device_backend.py").exists(), \
        "device_backend.py must sit next to eval_template.py in the codespace"
    assert (root / "warmup_kernel.py").exists(), \
        "warmup_kernel.py is loaded by path from next to device_backend.py"


def test_copied_backend_is_importable_standalone(temp_codespace):
    """The codespace copy must import with only its own directory on sys.path."""
    PersistLayer(codespace_root=temp_codespace)
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); import device_backend; "
         "print(sorted(device_backend._BACKENDS))",
         temp_codespace],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "ascend" in result.stdout and "cuda" in result.stdout


def test_eval_template_has_no_hardcoded_cuda_calls():
    """Device handling must go through the backend, not torch.cuda directly."""
    source = TEMPLATE.read_text()
    tree = ast.parse(source)

    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
            # matches torch.cuda.<something>
            if (isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "torch"
                    and node.value.attr == "cuda"):
                offenders.append(f"torch.cuda.{node.attr} (line {node.lineno})")
    assert not offenders, f"eval_template must not call torch.cuda directly: {offenders}"


def test_eval_template_imports_backend_without_package():
    """It is copied out of the repo, so it must import device_backend flat."""
    source = TEMPLATE.read_text()
    tree = ast.parse(source)
    imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    backend_imports = [n for n in imports if (n.module or "") == "device_backend"]
    assert backend_imports, "eval_template must import from device_backend"
    for node in backend_imports:
        assert node.level == 0, "relative import breaks the standalone copy"


def test_eval_template_supports_serve_mode():
    """--serve is what makes pooling possible: import everything, announce
    readiness, then wait for a card assignment on stdin."""
    source = TEMPLATE.read_text()
    tree = ast.parse(source)

    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "serve" in source, "eval_template must offer a serve mode"

    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "serve_forever" in funcs, f"missing serve_forever, has {sorted(funcs)}"


def test_serve_mode_defers_device_setup():
    """A warm worker must not touch a device before it is given one: doing so
    pins visibility and defeats late assignment."""
    source = TEMPLATE.read_text()
    tree = ast.parse(source)

    serve = next(n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == "serve_forever")
    body_src = ast.get_source_segment(source, serve) or ""

    # readiness is announced before the task is read, and the device is only
    # touched inside run_evaluation, which comes after
    ready_at = body_src.index("READY_MARKER")
    read_at = body_src.index("sys.stdin.readline")
    run_at = body_src.index("run_evaluation")
    assert ready_at < read_at < run_at, \
        "serve_forever must announce readiness, then read the task, then run"

    # and it must not bind a device itself
    assert "setup_device" not in body_src, \
        "serve_forever must not touch a device before one is assigned"


def test_serve_mode_exits_without_interpreter_teardown():
    """The caller releases the card only after the worker exits, so a slow
    teardown lands inside the occupancy window. Measured: waiting for a normal
    exit cost ~8s per task with torch_npu loaded."""
    source = TEMPLATE.read_text()
    tree = ast.parse(source)

    serve = next(n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == "serve_forever")
    body = ast.get_source_segment(source, serve) or ""

    assert "os._exit" in body, "serve mode must exit without interpreter teardown"
    assert body.index("run_evaluation") < body.index("os._exit"), \
        "the result must be produced before exiting"
    assert body.index("flush") < body.index("os._exit"), \
        "output must be flushed before a hard exit"
