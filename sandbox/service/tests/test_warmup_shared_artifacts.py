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

"""Tests for start-up warmup of kernel-independent artifacts (plan D5)."""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.templates.device_backend import AscendBackend, CudaBackend  # noqa: E402


def test_cuda_warmup_is_a_noop():
    """The CUDA path has no shared artifacts to build."""
    assert CudaBackend().warmup_shared_artifacts() is None


def test_ascend_backend_exposes_warmup():
    assert callable(AscendBackend().warmup_shared_artifacts)


def test_warmup_kernel_defines_tl_at_module_level():
    """triton.jit reads the kernel's module globals; a kernel whose `tl` lives
    in an enclosing function fails to compile with NameError."""
    import ast

    source = (PROJECT_ROOT / "layers" / "templates" / "warmup_kernel.py").read_text()
    tree = ast.parse(source)

    toplevel_names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                toplevel_names.add(alias.asname or alias.name.split(".")[0])
    assert "triton" in toplevel_names
    assert "tl" in toplevel_names

    kernels = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert kernels, "warmup_kernel.py must define the kernel at module level"


def test_scheduler_warms_up_on_start(monkeypatch):
    """Measured: a cold Triton cache costs 24.5s of kernel-independent C++
    compilation. Without warmup the first task pays it, and under concurrency
    every eval subprocess pays it separately."""
    from layers.templates import device_backend

    calls = []

    class FakeBackend:
        name = "fake"
        visible_devices_env = "FAKE_VISIBLE"

        def is_available(self):
            return True

        def list_devices(self):
            return []

        def validate_device(self, device_id):
            return None

        def resolve_arch(self, arch):
            return "fake-arch"

        def needs_precompile(self, code):
            return False

        def warmup_shared_artifacts(self):
            calls.append("warmed")

    monkeypatch.setattr(device_backend, "_BACKENDS",
                        {**device_backend._BACKENDS, "fake": FakeBackend})

    from layers.sched import TaskScheduler
    scheduler = TaskScheduler(device_ids=[], max_queue_size=1, backend="fake")
    try:
        assert calls == ["warmed"], "scheduler must warm up shared artifacts once"
    finally:
        scheduler.cpucc_pool.shutdown()


def test_warmup_failure_does_not_block_startup(monkeypatch, caplog):
    """A warmup failure costs latency on the first task, not availability -- it
    must not take the whole service down."""
    from layers.templates import device_backend

    class ExplodingBackend:
        name = "boom"
        visible_devices_env = "BOOM_VISIBLE"

        def is_available(self):
            return True

        def list_devices(self):
            return []

        def validate_device(self, device_id):
            return None

        def resolve_arch(self, arch):
            return "boom-arch"

        def needs_precompile(self, code):
            return False

        def warmup_shared_artifacts(self):
            raise RuntimeError("no device yet")

    monkeypatch.setattr(device_backend, "_BACKENDS",
                        {**device_backend._BACKENDS, "boom": ExplodingBackend})

    from layers.sched import TaskScheduler
    scheduler = TaskScheduler(device_ids=[], max_queue_size=1, backend="boom")
    try:
        assert scheduler.backend.name == "boom"
    finally:
        scheduler.cpucc_pool.shutdown()


def test_shared_cache_dir_is_stable_across_tasks(temp_codespace):
    """Every task must land in the same Triton cache, or the kernel-independent
    artifacts get rebuilt per task and nothing is ever reused."""
    from layers.persist import PersistLayer

    layer = PersistLayer(codespace_root=temp_codespace)
    assert layer.get_shared_cache_dir() == layer.get_shared_cache_dir()
    assert Path(layer.get_shared_cache_dir()).is_dir()
    # and it is distinct from the per-content CUDA build dirs
    assert layer.get_shared_cache_dir() != layer.get_build_dir_by_content("code")


def test_server_points_triton_cache_at_the_shared_dir(temp_codespace, monkeypatch):
    from layers.templates import device_backend

    class FakeBackend:
        name = "fake"
        visible_devices_env = "FAKE_VISIBLE"

        def is_available(self):
            return True

        def list_devices(self):
            return []

        def validate_device(self, device_id):
            return None

        def resolve_arch(self, arch):
            return "fake-arch"

        def needs_precompile(self, code):
            return False

        def warmup_shared_artifacts(self):
            return None

    monkeypatch.setattr(device_backend, "_BACKENDS",
                        {**device_backend._BACKENDS, "fake": FakeBackend})
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)

    from layers.zmq_server import ZMQTritonBenchServer
    import os

    server = ZMQTritonBenchServer(port=15999, device_ids=[],
                                  codespace_root=temp_codespace, backend="fake")
    try:
        assert os.environ["TRITON_CACHE_DIR"] == server.persist_layer.get_shared_cache_dir()
    finally:
        server.scheduler.cpucc_pool.shutdown()
