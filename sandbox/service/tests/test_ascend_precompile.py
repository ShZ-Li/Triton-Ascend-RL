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

"""Tests for off-device precompilation on the Ascend backend.

Triton compiles on first launch, using a signature derived from the actual
arguments - so a submission's kernels cannot be compiled from the source alone.
But the task's own code will tell us, if we run its forward on CPU tensors with
every Triton launch turned into a warmup: the kernel gets compiled with the
right signature and nothing is launched, so no device is touched.

Measured on Ascend910B3: precompiling costs 2.01s off-device, after which the
real run's first call drops from 2.038s to 0.239s - a full cache hit.
"""
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.templates.device_backend import AscendBackend, CudaBackend  # noqa: E402

TRITON_TASK = '''
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    tl.store(out_ptr + off, tl.load(x_ptr + off, mask=m) + tl.load(y_ptr + off, mask=m), mask=m)

class ModelNew(nn.Module):
    def forward(self, a, b):
        out = torch.empty_like(a)
        add_kernel[(4,)](a, b, out, out.numel(), BLOCK=1024)
        return out
'''

PURE_TORCH = '''
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, a, b):
        return a + b
'''

CUDA_EXTENSION = '''
from torch.utils.cpp_extension import load_inline
ext = load_inline(name="x", cuda_sources="__global__ void k(){}", functions=["k"])
'''


def test_ascend_precompiles_triton_kernels():
    """A submission with a Triton kernel is worth compiling off-device."""
    assert AscendBackend().needs_precompile(TRITON_TASK) is True


def test_ascend_skips_code_without_kernels():
    """Nothing to compile ahead of time; the eval run is all there is."""
    assert AscendBackend().needs_precompile(PURE_TORCH) is False


def test_ascend_ignores_cuda_extensions():
    """load_inline is a CUDA concept and cannot be built for an NPU."""
    assert AscendBackend().needs_precompile(CUDA_EXTENSION) is False


def test_cuda_backend_precompile_rules_are_unchanged():
    backend = CudaBackend()
    assert backend.needs_precompile(CUDA_EXTENSION) is True
    assert backend.needs_precompile(TRITON_TASK) is False


def test_precompile_env_points_at_the_shared_cache():
    env = AscendBackend().compile_env(arch="Ascend910B3", build_dir="/tmp/shared")
    assert env["TRITON_CACHE_DIR"] == "/tmp/shared"


def test_precompile_script_is_standalone_and_device_free():
    """It runs in a worker that must never touch a card, and is copied into the
    codespace alongside the backend."""
    import ast

    path = PROJECT_ROOT / "layers" / "templates" / "precompile_task.py"
    assert path.exists(), "precompile_task.py must exist"

    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in ("torch", "triton", "torch_npu"), \
                    f"top-level accelerator import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import breaks the standalone copy"

    source = path.read_text()
    # the two device queries that must be stubbed for warmup to proceed
    assert "get_current_device" in source
    assert "get_current_stream" in source
    # visibility must be cleared so the worker cannot occupy a card
    assert "ASCEND_RT_VISIBLE_DEVICES" in source


def test_precompile_reports_failure_instead_of_raising(tmp_path):
    """Precompilation is an optimisation: if it fails the task must still run,
    just paying the compile on the device."""
    from layers.templates.precompile_task import precompile_task

    result = precompile_task(
        torch_code="def get_inputs(): raise RuntimeError('boom')",
        triton_code=TRITON_TASK,
        triton_class="ModelNew",
        cache_dir=str(tmp_path),
        workdir=str(tmp_path / "work"),
    )
    assert result["ok"] is False
    assert "error" in result


def test_compile_pool_size_can_be_overridden(monkeypatch):
    """Precompilation is the throughput ceiling once compiling leaves the card,
    so the pool has to be tunable per machine."""
    from layers.precompile import get_default_workers

    monkeypatch.setenv("TBENCH_COMPILE_WORKERS", "40")
    assert get_default_workers("ascend") == 40
    assert get_default_workers("cuda") == 40
    monkeypatch.delenv("TBENCH_COMPILE_WORKERS")


def test_ascend_pool_is_sized_from_measured_core_use(monkeypatch):
    """A Triton compile is single-threaded (measured 1.02 cores), so the pool
    follows the core budget rather than a guessed constant.

    The core count is pinned to an 8-card node's quota: on a small laptop
    both formulas hit their floor together and the comparison says nothing."""
    from layers import precompile
    from layers.precompile import get_default_workers

    monkeypatch.delenv("TBENCH_COMPILE_WORKERS", raising=False)
    monkeypatch.setattr(precompile, "_cpu_count", lambda: 104)

    ascend = get_default_workers("ascend")
    cuda = get_default_workers("cuda")
    assert 2 <= ascend <= 64, ascend
    assert ascend < cuda, f"ascend {ascend} should stay below cuda {cuda}"


def test_cpu_count_respects_the_cgroup_quota(monkeypatch, tmp_path):
    """Containers report the host's cores through sched_getaffinity while the
    cgroup quota is what is enforced - 192 vs 104 on that node."""
    from layers import precompile

    v1_dir = tmp_path / "cpu"
    v1_dir.mkdir()
    (v1_dir / "cpu.cfs_quota_us").write_text("10400000")
    (v1_dir / "cpu.cfs_period_us").write_text("100000")

    real_open = open

    def fake_open(path, *args, **kwargs):
        mapping = {
            "/sys/fs/cgroup/cpu.max": tmp_path / "missing",
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": v1_dir / "cpu.cfs_quota_us",
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us": v1_dir / "cpu.cfs_period_us",
        }
        if path in mapping:
            return real_open(mapping[path], *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(192)),
                        raising=False)
    assert precompile._cpu_count() == 104


def test_compile_kernel_signature_is_the_same_for_both_backends():
    """Both take the two sources plus the class; the backend decides what it
    needs. A mismatch here silently fed triton code in as torch code."""
    import inspect

    ascend = inspect.signature(AscendBackend.compile_kernel)
    cuda = inspect.signature(CudaBackend.compile_kernel)
    assert list(ascend.parameters) == list(cuda.parameters)
    assert list(ascend.parameters) == [
        "self", "torch_code", "triton_code", "triton_class", "build_dir", "arch"]


def test_concurrent_precompiles_do_not_share_paths(tmp_path):
    """Two different submissions must not write to the same source file.

    They used to share _precompile_src/pc_triton_mod.py, so concurrent tasks
    overwrote each other and a reused pool worker re-imported the previous
    task's module from sys.modules - some kernels were compiled repeatedly and
    others never were.
    """
    from layers.templates.precompile_task import precompile_task

    cache = str(tmp_path / "cache")
    # Both fail (no torch here or no kernel launched); what matters is where
    # they wrote their sources.
    for marker in ("alpha", "beta"):
        precompile_task(
            torch_code=f"# {marker}\ndef get_inputs(): return []",
            triton_code=f"# {marker}\nclass ModelNew: pass",
            triton_class="ModelNew",
            cache_dir=cache,
        )

    src_root = Path(cache) / "_precompile_src"
    if not src_root.exists():
        pytest.skip("precompile did not get far enough to write sources")

    per_task_dirs = [d for d in src_root.iterdir() if d.is_dir()]
    assert len(per_task_dirs) == 2, \
        f"each submission needs its own directory, got {[d.name for d in per_task_dirs]}"

    module_names = {f.stem for d in per_task_dirs for f in d.glob("pc_triton_*.py")}
    assert len(module_names) == 2, f"module names must be unique too: {module_names}"


def test_prewarm_task_holds_its_worker():
    """A prewarm task that returns instantly can be served by the same few
    workers repeatedly, leaving the rest unstarted - they then import torch on
    a real task's critical path. Measured: precompilation averaged 20.51s
    against 1-2s of actual compile work."""
    import inspect

    from layers.precompile import _worker_prewarm

    source = inspect.getsource(_worker_prewarm)
    assert "sleep" in source, "prewarm must occupy the worker, not return at once"
    assert "import torch" in source


def test_compile_workers_limit_thread_pools():
    """torch sizes its thread pools from nproc, which reports the host's cores
    inside a container (192) rather than the cgroup quota (104). Without a cap,
    a dozen worker processes open thousands of threads and contend - measured
    compile time went from 2.07s isolated to 9-12s under load."""
    import inspect

    from layers.precompile import _hide_devices

    source = inspect.getsource(_hide_devices)
    assert "OMP_NUM_THREADS" in source


def test_precompile_runs_from_a_local_workdir(tmp_path, monkeypatch):
    """The compile must not inherit a working directory on a network mount.

    bishengir-compile is spawned by Triton and inherits the caller's cwd,
    where it resolves paths and drops scratch files. With the repo on the shared filesystem
    that is a FUSE round-trip per lookup, and concurrent compiles serialise on
    it: measured 2.6s each with a local cwd against 11.6s at 8-way and 22.0s
    at 16-way from the repo directory - the compilers sat in D state on
    d_wait_lookup. The cwd must therefore be the task's own workdir.
    """
    from layers.templates.precompile_task import precompile_task

    cache = str(tmp_path / "cache")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    monkeypatch.chdir(outside)

    seen = []
    torch_code = (
        "import os\n"
        f"open({str(tmp_path / 'cwd.txt')!r}, 'w').write(os.getcwd())\n"
        "def get_inputs(): return []\n"
    )
    precompile_task(
        torch_code=torch_code,
        triton_code="class ModelNew: pass",
        triton_class="ModelNew",
        cache_dir=cache,
    )
    seen.append((tmp_path / "cwd.txt").read_text()
                if (tmp_path / "cwd.txt").exists() else None)

    if seen[0] is None:
        pytest.skip("precompile did not get as far as importing the module")
    assert Path(seen[0]).resolve() != outside.resolve(), \
        "compile ran from the caller's cwd, which may be a network mount"
    assert str(Path(cache).resolve()) in str(Path(seen[0]).resolve()), \
        f"compile should run inside its own workdir under the cache, got {seen[0]}"


def test_precompile_restores_the_caller_cwd(tmp_path, monkeypatch):
    """Pool workers are reused, so a leaked chdir would follow the next task."""
    from layers.templates.precompile_task import precompile_task

    outside = tmp_path / "caller"
    outside.mkdir()
    monkeypatch.chdir(outside)

    precompile_task(
        torch_code="def get_inputs(): return []",
        triton_code="class ModelNew: pass",
        triton_class="ModelNew",
        cache_dir=str(tmp_path / "cache"),
    )
    assert Path(os.getcwd()).resolve() == outside.resolve()
