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
Precompilation Pool - manages CUDA kernel precompilation tasks.

cpucc = CPU + Compute Capability
        - Compilation tasks run on CPU
        - Target GPU architecture (compute capability)

Key optimisation (inspired by KernelBench):
  Setting TORCH_CUDA_ARCH_LIST before exec() allows load_inline to
  compile without querying GPU, making the whole subprocess CPU-only.
"""

import os
import logging
import asyncio
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Optional
from pathlib import Path

if multiprocessing.get_start_method(allow_none=True) != 'spawn':
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Worker count
# ---------------------------------------------------------------------------

def _cpu_count() -> int:
    """Cores this process may actually use.

    In a container sched_getaffinity reports the host's cores while the cgroup
    quota is what is enforced - on an 8-card node that is 192 versus the
    104 actually requested - so sizing pools by affinity oversubscribes by ~2x
    and the work just gets throttled.
    """
    # cgroup v2
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            return max(1, int(int(quota) // int(period)))
    except (OSError, ValueError):
        pass

    # cgroup v1
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            quota = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = int(f.read())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass

    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 8


def get_default_workers(backend_name: str = "cuda") -> int:
    """Compile worker count.

    Each ``load_inline`` compilation typically has 2-3 ninja jobs
    (.cu + .cpp + link).  With ``MAX_JOBS=2`` per worker, each worker
    uses ~2 CPU cores at peak.  We can safely run many workers::

        workers ≈ cpu_count * 0.6   (leave headroom for eval + OS)

    Clamped to [2, 200].

    The Ascend backend is different: each worker imports torch to precompile
    Triton kernels (~7.5s and several hundred MB apiece), and the work is one
    Python process per task rather than a fan-out of ninja jobs. Sizing that
    like nvcc compilation would spawn scores of torch processes for no gain,
    so it is capped far lower.
    """
    override = os.environ.get("TBENCH_COMPILE_WORKERS")
    if override:
        # Precompilation is the throughput ceiling once compiling leaves the
        # card, so the pool is worth tuning per machine: each ascend worker
        # costs a torch import in RAM, and too few of them makes tasks queue.
        return max(1, int(override))

    cpus = _cpu_count()
    if backend_name == "ascend":
        # A Triton compile is single-threaded: measured 1.02 cores on average
        # (1.05s CPU over 1.02s wall). So the pool is bounded by cores, not by
        # a guessed constant - half the quota, leaving the rest for the eval
        # workers and the server itself. Each worker also holds a torch import
        # in RAM (~1GB), which the 64 cap keeps in check.
        return max(2, min(64, cpus // 2))
    # nvcc fans out: each load_inline build runs MAX_JOBS ninja jobs.
    return max(2, min(200, int(cpus * 0.6)))


def get_max_jobs_per_worker(num_workers: int) -> int:
    """ninja MAX_JOBS per worker.

    Each load_inline build has 2-3 steps; setting MAX_JOBS=2 lets
    .cu and .cpp compile in parallel within each worker.
    """
    return 2


# ---------------------------------------------------------------------------
# CPUCCPool
# ---------------------------------------------------------------------------

class CPUCCPool:
    """CPU compilation pool.

    Accepts a ``gpu_arch`` string (e.g. ``"8.0"``) which is forwarded to
    every compilation worker via ``TORCH_CUDA_ARCH_LIST`` so that
    ``load_inline`` never needs to query a GPU at compile time.

    Only the CUDA backend uses this pool: on Ascend a kernel compiles in 2.0s
    on the device itself, so ``AscendBackend.needs_precompile`` is always False
    and no work reaches here (see docs/ascend_env_facts.md).
    """

    def __init__(self, gpu_arch: str = "auto", backend=None):
        if backend is None:
            from .templates.device_backend import get_backend
            backend = get_backend("auto")
        self.backend = backend
        self.max_workers = get_default_workers(backend.name)
        self.max_jobs = get_max_jobs_per_worker(self.max_workers)
        self.gpu_arch = backend.resolve_arch(gpu_arch)
        # Workers must never be able to take a card: compilation is supposed to
        # happen off-device, and an initialised accelerator here would defeat
        # the whole point.
        self.pool = ProcessPoolExecutor(max_workers=self.max_workers,
                                        initializer=_hide_devices,
                                        initargs=(backend.visible_devices_env,))

        self.stats = {
            "total": 0,
            "active": 0,
            "success": 0,
            "failed": 0,
        }

        logger.info(
            f"CPUCCPool initialized: {self.max_workers} workers × "
            f"MAX_JOBS={self.max_jobs} (total≈{self.max_workers * self.max_jobs} jobs), "
            f"gpu_arch={self.gpu_arch}"
        )

    async def compile(self, torch_code: str, build_dir: str,
                      triton_code: str = "", triton_class: str = "ModelNew") -> None:
        """Precompile a submission off-device. torch_code supplies get_inputs,
        triton_code the kernels; the backend picks what it needs."""
        self.stats["active"] += 1
        try:
            logger.info(f"Starting compilation to {build_dir}")
            loop = asyncio.get_event_loop()
            report = await loop.run_in_executor(
                self.pool,
                _compile_in_worker,
                self.backend.name,
                torch_code,
                triton_code,
                triton_class,
                build_dir,
                self.gpu_arch,
                self.max_jobs,
            )
            logger.info(
                f"PRECOMPILE import_s={report.get('import_s')} "
                f"preloaded={report.get('torch_preloaded')} "
                f"compile_s={report.get('compile_s')} ok={report.get('ok')}")
            if not report.get("ok"):
                raise RuntimeError(report.get("error", "precompilation failed"))
            self.stats["success"] += 1
            self.stats["total"] += 1
            logger.info(f"Compilation succeeded: {build_dir}")
        except Exception as e:
            self.stats["failed"] += 1
            self.stats["total"] += 1
            if isinstance(e, BrokenProcessPool):
                self._replace_broken_pool()
            logger.error(f"Compilation failed: {e}")
            raise
        finally:
            self.stats["active"] -= 1

    def _replace_broken_pool(self) -> None:
        """Build a fresh executor after a worker death poisoned the old one.

        ProcessPoolExecutor offers no way back: once any child dies abruptly every
        later submit raises BrokenProcessPool, so precompilation stays dead for the
        lifetime of the server, every kernel falls back to compiling on the device,
        and the admission queue stops draining. Two RL reward sandboxes were lost to
        this, the second within an hour of being restarted.

        The submission that hit it is still lost - the caller compiles on-device as
        it already does for any precompile failure - but the next one gets a working
        pool instead of joining a queue that no longer moves.
        """
        broken, self.pool = self.pool, ProcessPoolExecutor(
            max_workers=self.max_workers,
            initializer=_hide_devices,
            initargs=(self.backend.visible_devices_env,))
        broken.shutdown(wait=False)
        logger.error("compile pool was broken by a worker death; replaced it")

    async def prewarm(self):
        """Force every worker to exist and pay its torch import up front.

        ProcessPoolExecutor creates workers lazily, so without this the first
        task to need precompilation waits ~7.5s for a worker to import torch --
        which would show up as task latency even though no card is held.
        """
        loop = asyncio.get_event_loop()
        try:
            await asyncio.gather(*[
                loop.run_in_executor(self.pool, _worker_prewarm)
                for _ in range(self.max_workers)
            ])
            logger.info(f"Compile pool prewarmed: {self.max_workers} workers ready")
        except Exception as e:
            logger.warning(
                f"Compile pool prewarm failed ({type(e).__name__}: {e}); "
                f"the first precompilation will pay the import instead")

    def get_status(self) -> dict:
        return {
            "backend": self.backend.name,
            "max_workers": self.max_workers,
            "max_jobs_per_worker": self.max_jobs,
            "gpu_arch": self.gpu_arch,
            "active_compilations": self.stats["active"],
            "available_slots": self.max_workers - self.stats["active"],
            "total_compilations": self.stats["total"],
            "success_count": self.stats["success"],
            "failed_count": self.stats["failed"],
            "success_rate": (
                self.stats["success"] / self.stats["total"]
                if self.stats["total"] > 0
                else 0
            ),
            "utilization": (
                self.stats["active"] / self.max_workers
                if self.max_workers > 0
                else 0
            ),
        }

    def shutdown(self):
        logger.info("Shutting down compilation pool")
        self.pool.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_cuda_kernel(code: str) -> bool:
    """Deprecated shim: ask the backend instead (backend.needs_precompile)."""
    return 'load_inline' in code or 'cpp_extension.load' in code


def cache_has_so(build_dir: str) -> bool:
    """Return True if *build_dir* already contains a compiled ``.so``."""
    if not os.path.isdir(build_dir):
        return False
    for entry in os.scandir(build_dir):
        if entry.is_dir():
            for sub in os.scandir(entry.path):
                if sub.name.endswith('.so'):
                    return True
    return False


# ---------------------------------------------------------------------------
# Compilation worker (runs in subprocess via ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def _worker_prewarm(hold_seconds: float = 3.0) -> bool:
    """Import torch in a pool worker, then hold the slot briefly.

    The hold is what makes this work. A prewarm task that returns immediately
    can be executed by the same few workers over and over, leaving the rest of
    the pool unstarted - and those workers then import torch on the critical
    path of a real task. Measured with the instant version: precompilation
    averaged 20.51s against 1-2s of actual compile work.
    """
    import time

    import torch  # noqa: F401
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    try:
        import triton  # noqa: F401
    except ImportError:
        pass
    time.sleep(hold_seconds)
    return True


def _hide_devices(visible_env: str):
    """Run in each pool worker at startup: no device, and no thread storm.

    torch sizes its thread pools from nproc, which in a container reports the
    host's cores (192 here) rather than the cgroup quota (104). With a dozen
    worker processes each opening that many threads, everything contends.
    A Triton compile is single-threaded anyway - measured 1.02 cores.
    """
    import os
    os.environ[visible_env] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _compile_in_worker(backend_name: str, torch_code: str, triton_code: str,
                       triton_class: str, build_dir: str, gpu_arch: str,
                       max_jobs: int) -> dict:
    """Dispatch to the backend's compiler inside a device-free worker."""
    import os

    os.environ["MAX_JOBS"] = str(max_jobs)

    from .templates.device_backend import get_backend

    backend = get_backend(backend_name)
    return backend.compile_kernel(
        torch_code=torch_code,
        triton_code=triton_code,
        triton_class=triton_class,
        build_dir=build_dir,
        arch=gpu_arch,
    )


def _compile_cuda_kernel(
    torch_code: str, build_dir: str, gpu_arch: str, max_jobs: int = 4,
) -> None:
    """Compile a CUDA kernel in a subprocess.

    Setting ``TORCH_CUDA_ARCH_LIST`` lets ``load_inline`` compile without
    querying a GPU.  Each task has a unique content-hash *build_dir*, so
    extension-name collisions across tasks are impossible — no monkey-patch
    needed (unlike KernelBench which shares build dirs).

    ``MAX_JOBS`` controls ninja's internal parallelism per compilation so
    that ``num_workers * MAX_JOBS ≈ 80% of CPUs``.
    """
    import os

    os.makedirs(build_dir, exist_ok=True)

    os.environ["TORCH_CUDA_ARCH_LIST"] = gpu_arch
    os.environ["TORCH_USE_CUDA_DSA"] = "1"
    os.environ["MAX_JOBS"] = str(max_jobs)

    injected_code = (
        f"import os\n"
        f"os.environ['TORCH_EXTENSIONS_DIR'] = '{build_dir}'\n"
        + torch_code
    )

    context = {}
    try:
        compile(injected_code, "<string>", "exec")
        exec(injected_code, context)
    except SyntaxError as e:
        raise RuntimeError(f"Syntax error in torch code: {e}")
    except Exception as e:
        raise RuntimeError(f"Compilation failed: {e}")
