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
Task evaluation module - handles the complete workflow of task execution and evaluation.
"""

import asyncio
import json
import os
import subprocess
import time
import logging
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from pathlib import Path

from .sched import TaskScheduler, TaskStatus
from .persist import PersistLayer
from .entry_parser import auto_extract_class_names, validate_class_names
from .worker_pool import kill_and_reap

logger = logging.getLogger(__name__)

# JSON extraction markers
JSON_START_MARKER = "===JSON_START==="
JSON_END_MARKER = "===JSON_END==="

# How long a quarantined card's holder is given to die before the card is taken
# out of service. Well past any driver call that is going to return at all.
RECLAIM_TIMEOUT_S = 600.0

async def take_card_or_shed(scheduler, budget_s, arrived_at,
                            clock=time.perf_counter):
    """Take a card, unless the client that asked for the work has already left.

    Run R13 ran every queued task to completion in arrival order while its
    client waited 300s, so the tail of each batch got a card after nobody was
    reading, and each of those holds delayed the next live task. Two checks
    keep that out, and neither refuses a client that is still waiting:

    - a budget already spent never reaches the queue;
    - a card won after the budget ran out goes straight back.

    Returns the canonical id to run on, or None when the client is gone.
    """
    def remaining():
        return None if budget_s is None else budget_s - (clock() - arrived_at)

    left = remaining()
    if left is not None and left <= 0:
        return None

    # The client's own deadline is the only limit on the wait: no deadline means
    # it waits for the card, and so does this.
    canonical_id = await scheduler.allocate_device(timeout=left)
    if canonical_id is None:
        return None

    # The wait is where the time goes, so the decision has to be made again on
    # the far side of it.
    left = remaining()
    if left is not None and left <= 0:
        await scheduler.release_device(canonical_id)
        return None
    return canonical_id


async def take_warm_worker(worker_pool, task_id: str):
    """Take a pre-warmed worker that is ready now, or say plainly there is none.

    A pooled worker has already paid `import torch` (~7.5s on Ascend). This
    runs with the card already held, so it never waits: waiting for a refill
    would put that startup back inside the hold, which is where the 18.34s of
    occupancy once measured for card-first came from. An empty pool means the
    task spawns on its card now.

    Both failure shapes land here. A drained-but-healthy pool raises
    TimeoutError; a pool that cannot refill returns None. eval.py used to guard
    only the first, so the second logged a STAGE line reading 0.00s as though a
    worker had been handed over - and run R12 served 72 tasks in 257s that
    way, every one of them paying the prologue on a card.
    """
    # The server builds a pool even at --warm-workers 0, so size is what tells
    # a deliberate configuration apart from a pool that has stopped working.
    if worker_pool is None or worker_pool.size <= 0:
        return None
    try:
        worker = await worker_pool.acquire(timeout=0)
    except asyncio.TimeoutError:
        worker = None
    if worker is None:
        logger.warning(
            f"Task {task_id}: no warm worker, spawning on the card - the "
            f"prologue costs ~15s of occupancy that pooling exists to remove")
    return worker


def _expired_result(task_id: str, waited: float) -> dict:
    """The verdict for work whose client stopped waiting for it."""
    return {
        "success": False,
        "expired": True,
        "error": (f"not run: the client deadline passed "
                  f"({waited:.0f}s spent in the sandbox)"),
        "task_id": task_id,
    }


async def settle_device(scheduler, canonical_id, undead_process,
                        reclaim_timeout: float = RECLAIM_TIMEOUT_S):
    """Decide where a finished task's card goes.

    The card returns to the pool only when the process that held it is gone.
    When SIGKILL has not taken effect yet - a hang inside a driver call does not
    die until the call returns - the card is quarantined instead and reclaimed
    in the background once the process really exits. Handing it out now is what
    puts gigabytes on a device that its next occupant cannot see or account for.
    """
    if not canonical_id:
        return
    if undead_process is None:
        await scheduler.release_device(canonical_id)
        return

    pid = getattr(undead_process, "pid", "?")
    scheduler.quarantine_device(
        canonical_id, f"pid {pid} survived SIGKILL and still holds the card")
    asyncio.create_task(_reclaim_when_dead(
        scheduler, canonical_id, undead_process, pid, reclaim_timeout))


async def _reclaim_when_dead(scheduler, canonical_id, process, pid,
                             timeout: float):
    """Return a quarantined card once its holder dies, or give up on it."""
    try:
        await asyncio.wait_for(process.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        scheduler.drop_device(
            canonical_id,
            f"pid {pid} was still alive {timeout:.0f}s after SIGKILL")
        return
    logger.info(f"Device {canonical_id} reclaimed: pid {pid} finally exited")
    await scheduler.release_device(canonical_id)


def extract_json_from_output(output: str) -> Optional[dict]:
    """
    从标记分隔的输出中提取 JSON 对象。

    Args:
        output: 包含标记分隔的 JSON 输出

    Returns:
        解析后的 JSON 字典，如果失败返回 None
    """
    if not output:
        return None

    start_idx = output.find(JSON_START_MARKER)
    end_idx = output.find(JSON_END_MARKER)

    if start_idx == -1 or end_idx == -1 or start_idx >= end_idx:
        return None

    json_str = output[start_idx + len(JSON_START_MARKER):end_idx].strip()

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


@dataclass
class EvaluationConfig:
    """Configuration for task evaluation"""
    num_trials: int = 5
    num_perf_trials: int = 100
    measure_performance: bool = True
    timeout: int = 300  # seconds
    torch_class: str = "VectorAdd"
    triton_class: str = "VectorAddTriton"
    skip_perf: bool = False
    seed: int = 42
    atol: float = 1e-2
    rtol: float = 1e-2
    warmup_trials: int = 3


async def execute_task(
    scheduler: TaskScheduler,
    persist_layer: PersistLayer,
    task_data: dict,
    user_task_id: Optional[str] = None,
    priority: int = 0,
    worker_pool=None,
    hack_detect: bool = False,
    hack_level: int = 2,
) -> Tuple[str, dict]:
    """
    Execute a task with evaluation.

    优化后的执行流程：
    1. 初始化阶段：生成 task_id 和 build_dir
    2. CPU 阶段：并行执行编译和持久化（不占用 GPU）
    3. GPU 阶段：分配 GPU 并执行评估（使用编译缓存）

    Args:
        scheduler: Task scheduler instance
        persist_layer: Persist layer instance
        task_data: Task data containing torch_code, triton_code, config
        user_task_id: Optional user-provided task ID
        priority: Task priority

    Returns:
        Tuple of (task_id, result)
    """
    # ========== 阶段 0：初始化 ==========
    _t_submit = time.perf_counter()
    task_id = await scheduler.submit_task(
        user_task_id=user_task_id,
        priority=priority
    )

    canonical_id = None
    worker = None
    # Set when a process that held the card outlived its kill. The card cannot
    # go back to the pool while this is not None.
    undead_process = None
    logger.info(f"STAGE {task_id} admission {time.perf_counter() - _t_submit:.2f}")

    try:
        assert "torch_code" in task_data and "triton_code" in task_data, \
            "Missing required fields: torch_code, triton_code"

        torch_code = task_data["torch_code"]
        triton_code = task_data["triton_code"]

        # Hack detection: reject fallback code before spending CPU/GPU time
        if hack_detect:
            from .hack_detect import check_for_hacks
            hack_info = check_for_hacks(torch_code, triton_code,
                                        filter_level=hack_level,
                                        backend=scheduler.backend.name)
            if hack_info:
                logger.warning(
                    f"Task {task_id}: Hack detected (types={hack_info['hack_types']}, "
                    f"severity={hack_info['severity']})"
                )
                return task_id, {
                    "success": False,
                    "error": "Hack/fallback detected in submitted code",
                    "hack_info": hack_info,
                    "task_id": task_id,
                }

        budget_s = task_data.get("deadline_s")
        if budget_s is not None and time.perf_counter() - _t_submit >= budget_s:
            logger.warning(f"Task {task_id}: dropped before the CPU phase, "
                           f"client deadline {budget_s:.0f}s already passed")
            return task_id, _expired_result(
                task_id, time.perf_counter() - _t_submit)

        from .precompile import cache_has_so
        backend = scheduler.backend

        # Class names are resolved up front: precompilation instantiates the
        # model to discover kernel signatures, so it needs them before the CPU
        # phase. Nothing here touches a device.
        torch_class = task_data.get("torch_class")
        triton_class = task_data.get("triton_class")
        if not torch_class or not triton_class:
            logger.info(f"Auto-extracting class names for task {task_id}")
            torch_class, triton_class = auto_extract_class_names(torch_code, triton_code)
        if not torch_class or not triton_class:
            raise ValueError(
                f"Failed to extract class names. "
                f"torch_class: {torch_class}, triton_class: {triton_class}. "
                f"Please provide class names explicitly or ensure code contains exactly one class definition."
            )
        is_valid, error_msg = validate_class_names(
            torch_code, triton_code, torch_class, triton_class)
        if not is_valid:
            raise ValueError(f"Class name validation failed: {error_msg}")

        needs_precompile = (backend.needs_precompile(torch_code)
                            or backend.needs_precompile(triton_code))
        precompile_code = (torch_code if backend.needs_precompile(torch_code)
                           else triton_code)
        # CUDA extensions get a content-hash dir of their own; Triton gets the
        # one shared cache, which it keys by content internally.
        build_dir = (
            persist_layer.get_build_dir_by_content(precompile_code)
            if backend.name == "cuda" and needs_precompile
            else persist_layer.get_shared_cache_dir()
        )

        # ========== 阶段 1：CPU 任务（并行执行）==========
        logger.info(f"Task {task_id}: Starting CPU phase (compile + persist)")

        # The eval subprocess must see the same compilation env the build dir was
        # produced with, otherwise it rebuilds instead of hitting the cache.
        # Build the final text before precompiling: triton's fn.cache_key folds
        # in the kernel's starting line number, so precompiling a copy without
        # this prefix would key differently and never be hit.
        torch_code_to_persist = torch_code
        triton_code_to_persist = triton_code
        if build_dir:
            compile_env = backend.compile_env(
                arch=scheduler.cpucc_pool.gpu_arch, build_dir=build_dir)
            env_inject = "import os\n" + "".join(
                f"os.environ[{k!r}] = {v!r}\n" for k, v in compile_env.items())
            torch_code_to_persist = env_inject + torch_code
            triton_code_to_persist = env_inject + triton_code

        compile_task = None
        if needs_precompile:
            if backend.name == "cuda" and cache_has_so(build_dir):
                logger.info(f"Task {task_id}: Cache hit at {build_dir}, skipping compile")
            else:
                logger.info(f"Task {task_id}: precompiling off-device ({backend.name})")
                compile_task = asyncio.create_task(
                    scheduler.precompile_kernel(
                        torch_code_to_persist, build_dir,
                        triton_code=triton_code_to_persist,
                        triton_class=triton_class)
                )
        else:
            logger.info(f"Task {task_id}: nothing to precompile")

        task_files = persist_layer.persist_task(
            task_id=task_id,
            torch_code=torch_code_to_persist,
            triton_code=triton_code_to_persist,
        )

        _t_precompile = time.perf_counter()
        if compile_task:
            try:
                await compile_task
                logger.info(f"STAGE {task_id} precompile "
                            f"{time.perf_counter() - _t_precompile:.2f}")
                logger.info(f"Task {task_id}: CPU phase completed (compilation ready)")
            except Exception as e:
                # Precompilation is an optimisation: on failure the kernel is
                # compiled during eval instead, holding the card a little longer.
                logger.warning(
                    f"Task {task_id}: precompilation failed ({type(e).__name__}: {e}); "
                    f"the eval run will compile on the device")
        else:
            logger.info(f"Task {task_id}: CPU phase completed")

        # ========== 阶段 2：GPU 任务 ==========
        logger.info(f"Task {task_id}: Starting GPU phase")

        # 2a. Take a card, unless the client has already given up.
        _t_alloc = time.perf_counter()
        canonical_id = await take_card_or_shed(scheduler, budget_s, _t_submit)
        logger.info(f"STAGE {task_id} allocate_device "
                    f"{time.perf_counter() - _t_alloc:.2f}")
        if not canonical_id:
            waited = time.perf_counter() - _t_submit
            logger.warning(f"Task {task_id}: dropped without running after "
                           f"{waited:.0f}s, client deadline {budget_s}s passed")
            return task_id, _expired_result(task_id, waited)

        # 2a-1. Then a warm worker, without waiting; see take_warm_worker.
        _t_acquire = time.perf_counter()
        worker = await take_warm_worker(worker_pool, task_id)
        if worker is not None:
            logger.info(f"STAGE {task_id} acquire_worker "
                        f"{time.perf_counter() - _t_acquire:.2f}")

        # 2b. 更新任务状态
        scheduler.update_task_status(
            task_id, TaskStatus.RUNNING, canonical_id=canonical_id
        )

        # 2c. 获取设备 ID
        device_id = scheduler.backend.extract_device_id(canonical_id)
        logger.info(f"Task {task_id} allocated device {canonical_id} (eval_id: {device_id})")

        # 2d. 解析评估配置
        config = EvaluationConfig()
        if "config" in task_data:
            for key, value in task_data["config"].items():
                if hasattr(config, key):
                    setattr(config, key, value)

        # 2e. 类名已在 CPU 阶段解析
        config.torch_class = torch_class
        config.triton_class = triton_class

        logger.info(f"Using class names: torch={config.torch_class}, triton={config.triton_class}")

        # 2f. 执行评估（使用预编译缓存）
        eval_result, undead_process = await _run_evaluation(
            task_files=task_files,
            device_id=device_id,
            config=config,
            task_id=task_id,
            worker=worker,
            worker_pool=worker_pool,
        )
        logger.info(f"Task {task_id}: GPU phase completed")

        # Update task status
        if eval_result.get("success", False):
            scheduler.update_task_status(
                task_id, TaskStatus.COMPLETED,
                canonical_id=canonical_id,
                result=eval_result
            )
        else:
            scheduler.update_task_status(
                task_id, TaskStatus.FAILED,
                canonical_id=canonical_id,
                error=eval_result.get("error", "Unknown error"),
                result=eval_result
            )

        return task_id, eval_result

    except Exception as e:
        logger.error(f"Task {task_id} failed: {e}")
        error_result = {
            "success": False,
            "error": str(e),
            "task_id": task_id
        }

        scheduler.update_task_status(
            task_id, TaskStatus.FAILED,
            canonical_id=canonical_id,
            error=str(e),
            result=error_result
        )

        return task_id, error_result

    finally:
        # Never leak the worker: it was acquired before the card, so an
        # allocation failure must still return it. Retire it before settling the
        # card - whether it is actually dead decides where that card goes.
        if worker is not None and worker_pool is not None:
            retire_started = time.perf_counter()
            if not await worker_pool.retire(worker):
                undead_process = worker.process
            logger.info(f"Task {task_id}: worker retired in "
                        f"{time.perf_counter() - retire_started:.2f}s")
        await settle_device(scheduler, canonical_id, undead_process)

        # Release task semaphore slot
        scheduler.release_task_semaphore()

        # Cleanup task files after some delay
        asyncio.create_task(_cleanup_task_files(persist_layer, task_id))


async def _run_evaluation(
    task_files,
    device_id: str,
    config: EvaluationConfig,
    task_id: str,
    worker=None,
    worker_pool=None,
) -> Tuple[dict, Optional[Any]]:
    """Run evaluation in a subprocess, preferring a pre-warmed worker.

    A pooled worker has already imported torch (~7.5s on Ascend) before it is
    handed a card, so that cost falls outside the device's occupancy window.
    When no worker is available the task falls back to spawning directly, which
    is correct, just slower.

    Returns (result, undead_process). The second value is the process that is
    still alive despite having been killed, and it is the caller's signal that
    the card must not go back into the pool. A pooled worker is retired by the
    caller, so only the directly spawned path can report one here.
    """
    eval_script = task_files.get_eval_script_path()

    if worker is not None:
        result = await _run_on_warm_worker(
            worker, worker_pool, device_id, config, task_id)
        if result is not None:
            return result, None
        if worker.is_alive():
            # The worker owns the card and did not report back. Spawning a
            # second process onto the same device would put two of them there.
            return {"success": False,
                    "error": "Warm worker failed without releasing the device"}, None

    cmd = [
        "python", eval_script,
        "--mode", "bench",
        "--task-id", task_id,
        "--torch-class", config.torch_class,
        "--triton-class", config.triton_class,
        "--gpu-id", device_id,
        "--num-trials", str(config.num_trials),
        "--num-perf-trials", str(config.num_perf_trials),
        "--seed", str(config.seed),
        "--atol", str(config.atol),
        "--rtol", str(config.rtol),
        "--warmup-trials", str(config.warmup_trials)
    ]

    if config.skip_perf:
        cmd.append("--skip-perf")

    logger.info(f"Running evaluation command: {' '.join(cmd)}")

    try:
        # Run subprocess
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # The codespace is local; the server's cwd may be on a network
            # mount, where every path lookup is a FUSE round-trip.
            cwd=os.path.dirname(eval_script),
        )

        # Wait for completion with timeout
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=config.timeout
        )

        if process.returncode != 0:
            logger.error(f"Evaluation process failed: {stderr.decode()}")
            return {
                "success": False,
                "error": f"Evaluation process failed with code {process.returncode}",
                "stderr": stderr.decode()
            }, None

        # Parse JSON output - extract JSON from potentially mixed output
        stdout_text = stdout.decode()
        result = extract_json_from_output(stdout_text)

        if result is None:
            logger.error(f"Failed to extract JSON from evaluation output")
            logger.debug(f"Output preview (first 500 chars): {stdout_text[:500]}")
            logger.debug(f"Output preview (last 500 chars): {stdout_text[-500:]}")
            return {
                "success": False,
                "error": "Failed to extract JSON from evaluation output (output may contain compilation logs)",
                "stdout": stdout_text
            }, None

        return result, None

    except asyncio.TimeoutError:
        logger.error(f"Task {task_id} timed out after {config.timeout}s")
        # A timed-out task is holding the card, so the kill has to be seen
        # through: the caller may only return the device once this process is
        # confirmed gone, and "we sent a signal" is not that.
        reaped = await kill_and_reap(process)
        return {
            "success": False,
            "error": f"Task timed out after {config.timeout} seconds"
        }, (None if reaped else process)
    except Exception as e:
        logger.error(f"Subprocess execution failed: {e}")
        return {
            "success": False,
            "error": f"Subprocess execution failed: {str(e)}"
        }, None


async def _run_on_warm_worker(worker, worker_pool, device_id: str,
                              config: EvaluationConfig, task_id: str):
    """Run the task on an already-acquired worker. Returns None to fall back."""
    payload = {
        "mode": "bench",
        "task_id": task_id,
        "gpu_id": device_id,
        "torch_class": config.torch_class,
        "triton_class": config.triton_class,
        "num_trials": config.num_trials,
        "num_perf_trials": config.num_perf_trials,
        "seed": config.seed,
        "atol": config.atol,
        "rtol": config.rtol,
        "warmup_trials": config.warmup_trials,
        "skip_perf": config.skip_perf,
    }

    exec_started = time.perf_counter()
    try:
        stdout, stderr, returncode = await worker.run_task(payload, timeout=config.timeout)
        logger.info(f"STAGE {task_id} worker_exec "
                    f"{time.perf_counter() - exec_started:.2f}")
    except asyncio.TimeoutError:
        logger.error(f"Task {task_id} timed out after {config.timeout}s on warm worker")
        return {"success": False,
                "error": f"Task timed out after {config.timeout} seconds"}
    except Exception as e:
        logger.error(f"Warm worker failed for task {task_id}: {e}")
        return None

    if returncode != 0:
        logger.error(f"Warm worker exited {returncode}: {stderr[-500:]}")
        return {"success": False,
                "error": f"Evaluation process failed with code {returncode}",
                "stderr": stderr}

    result = extract_json_from_output(stdout)
    if result is None:
        logger.error("Failed to extract JSON from warm worker output")
        return {"success": False,
                "error": "Failed to extract JSON from evaluation output",
                "stdout": stdout}
    return result


async def _cleanup_task_files(persist_layer: PersistLayer, task_id: str, delay: int = 3600):
    """Cleanup task files after delay"""
    await asyncio.sleep(delay)
    try:
        persist_layer.cleanup_task(task_id)
        logger.info(f"Cleaned up files for task {task_id}")
    except Exception as e:
        logger.error(f"Failed to cleanup task {task_id}: {e}")
