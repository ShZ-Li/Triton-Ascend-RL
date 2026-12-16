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
Task Scheduler - manages GPU resources and task execution.
Supports both regular GPUs and MIG devices.
"""

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Union
from datetime import datetime

# Device abstraction: shared with the eval subprocess, see templates/device_backend.py
from .templates.device_backend import DeviceType, DeviceInfo, get_backend

# Import precompilation pool
from .precompile import CPUCCPool


class TaskStatus(Enum):
    """Task execution status"""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskInfo:
    """Information about a task"""
    task_id: str
    user_task_id: Optional[str] = None
    status: TaskStatus = TaskStatus.QUEUED
    device_id: Optional[str] = None  # Original device_id for eval_template.py
    canonical_id: Optional[str] = None  # Internal canonical_id for scheduling
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[dict] = None
    error: Optional[str] = None
    priority: int = 0  # Higher number = higher priority


class TaskScheduler:
    """
    Manages GPU/MIG resources and task scheduling.

    Internal Design:
    - Uses canonical_id as primary identifier internally (e.g., 'GPU_0_GPU-xxx', 'MIG_7:3_MIG-xxx')
    - Provides eval_template_device_id for external compatibility (e.g., '0', 'MIG-xxx')

    Supports:
    - Regular GPUs ('0', '1', '2', ...)
    - MIG devices ('MIG-27915ac5-4bae-5386-a89f-673fe3eb04b0', ...)
    - Priority-based scheduling
    - Task status tracking
    """

    def __init__(self,
                 device_ids: Optional[List[str]] = None,
                 max_queue_size: int = 1000,
                 gpu_arch: str = "auto",
                 backend: str = "auto"):
        """
        Initialize scheduler.

        Args:
            device_ids: List of device IDs to use (e.g., ['0', '1', '2', 'MIG-xxx'])
            max_queue_size: Maximum number of concurrent tasks (used for semaphore)
            gpu_arch: Compilation arch: CUDA capability ("Ampere", "8.0") or
                Ascend soc name ("Ascend910B3"); "auto" detects from device 0
            backend: "auto", "cuda" or "ascend"
        """
        self.max_queue_size = max_queue_size
        self.backend = get_backend(backend)

        self.devices: Dict[str, DeviceInfo] = {}
        self.available_devices: asyncio.Queue = asyncio.Queue()
        # Cards held out of the pool because the task that owned one is not
        # gone. canonical_id -> reason. A quarantined card is still in
        # self.devices, so a task that ran on it keeps a valid reference.
        self.quarantined: Dict[str, str] = {}
        # Quarantined cards whose holder never died. These never come back.
        self.dropped: Set[str] = set()

        self.cpucc_pool = CPUCCPool(gpu_arch=gpu_arch, backend=self.backend)
        self.compile_semaphore: asyncio.Semaphore = asyncio.Semaphore(self.cpucc_pool.max_workers)

        # Initialize task management with semaphore instead of queue
        self.task_semaphore: asyncio.Semaphore = asyncio.Semaphore(max_queue_size)
        self.task_registry: Dict[str, TaskInfo] = {}
        self.user_to_internal: Dict[str, str] = {}  # user_id -> internal_id

        # Initialize device pool
        self._initialize_devices(device_ids)

        # Build kernel-independent compilation artifacts once, up front.
        self._warmup_shared_artifacts()

    def _initialize_devices(self, device_ids: Optional[List[str]]):
        """Initialize device pool through the active backend."""
        import logging

        logger = logging.getLogger(__name__)

        # If no devices specified, take everything the backend can see
        if device_ids is None:
            discovered = self.backend.list_devices()
            if not discovered:
                logger.warning(f"No {self.backend.name} devices available")
                return
            device_ids = [d.device_id for d in discovered]
            logger.info(f"No devices specified, using all available "
                        f"{self.backend.name} devices: {device_ids}")

        # Validate and add each device
        valid_devices = []
        for device_id in device_ids:
            device_info = self.backend.validate_device(device_id)
            if device_info and device_info.canonical_id:
                self.devices[device_info.canonical_id] = device_info
                self.available_devices.put_nowait(device_info.canonical_id)
                valid_devices.append(device_info.canonical_id)

                # Not every backend can name a size: ascend discovery reads
                # npu-smi's logic-id table, which carries no HBM column.
                size = (f", {device_info.memory_gb:.1f}GB"
                        if device_info.memory_gb else "")
                logger.info(f"Added device {device_id}: {device_info.name} "
                           f"({device_info.device_type.value}{size})")
                logger.info(f"  Canonical ID: {device_info.canonical_id}")
            else:
                logger.warning(f"Device {device_id} validation failed, skipping")

        logger.info(f"Initialized {len(valid_devices)} valid devices: {valid_devices}")

    def _warmup_shared_artifacts(self):
        """Pay the backend's one-time compilation cost at start, not per task.

        On Ascend a cold Triton cache spends ~24.5s building a launcher .so and
        a precompiled header that every kernel then reuses (per-kernel work is
        only ~2.0s). A failure here is a latency problem for the first task,
        not an availability problem, so it is logged and startup continues.
        """
        import logging

        logger = logging.getLogger(__name__)
        try:
            self.backend.warmup_shared_artifacts()
        except Exception as e:
            logger.warning(
                f"Backend {self.backend.name} warmup failed ({type(e).__name__}: {e}); "
                f"the first task will pay the compilation cost instead")

    async def prewarm_compile_pool(self):
        """Pay the compile workers' torch import at start-up, not on the first task."""
        await self.cpucc_pool.prewarm()

    async def submit_task(self,
                         user_task_id: Optional[str] = None,
                         priority: int = 0,
                         **task_data) -> str:
        """
        Submit a task for execution.

        Args:
            user_task_id: Optional user-provided task ID
            priority: Task priority (higher = higher priority)
            **task_data: Additional task data

        Returns:
            Internal task ID
        """
        # Wait for available semaphore slot (blocks if max tasks reached)
        await self.task_semaphore.acquire()

        # Generate internal task ID
        internal_task_id = str(uuid.uuid4())

        # Create task info
        task_info = TaskInfo(
            task_id=internal_task_id,
            user_task_id=user_task_id,
            priority=priority
        )

        # Register task
        self.task_registry[internal_task_id] = task_info
        if user_task_id:
            self.user_to_internal[user_task_id] = internal_task_id

        return internal_task_id

    async def allocate_device(self, timeout: Optional[float] = None) -> Optional[str]:
        """
        Allocate an available device.
        Args:
            timeout: Timeout in seconds
        Returns:
            Canonical device ID or None if timeout
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = (None if deadline is None
                         else max(0.0, deadline - time.monotonic()))
            try:
                canonical_id = await asyncio.wait_for(
                    self.available_devices.get(), timeout=remaining)
            except asyncio.TimeoutError:
                return None

            # The queue is a list of candidates; the fault table decides. A
            # quarantined card is dropped from the queue rather than put back,
            # and re-enters only through release_device.
            if canonical_id in self.quarantined:
                continue

            # Mark device as in use
            self.devices[canonical_id].in_use = True

            return canonical_id

    async def release_device(self, canonical_id: str):
        """Release a device back to the pool.

        Only call this once the process that held the card has exited. The
        driver reclaims its memory asynchronously even then, which is what the
        eval worker's drain wait covers; a card released while its holder is
        still alive is not a timing problem and no wait fixes it.
        """
        import logging

        if canonical_id in self.dropped:
            raise ValueError(
                f"{canonical_id} was dropped and must not be released again")
        reason = self.quarantined.pop(canonical_id, None)
        if reason is not None:
            logging.getLogger(__name__).info(
                f"Device {canonical_id} back in service; it was held out "
                f"because: {reason}")
        self.devices[canonical_id].in_use = False
        self.devices[canonical_id].current_task = None
        await self.available_devices.put(canonical_id)

    def quarantine_device(self, canonical_id: str, reason: str):
        """Hold a card out of the pool without deciding its fate.

        The card stays marked in use, so nothing hands it out, and the caller
        arranges for it to be released once its holder is confirmed dead - or
        dropped if that never happens.
        """
        import logging

        self.quarantined[canonical_id] = reason
        self.devices[canonical_id].in_use = True
        logging.getLogger(__name__).warning(
            f"Device {canonical_id} quarantined: {reason}")

    def drop_device(self, canonical_id: str, reason: str):
        """Take a card out of service for the rest of the process's life."""
        import logging

        self.quarantined[canonical_id] = reason
        self.dropped.add(canonical_id)
        self.devices[canonical_id].in_use = True
        logging.getLogger(__name__).error(
            f"Device {canonical_id} dropped, {len(self.devices) - len(self.dropped)} "
            f"of {len(self.devices)} cards left: {reason}")

    async def precompile_kernel(self, torch_code: str, build_dir: str,
                                triton_code: str = "",
                                triton_class: str = "ModelNew") -> None:
        """
        预编译 CUDA kernel（CPU 任务）

        此方法管理编译槽位，实际编译逻辑在 CPUCCPool 中。
        编译在独立子进程中执行，不阻塞事件循环。

        Args:
            torch_code: PyTorch 源码（包含 load_inline）
            build_dir: 编译产物目录（基于 task_id）

        Raises:
            Exception: 编译失败时抛出异常
        """
        async with self.compile_semaphore:
            await self.cpucc_pool.compile(torch_code, build_dir,
                                          triton_code=triton_code,
                                          triton_class=triton_class)

    def update_task_status(self, task_id: str, status: TaskStatus,
                          canonical_id: Optional[str] = None,
                          result: Optional[dict] = None,
                          error: Optional[str] = None):
        """Update task status"""
        if task_id in self.task_registry:
            task_info = self.task_registry[task_id]
            task_info.status = status

            if status == TaskStatus.RUNNING:
                task_info.started_at = datetime.now()
                task_info.canonical_id = canonical_id

                # Set device_id for eval_template compatibility
                if canonical_id is None:
                    raise ValueError("canonical_id cannot be None when starting a task")

                try:
                    task_info.device_id = self.backend.extract_device_id(canonical_id)
                except ValueError as e:
                    # Log error but don't fail the task
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.error(f"Failed to extract eval_template device_id: {e}")

                # Mark device as in use
                self.devices[canonical_id].current_task = task_id

            elif status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                task_info.completed_at = datetime.now()
                task_info.result = result
                task_info.error = error

    def get_all_devices(self) -> List[DeviceInfo]:
        """Get all devices"""
        return list(self.devices.values())

    def get_available_devices(self) -> List[str]:
        """Get list of available canonical device IDs"""
        return [canonical_id for canonical_id, device in self.devices.items()
                if not device.in_use]

    def get_status_report(self) -> dict:
        """
        Generate comprehensive status report for the server.
        Note: task_registry is unlimited, only concurrent execution is limited.

        Returns:
            dict: Status report containing queue and GPU status
        """
        # Task status with semaphore information
        total_tasks = len(self.task_registry)
        current_semaphore_value = self.task_semaphore._value
        max_semaphore_value = self.max_queue_size
        current_running_tasks = max_semaphore_value - current_semaphore_value

        # Count tasks by status
        status_counts = {}
        for task_info in self.task_registry.values():
            status = task_info.status.value
            status_counts[status] = status_counts.get(status, 0) + 1

        # GPU status
        total_devices = len(self.devices)
        available_devices = len(self.get_available_devices())
        busy_devices = total_devices - available_devices

        # Device details
        device_details = []
        for canonical_id, device in self.devices.items():
            device_detail = {
                "canonical_id": canonical_id,
                "name": device.name,
                "device_type": device.device_type.value,
                "memory_gb": device.memory_gb,
                "in_use": device.in_use,
                "current_task": device.current_task,
                "fault": self.quarantined.get(canonical_id),
                "dropped": canonical_id in self.dropped,
            }
            device_details.append(device_detail)

        # Performance metrics
        now = datetime.now()
        recent_tasks = [
            task_info for task_info in self.task_registry.values()
            if task_info.completed_at and
            (now - task_info.completed_at).total_seconds() < 3600  # Last hour
        ]

        avg_execution_time = None
        if recent_tasks:
            execution_times = [
                (task.completed_at - task.started_at).total_seconds()
                for task in recent_tasks
                if task.started_at and task.completed_at
            ]
            if execution_times:
                avg_execution_time = sum(execution_times) / len(execution_times)

        # CPU compilation status
        cpu_compile_status = self.cpucc_pool.get_status()

        return {
            "timestamp": now.isoformat(),
            "queue_status": {
                "current_running_tasks": current_running_tasks,
                "max_concurrent_tasks": max_semaphore_value,
                "available_concurrent_slots": current_semaphore_value,
                "total_tasks": total_tasks,
                "status_counts": status_counts,
                "concurrent_utilization": current_running_tasks / max_semaphore_value if max_semaphore_value > 0 else 0,
            },
            "gpu_status": {
                "total_devices": total_devices,
                "available_devices": available_devices,
                "busy_devices": busy_devices,
                "quarantined_devices": len(self.quarantined),
                "dropped_devices": len(self.dropped),
                "device_utilization": busy_devices / total_devices if total_devices > 0 else 0,
                "device_details": device_details
            },
            "cpu_compile_status": cpu_compile_status,
            "performance_metrics": {
                "avg_execution_time_1h": avg_execution_time,
                "recent_completed_tasks": len(recent_tasks)
            }
        }

    def release_task_semaphore(self):
        """
        Release the semaphore slot when a task is completed.
        This only releases the semaphore for concurrent control,
        task_registry is not limited and keeps all task history.
        """
        # Only release the semaphore slot, don't remove from registry
        self.task_semaphore.release()
