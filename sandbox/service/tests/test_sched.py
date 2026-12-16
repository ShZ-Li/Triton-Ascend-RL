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
Unit tests for TaskScheduler
"""
from pathlib import Path
import site
abs_base=Path(__file__).parent.parent
site.addsitedir(str(abs_base))

import asyncio
import pytest
from layers.sched import TaskScheduler, TaskStatus, TaskInfo
from layers.templates.device_backend import DeviceType, DeviceInfo
from fake_scheduler import make_scheduler  # noqa: E402


class TestTaskScheduler:
    """Scheduler bookkeeping on fake cards: admission, cards, task state."""

    @pytest.fixture
    def scheduler(self, monkeypatch):
        return make_scheduler(monkeypatch, ("0", "1", "2"))

    @pytest.fixture
    def empty_scheduler(self, monkeypatch):
        return make_scheduler(monkeypatch, ())

    def test_initialization(self, scheduler):
        assert len(scheduler.get_all_devices()) == 3
        assert len(scheduler.get_available_devices()) == 3

    def test_empty_initialization(self, empty_scheduler):
        assert len(empty_scheduler.get_all_devices()) == 0
        assert len(empty_scheduler.get_available_devices()) == 0

    @pytest.mark.asyncio
    async def test_submit_task(self, scheduler):
        """Test task submission"""
        # Submit task
        task_id = await scheduler.submit_task(
            user_task_id="user_001",
            priority=5,
            torch_code="print('hello')",
            triton_code="print('world')"
        )

        # Check task registration
        assert task_id in scheduler.task_registry
        task_info = scheduler.task_registry[task_id]
        assert task_info.user_task_id == "user_001"
        assert task_info.priority == 5
        assert task_info.status == TaskStatus.QUEUED

        # Check user ID mapping
        assert scheduler.user_to_internal["user_001"] == task_id

        # Check queue size (note: we can't directly check queue size)
        # But we can verify the task is in registry
        assert len(scheduler.task_registry) >= 1

    @pytest.mark.asyncio
    async def test_allocate_device(self, scheduler):
        """Test device allocation"""
        # Allocate device
        device_id = await scheduler.allocate_device()
        assert device_id is not None
        assert device_id in scheduler.devices

        # Check device is marked as in use
        device_info = scheduler.devices[device_id]
        assert device_info.in_use is True

        # Check available devices decreased
        available = scheduler.get_available_devices()
        assert len(available) == len(scheduler.devices) - 1

    @pytest.mark.asyncio
    async def test_allocate_device_timeout(self, scheduler):
        """Test device allocation timeout"""
        # Allocate all devices
        devices = []
        device_count = len(scheduler.devices)
        for _ in range(device_count):
            device_id = await scheduler.allocate_device()
            devices.append(device_id)

        # Try to allocate another device (should timeout)
        device_id = await scheduler.allocate_device(timeout=0.1)
        assert device_id is None

        # Release one device
        await scheduler.release_device(devices[0])

        # Should be able to allocate again
        device_id = await scheduler.allocate_device()
        assert device_id is not None

    @pytest.mark.asyncio
    async def test_release_device(self, scheduler):
        """Test device release"""
        # Allocate device
        device_id = await scheduler.allocate_device()

        # Release device
        await scheduler.release_device(device_id)

        # Check device is available again
        device_info = scheduler.devices[device_id]
        assert device_info.in_use is False
        assert device_info.current_task is None

        # Check available devices restored
        available = scheduler.get_available_devices()
        assert len(available) == len(scheduler.devices)

    def test_update_task_status(self, scheduler):
        """Test task status updates"""
        # Create a task manually
        task_id = "test_task"
        scheduler.task_registry[task_id] = TaskInfo(task_id=task_id)

        canonical_id = next(iter(scheduler.devices))
        scheduler.update_task_status(
            task_id,
            TaskStatus.RUNNING,
            canonical_id=canonical_id
        )

        task_info = scheduler.task_registry[task_id]
        assert task_info.status == TaskStatus.RUNNING
        assert task_info.canonical_id == canonical_id
        assert task_info.started_at is not None

        # Check device is marked as busy
        device_info = scheduler.devices[canonical_id]
        assert device_info.current_task == task_id

        # Update to completed
        result = {"success": True, "time": 1.5}
        scheduler.update_task_status(
            task_id,
            TaskStatus.COMPLETED,
            result=result
        )

        task_info = scheduler.task_registry[task_id]
        assert task_info.status == TaskStatus.COMPLETED
        assert task_info.result == result
        assert task_info.completed_at is not None

    @pytest.mark.asyncio
    async def test_concurrent_device_allocation(self, scheduler):
        """Test concurrent device allocation"""
        device_count = len(scheduler.devices)

        # Submit multiple allocation requests concurrently
        tasks = [scheduler.allocate_device() for _ in range(device_count)]
        results = await asyncio.gather(*tasks)

        # All should succeed
        assert len(results) == device_count
        assert all(r is not None for r in results)
        assert len(set(results)) == device_count  # All different devices

        # No devices should be available
        available = scheduler.get_available_devices()
        assert len(available) == 0



def test_a_device_without_a_memory_reading_still_registers():
    """Ascend discovery reads npu-smi's logic-id table, which is the only one
    carrying the index torch uses - and it has no HBM column. So memory_gb is
    None on that path, while the registration log formatted it unconditionally
    and took the server down at startup on the first card it added.

    __new__ skips __init__ on purpose: device bookkeeping is what is under
    test, and a real __init__ would build a compile pool and warm shared
    artifacts, neither of which a laptop has.
    """
    scheduler = TaskScheduler.__new__(TaskScheduler)
    scheduler.devices = {}
    scheduler.available_devices = asyncio.Queue()

    card = DeviceInfo(
        device_id="0", device_type=DeviceType.NPU, name="Ascend910B3",
        memory_gb=None, canonical_id="NPU_0_Ascend910B3",
    )

    class _Backend:
        name = "ascend"

        def validate_device(self, device_id):
            return card

    scheduler.backend = _Backend()
    scheduler._initialize_devices(["0"])

    assert list(scheduler.devices) == ["NPU_0_Ascend910B3"]
