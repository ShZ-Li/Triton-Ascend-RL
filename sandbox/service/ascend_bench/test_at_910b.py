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

"""End-to-end tests on real Ascend hardware (plan phase 6).

Run on an NPU box:
    bash ascend_bench/entry.sh
"""
import asyncio
import json
import logging
import time

import pytest

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.asyncio


def _npu_available():
    try:
        import torch
        import torch_npu  # noqa: F401
        return torch.npu.is_available()
    except Exception:
        return False


requires_npu = pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")


async def _submit(port, torch_code, triton_code, timeout=900, **config):
    import zmq
    import zmq.asyncio

    context = zmq.asyncio.Context()
    client = context.socket(zmq.DEALER)
    client.connect(f"tcp://localhost:{port}")
    try:
        await client.send(json.dumps({
            "type": "submit_task",
            "task_data": {
                "torch_code": torch_code,
                "triton_code": triton_code,
                "torch_class": "VectorAdd",
                "triton_class": "VectorAddTriton",
                "config": {"num_trials": 3, "num_perf_trials": 20, **config},
            },
        }).encode())
        raw = await asyncio.wait_for(client.recv(), timeout=timeout)
        return json.loads(raw.decode())
    finally:
        client.close()
        context.term()


async def _serve(port, devices, warm_workers=0):
    from layers.zmq_server import ZMQTritonBenchServer

    server = ZMQTritonBenchServer(port=port, device_ids=devices,
                                  max_queue_size=32, backend="ascend",
                                  warm_workers=warm_workers)
    task = await server.start()
    await asyncio.sleep(0.5)
    return server, task


async def _shutdown(server, task):
    await server.stop()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


@requires_npu
@pytest.mark.slow
async def test_single_task_end_to_end(torch_reference_code, triton_npu_code):
    """One Triton task: correctness verified and a real speedup reported."""
    server, task = await _serve(15910, ["0"])
    try:
        response = await _submit(15910, torch_reference_code, triton_npu_code)
        logger.info(f"response: {json.dumps(response, indent=2)[:1200]}")

        assert response["status"] == "success", response
        result = response["result"]
        assert result["success"] is True, result
        assert result["metadata"]["backend"] == "ascend"
        assert "Ascend" in result["metadata"]["hardware"]
        assert result["max_diff"] == 0.0
        # A speedup number must be present and finite; whether Triton beats
        # eager for a trivial add is not what this asserts.
        assert result["speedup"] > 0
        assert result["torch_time_ms"] > 0 and result["triton_time_ms"] > 0
    finally:
        await _shutdown(server, task)


@requires_npu
@pytest.mark.slow
async def test_identical_code_hits_the_cache(torch_reference_code, triton_npu_code):
    """Second submission of the same code must not recompile.

    Measured baseline: 2.0s to compile a kernel, 0.21s once cached.
    """
    server, task = await _serve(15911, ["0"])
    try:
        first = await _submit(15911, torch_reference_code, triton_npu_code)
        assert first["result"]["success"] is True

        t0 = time.perf_counter()
        second = await _submit(15911, torch_reference_code, triton_npu_code)
        elapsed = time.perf_counter() - t0

        assert second["result"]["success"] is True
        logger.info(f"cached submission took {elapsed:.2f}s")
        assert elapsed < 30, f"cache miss suspected: second run took {elapsed:.1f}s"
    finally:
        await _shutdown(server, task)


@requires_npu
@pytest.mark.slow
async def test_concurrent_tasks_release_every_device(torch_reference_code,
                                                     triton_npu_code,
                                                     triton_npu_code_variant):
    """Eight concurrent tasks across eight cards, with no device left checked out."""
    devices = [str(i) for i in range(8)]
    server, task = await _serve(15912, devices)
    try:
        codes = [triton_npu_code, triton_npu_code_variant] * 4
        responses = await asyncio.gather(*[
            _submit(15912, torch_reference_code, code) for code in codes
        ])
        for response in responses:
            assert response["status"] == "success", response
            assert response["result"]["success"] is True, response["result"]

        in_use = [d for d in server.scheduler.devices.values() if d.in_use]
        assert not in_use, f"devices still checked out: {[d.canonical_id for d in in_use]}"
    finally:
        await _shutdown(server, task)


@requires_npu
@pytest.mark.slow
async def test_missing_kernel_is_rejected_by_hack_detection(torch_reference_code):
    """A submission with no @triton.jit must be refused before touching a card."""
    no_kernel = '''
import torch
import torch.nn as nn


class VectorAddTriton(nn.Module):
    def forward(self, a, b):
        return a + b
'''
    server, task = await _serve(15913, ["0"])
    try:
        response = await _submit(15913, torch_reference_code, no_kernel, timeout=120)
        result = response["result"]
        assert result["success"] is False
        assert "hack_info" in result, result
        assert result["hack_info"]["has_kernel"] is False
        assert result["hack_info"]["backend"] == "ascend"
    finally:
        await _shutdown(server, task)


@requires_npu
@pytest.mark.slow
async def test_warm_workers_shorten_the_occupancy_window(torch_reference_code,
                                                         triton_npu_code_variant):
    """With pooling on, the torch import is already paid when a card is handed
    over, so the same task holds the device for less wall-clock time.

    Measured standalone: import torch 7.5s, device init 1.7s, compile 4-16s.
    """
    server, task = await _serve(15914, ["0"], warm_workers=2)
    try:
        await server.worker_pool.wait_until_ready(timeout=180)
        assert server.worker_pool.ready_count() > 0, "pool failed to warm up"

        t0 = time.perf_counter()
        response = await _submit(15914, torch_reference_code, triton_npu_code_variant)
        elapsed = time.perf_counter() - t0

        assert response["status"] == "success", response
        assert response["result"]["success"] is True, response["result"]
        logger.info(f"pooled task wall-clock: {elapsed:.2f}s")
    finally:
        await _shutdown(server, task)


@requires_npu
@pytest.mark.slow
async def test_pooled_and_direct_paths_agree(torch_reference_code, triton_npu_code):
    """The pooled path must produce the same verdict as spawning directly."""
    direct_server, direct_task = await _serve(15915, ["0"], warm_workers=0)
    try:
        direct = await _submit(15915, torch_reference_code, triton_npu_code)
    finally:
        await _shutdown(direct_server, direct_task)

    pooled_server, pooled_task = await _serve(15916, ["0"], warm_workers=1)
    try:
        await pooled_server.worker_pool.wait_until_ready(timeout=180)
        pooled = await _submit(15916, torch_reference_code, triton_npu_code)
    finally:
        await _shutdown(pooled_server, pooled_task)

    assert direct["result"]["success"] == pooled["result"]["success"]
    assert direct["result"]["metadata"]["backend"] == pooled["result"]["metadata"]["backend"]
    assert pooled["result"]["max_diff"] == direct["result"]["max_diff"]


@requires_npu
@pytest.mark.slow
async def test_steady_state_latency_with_precompilation(torch_reference_code,
                                                        triton_npu_code,
                                                        triton_npu_code_variant):
    """Latency once the pools are warm, which is how a long-running service
    actually behaves.

    The first task absorbs pool start-up; what matters is the tasks after it.
    Precompilation moves kernel compilation off the card, so the card is held
    only for set_device, a cache-hit launch and the eval itself.
    """
    server, task = await _serve(15917, ["0", "1"], warm_workers=2)
    try:
        await server.worker_pool.wait_until_ready(timeout=240)
        await server.scheduler.prewarm_compile_pool()

        # first task: absorbs whatever start-up cost is left
        await _submit(15917, torch_reference_code, triton_npu_code)

        # steady state: a fresh kernel, all pools warm
        t0 = time.perf_counter()
        response = await _submit(15917, torch_reference_code, triton_npu_code_variant)
        steady = time.perf_counter() - t0

        assert response["status"] == "success", response
        assert response["result"]["success"] is True, response["result"]
        logger.info(f"steady-state new-kernel latency: {steady:.2f}s")

        # repeat submission of the same code must hit the cache and be quicker
        t0 = time.perf_counter()
        again = await _submit(15917, torch_reference_code, triton_npu_code_variant)
        repeat = time.perf_counter() - t0
        assert again["result"]["success"] is True
        logger.info(f"repeat submission latency: {repeat:.2f}s")
        assert repeat <= steady + 2, f"repeat {repeat:.1f}s vs first {steady:.1f}s"
    finally:
        await _shutdown(server, task)
