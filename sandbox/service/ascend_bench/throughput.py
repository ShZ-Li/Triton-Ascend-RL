#!/usr/bin/env python3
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

"""Throughput benchmark for the Ascend backend.

Every task uses a DIFFERENT kernel. That matters: in RLHF each rollout emits
fresh code, so cache hits are the exception. Reusing one kernel would measure
the cache, not the service.

Reports throughput, latency percentiles, and - the number that governs
capacity - how long each task actually holds a card.

    python ascend_bench/throughput.py --tasks 64 --concurrency 16 --warm-workers 8
"""
import argparse
import asyncio
import logging
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def _elementwise_task(index: int):
    """The cheapest kernel there is: one load, one fma, one store."""
    scale = index + 2
    torch_code = f'''
import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, a, b):
        return a * {scale}.0 + b


def get_init_inputs():
    return [[], {{}}]


def get_inputs():
    return [torch.randn(4096), torch.randn(4096)]
'''
    triton_code = f'''
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def scaled_add_{index}(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * {scale}.0 + y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, a, b):
        out = torch.empty_like(a)
        n = out.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        scaled_add_{index}[grid](a, b, out, n, BLOCK_SIZE=1024)
        return out
'''
    return torch_code, triton_code


def _gemm_task(index: int):
    """A tiled GEMM: `tl.dot` plus an accumulation loop.

    This is the shape RLHF actually produces, and it compiles in the 4-8s
    range rather than the ~2s an elementwise kernel takes.
    """
    scale = index + 2
    torch_code = f'''
import torch
import torch.nn as nn

M, N, K = 512, 512, 512


class Model(nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b) * {scale}.0


def get_init_inputs():
    return [[], {{}}]


def get_inputs():
    return [torch.randn(M, K), torch.randn(K, N)]
'''
    triton_code = f'''
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def gemm_{index}(a_ptr, b_ptr, c_ptr, M, N, K,
                 stride_am, stride_ak, stride_bk, stride_bn,
                 stride_cm, stride_cn,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k[None, :] < K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask, other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_K) & (offs_n[None, :] < N),
                    other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    acc = acc * {scale}.0
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def forward(self, a, b):
        M, K = a.shape
        K2, N = b.shape
        c = torch.empty((M, N), device=a.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
        gemm_{index}[grid](a, b, c, M, N, K,
                           a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                           c.stride(0), c.stride(1),
                           BLOCK_M=128, BLOCK_N=128, BLOCK_K=64)
        return c
'''
    return torch_code, triton_code


KERNELS = {"elementwise": _elementwise_task, "gemm": _gemm_task}


def make_task(index: int, kernel: str = "gemm"):
    """A task whose kernel is unique to this index, so nothing is cached."""
    return KERNELS[kernel](index)


async def submit(context, port, torch_code, triton_code, timeout):
    """One socket per task on a SHARED context.

    A zmq Context spins up IO threads, so creating one per task measured the
    client's own overhead rather than the service's throughput.
    """
    import zmq

    client = context.socket(zmq.DEALER)
    client.connect(f"tcp://localhost:{port}")
    started = time.perf_counter()
    try:
        await client.send(json.dumps({
            "type": "submit_task",
            "task_data": {
                "torch_code": torch_code,
                "triton_code": triton_code,
                "torch_class": "Model",
                "triton_class": "ModelNew",
                "config": {"num_trials": 3, "num_perf_trials": 20},
            },
        }).encode())
        raw = await asyncio.wait_for(client.recv(), timeout=timeout)
        response = json.loads(raw.decode())
        result = response.get("result", {})
        ok = result.get("success") is True
        return {"latency": time.perf_counter() - started, "ok": ok,
                "error": result.get("error"),
                "eval_timings": result.get("eval_timings", {})}
    except Exception as e:
        return {"latency": time.perf_counter() - started, "ok": False,
                "error": f"{type(e).__name__}: {e}"}
    finally:
        client.close()


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(len(ordered) * pct / 100), len(ordered) - 1)
    return ordered[index]


async def run(args):
    from layers.zmq_server import ZMQTritonBenchServer

    devices = [str(i) for i in range(args.devices)]
    server = ZMQTritonBenchServer(
        port=args.port, device_ids=devices, max_queue_size=args.concurrency * 2,
        backend="ascend", warm_workers=args.warm_workers,
        codespace_root=args.codespace)
    server_task = await server.start()
    await asyncio.sleep(0.5)

    print(f"warming up: {server.worker_pool.size} eval workers + compile pool ...")
    warm_started = time.perf_counter()
    if server.worker_pool.size:
        await server.worker_pool.wait_until_ready(timeout=600)
    await server.scheduler.prewarm_compile_pool()
    print(f"warmup done in {time.perf_counter() - warm_started:.1f}s "
          f"({server.worker_pool.ready_count()} workers ready)")

    import zmq.asyncio

    tasks = [make_task(i, args.kernel) for i in range(args.tasks)]
    semaphore = asyncio.Semaphore(args.concurrency)
    client_context = zmq.asyncio.Context()

    async def one(index, torch_code, triton_code):
        async with semaphore:
            return await submit(client_context, args.port, torch_code,
                                triton_code, args.timeout)

    print(f"submitting {args.tasks} unique {args.kernel} kernels, "
          f"concurrency {args.concurrency} ...")
    wall_start = time.perf_counter()
    results = await asyncio.gather(*[
        one(i, tc, trc) for i, (tc, trc) in enumerate(tasks)])
    wall = time.perf_counter() - wall_start
    client_context.term()

    # How long each task actually held a card: RUNNING is set at allocation.
    occupancy = []
    for info in server.scheduler.task_registry.values():
        if info.started_at and info.completed_at:
            occupancy.append((info.completed_at - info.started_at).total_seconds())

    await server.stop()
    server_task.cancel()
    try:
        await server_task
    except asyncio.CancelledError:
        pass

    ok = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]
    latencies = [r["latency"] for r in ok]

    report = {
        "config": {
            "tasks": args.tasks, "concurrency": args.concurrency,
            "devices": args.devices, "warm_workers": server.worker_pool.size,
            "compile_workers": server.scheduler.cpucc_pool.max_workers,
            "kernel": args.kernel,
        },
        "wall_clock_s": round(wall, 2),
        "succeeded": len(ok),
        "failed": len(failed),
        "throughput_task_per_s": round(len(ok) / wall, 3) if wall else 0,
        "latency_s": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0,
            "p50": round(percentile(latencies, 50), 2),
            "p90": round(percentile(latencies, 90), 2),
            "p99": round(percentile(latencies, 99), 2),
            "max": round(max(latencies), 2) if latencies else 0,
        },
        "occupancy_s": {
            "mean": round(statistics.mean(occupancy), 2) if occupancy else None,
            "p50": round(percentile(occupancy, 50), 2) if occupancy else None,
            "p90": round(percentile(occupancy, 90), 2) if occupancy else None,
            "total": round(sum(occupancy), 1) if occupancy else None,
        },
        "device_utilisation": (
            round(sum(occupancy) / (wall * args.devices), 3) if occupancy and wall else None),
    }
    # Where the on-device time actually goes, averaged over successful tasks.
    stages = {}
    for key in ("device_setup_s", "load_models_s", "init_models_s",
                "correctness_s", "performance_s", "total_s"):
        values = [r["eval_timings"].get(key) for r in ok
                  if isinstance(r.get("eval_timings"), dict)
                  and r["eval_timings"].get(key) is not None]
        if values:
            stages[key] = round(statistics.mean(values), 2)
    report["eval_stage_means_s"] = stages

    if failed:
        report["sample_errors"] = [f["error"] for f in failed[:3]]

    print("===THROUGHPUT_JSON===")
    print(json.dumps(report, indent=1))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=int, default=64)
    parser.add_argument("--kernel", choices=sorted(KERNELS), default="gemm",
                        help="workload shape: a tiled GEMM (default) or a "
                             "trivial elementwise kernel as a floor")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--devices", type=int, default=8)
    parser.add_argument("--warm-workers", type=int, default=None, dest="warm_workers",
                        help="default: the server's per-card sizing")
    parser.add_argument("--port", type=int, default=15950)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--codespace", default=None)
    parser.add_argument("--verbose", action="store_true",
                        help="show per-task stage timings from the server")
    args = parser.parse_args()
    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
