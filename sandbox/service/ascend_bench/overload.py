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

"""Open-loop overload benchmark: what the sandbox does when asked for more
than it can serve.

`throughput.py` measures the ceiling with a closed loop - N tasks in flight,
a new one only when an old one finishes - so the queue never grows and the
service never has to decide what to drop. RL is the other regime. verl streams
each rollout to the reward the moment generation finishes it, at whatever rate
the trainer produces them, and gives up on an answer after a fixed timeout.
Nothing in this repository measured that, which is how run R13 spent ten
hours at 100% device utilisation and zero goodput.

What matters here is not throughput but GOODPUT: answers that arrive while
someone is still waiting for them. A service that runs every task to
completion in arrival order has goodput zero under sustained overload, while
its utilisation reads 100%.

    python ascend_bench/overload.py --rate 40 --duration 900 --deadline 300

Offer more than the ceiling (measure it with throughput.py first) and watch
the three counters: answered, shed, abandoned.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ascend_bench.throughput import make_task  # noqa: E402


ANSWERED, SHED, ABANDONED = "answered", "shed", "abandoned"


def classify(result, latency, deadline):
    """What became of one request.

    `shed` is the sandbox saying it dropped the task rather than spend a card
    on an answer nobody would read - the behaviour that keeps the queue moving.
    `abandoned` is the client giving up first, which is the same waste the shed
    is there to prevent, still happening.
    """
    if result is None:
        return ABANDONED
    if result.get("expired"):
        return SHED
    if latency > deadline:
        return ABANDONED
    return ANSWERED




def answered_per_minute(outcomes, began_at):
    """Answers per minute over the time answers were being produced.

    Measured to the moment the last request settled, not to the end of the
    offered window: under overload answers keep arriving for up to a deadline
    after offering stops, and dividing by the window alone reported 152.7/min
    for a step whose steady rate was 105.4.
    """
    if not outcomes:
        return 0.0
    span = max(sent + latency for _, latency, sent in outcomes) - began_at
    answered = sum(1 for c, *_ in outcomes if c == ANSWERED)
    return answered / (span / 60.0)

def card_seconds_past_deadline(tasks, deadline):
    """Card time spent on runs that finished after their client stopped waiting.

    Read from the scheduler's own record of each run, so a task shed before it
    reached a card costs nothing here. Measured from registration, which comes
    after admission: a run whose client also waited to be admitted can be late
    without being counted, so this is a lower bound. Carrying the client's send
    time in the request would make it exact.
    """
    return sum((t.completed_at - t.started_at).total_seconds()
               for t in tasks
               if t.started_at and t.completed_at
               and (t.completed_at - t.created_at).total_seconds() > deadline)

async def _one(ctx, addr, index, kernel, deadline, out):
    from client import submit

    torch_code, triton_code = make_task(index, kernel)
    started = time.perf_counter()
    try:
        result = await submit(addr, torch_code, triton_code,
                              timeout=deadline, context=ctx,
                              config={"num_trials": 1, "num_perf_trials": 1})
    except asyncio.TimeoutError:
        result = None
    latency = time.perf_counter() - started
    out.append((classify(result, latency, deadline), latency, started))


async def run(args):
    import zmq.asyncio

    from layers.zmq_server import ZMQTritonBenchServer

    devices = [str(i) for i in range(args.devices)]
    server = ZMQTritonBenchServer(
        port=args.port, device_ids=devices, max_queue_size=args.max_queue,
        backend="ascend", warm_workers=args.warm_workers,
        codespace_root=args.codespace)
    server_task = await server.start()
    await asyncio.sleep(0.5)

    print(f"warming up {server.worker_pool.size} eval workers + compile pool ...")
    if server.worker_pool.size:
        await server.worker_pool.wait_until_ready(timeout=600)
    await server.scheduler.prewarm_compile_pool()

    addr = f"tcp://127.0.0.1:{args.port}"
    ctx = zmq.asyncio.Context()
    interval = 60.0 / args.rate
    out, inflight = [], []

    print(f"offering {args.rate}/min for {args.duration}s, client deadline "
          f"{args.deadline}s, {args.devices} cards, max_queue {args.max_queue}",
          flush=True)

    async def tick():
        """A per-minute line, because the end-of-run total cannot show decay.

        Throughput that holds for five minutes and then collapses is the
        failure this benchmark exists to catch, and an average hides it."""
        last = 0
        while True:
            await asyncio.sleep(60)
            done = len(out)
            answered = sum(1 for c, *_ in out if c == ANSWERED)
            ready = (server.worker_pool.ready_count()
                     if server.worker_pool is not None else 0)
            print(f"[{time.perf_counter() - wall:6.0f}s] settled={done:5d} "
                  f"(+{done - last}/min) answered={answered:5d} "
                  f"shed={sum(1 for c, *_ in out if c == SHED):4d} "
                  f"abandoned={sum(1 for c, *_ in out if c == ABANDONED):4d} "
                  f"cards_free={len(server.scheduler.get_available_devices())} "
                  f"dropped={len(server.scheduler.dropped)} "
                  f"warm_ready={ready}", flush=True)
            last = done

    wall = time.perf_counter()
    ticker = asyncio.create_task(tick())
    index = 0
    # Open loop: the next arrival does not wait for the last completion, which
    # is the whole point - a closed loop cannot build a queue.
    while time.perf_counter() - wall < args.duration:
        inflight.append(asyncio.create_task(
            _one(ctx, addr, index, args.kernel, args.deadline, out)))
        index += 1
        await asyncio.sleep(interval)
    offered_for = time.perf_counter() - wall

    print(f"offered {index} tasks in {offered_for:.0f}s; draining "
          f"(up to {args.deadline:.0f}s) ...", flush=True)
    await asyncio.wait(inflight, timeout=args.deadline + 30)
    ticker.cancel()
    ctx.term()

    occupancy = [
        (i.completed_at - i.started_at).total_seconds()
        for i in server.scheduler.task_registry.values()
        if i.started_at and i.completed_at]

    # Health, not speed: a run that keeps its throughput by dropping cards is
    # not a run that survived.
    health = {
        "cards_total": len(server.scheduler.devices),
        "cards_quarantined": len(server.scheduler.quarantined),
        "cards_dropped": len(server.scheduler.dropped),
        "warm_workers_ready": (server.worker_pool.ready_count()
                               if server.worker_pool is not None else 0),
        "tasks_registered": len(server.scheduler.task_registry),
        "compile_workers": server.scheduler.cpucc_pool.max_workers,
        "warm_workers": server.worker_pool.size,
    }
    past_deadline = card_seconds_past_deadline(
        server.scheduler.task_registry.values(), args.deadline)

    await server.stop()
    server_task.cancel()
    try:
        await server_task
    except asyncio.CancelledError:
        pass

    counts = {k: sum(1 for c, *_ in out if c == k) for k in (ANSWERED, SHED, ABANDONED)}
    answered_lat = sorted(l for c, l, _ in out if c == ANSWERED)
    report = {
        "offered": index,
        "offered_rate_per_min": args.rate,
        "settled": len(out),
        **counts,
        "goodput_per_min": answered_per_minute(out, wall),
        "answered_latency_p50": statistics.median(answered_lat) if answered_lat else None,
        "answered_latency_p90": answered_lat[int(len(answered_lat) * 0.9)] if answered_lat else None,
        "card_occupancy_p50": statistics.median(occupancy) if occupancy else None,
        "card_seconds_total": sum(occupancy),
        **health,
        # The number shedding exists to drive down: cards spent on answers
        # that arrived too late to be read. A lower bound; see the function.
        "card_seconds_past_deadline": past_deadline,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rate", type=float, default=40.0,
                   help="arrivals per minute; set it above the measured ceiling")
    p.add_argument("--duration", type=float, default=900.0)
    p.add_argument("--deadline", type=float, default=300.0,
                   help="client patience; matches SANDBOX_TIMEOUT in the reward")
    p.add_argument("--devices", type=int, default=8)
    p.add_argument("--warm-workers", type=int, default=None, dest="warm_workers",
                   help="default: the server's per-card sizing")
    p.add_argument("--max-queue", type=int, default=200, dest="max_queue")
    p.add_argument("--kernel", default="gemm")
    p.add_argument("--port", type=int, default=15951)
    p.add_argument("--codespace", default=None)
    p.add_argument("--out", default=None)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
