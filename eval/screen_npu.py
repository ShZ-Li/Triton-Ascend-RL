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

"""Which KernelBench problems run on the NPU at all.

Every score needs a denominator. torch_npu does not cover every operator, so
before a single kernel is generated we establish which problems the *reference*
implementation can execute on a 910B - by submitting each reference against a
copy of itself through the very sandbox that will later judge generated kernels.
Anything that breaks here would have broken there.

Hack detection is switched off for this pass: the reference is torch operators
by construction, and the rule that makes a fallback meaningful for a generated
kernel would reject all 200 problems here. Severity 4 is refused at every
filter level, so the policy has to be off, not loosened.

    python3 screen_npu.py --addr tcp://10.0.0.1:20111 --out results/baseline.json
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapters.device_state import device_state, note_dirty  # noqa: E402
from adapters.paths import SANDBOX_SRC, default_addr_file  # noqa: E402
from adapters.problem import iter_problems  # noqa: E402
from adapters.sandbox_run import gather_bounded, require_reachable  # noqa: E402

# Correctness is the deliverable; timing is a bonus that must never gate it.
# `timeout` is the sandbox's own per-task deadline (EvaluationConfig.timeout,
# default 300s) and is separate from how long this client waits. KernelBench
# scales its shapes up - 47_Sum_reduction moves 8 GiB - and 300s is not enough
# for the largest of them.
SCREEN_CONFIG = {"hack_detect": False, "num_trials": 1, "num_perf_trials": 1,
                 "timeout": 900}


def merge_screens(first: list, retry: list) -> list:
    """Combine a screening pass with a re-run of what it rejected.

    A pass is evidence; a failure under contention is not. The first sweep ran
    16 problems at a time against 8 devices, and a 6 GiB tensor that fails to
    allocate while sharing a card says nothing about whether the operator works.
    So a later success overrides an earlier failure, never the reverse, and the
    record keeps the reason the problem was retried.
    """
    by_key = {(r["level"], r["name"]): dict(r) for r in first}
    for r in retry:
        key = (r["level"], r["name"])
        previous = by_key.get(key)
        if previous is not None and previous["supported"] and not r["supported"]:
            continue
        merged = dict(r)
        if previous is not None and not previous["supported"]:
            merged["first_pass_reason"] = previous["reason"]
        by_key[key] = merged
    return sorted(by_key.values(), key=lambda r: (r["level"], r["name"]))


def classify(result: dict) -> tuple:
    """(supported, reason) for one sandbox verdict.

    A reference that died on a card the previous task had not vacated is not an
    unsupported operator, and the reason says so: that confusion is what put
    twelve problems outside the denominator on the first sweep.
    """
    if result.get("success") is True:
        return True, "ok"
    error = (result.get("error") or "").strip()
    if not error:
        return False, "no_reply"
    return False, note_dirty(error, result)


async def screen_one(problem, addr, submit, timeout) -> dict:
    started = time.time()
    try:
        result = await submit(
            addr, problem.reference_source, problem.candidate_source,
            timeout=timeout, config=SCREEN_CONFIG)
    except asyncio.TimeoutError:
        result = {"success": False, "error": f"timeout after {timeout}s"}
    except Exception as e:  # transport: record it, keep screening the rest
        result = {"success": False, "error": f"{type(e).__name__}: {e}"}
    supported, reason = classify(result)
    drained, free_fraction = device_state(result)
    return {
        "level": problem.level,
        "name": problem.name,
        "supported": supported,
        "reason": reason,
        # Recorded for every problem, not only the failures: a threshold on
        # free memory can only be set against what a card that worked looked
        # like, and the passes are that reference band.
        "device_drained": drained,
        "device_free_fraction": free_fraction,
        # Reference against itself, so these two should agree; a wide gap
        # means the measurement is noisy for this problem.
        "torch_time_ms": result.get("torch_time_ms"),
        "triton_time_ms": result.get("triton_time_ms"),
        "elapsed_s": round(time.time() - started, 1),
    }


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--addr", help="tcp://host:port; defaults to the published file")
    ap.add_argument("--addr-file", default=str(default_addr_file()))
    ap.add_argument("--problems", default=str(HERE / "KernelBench" / "KernelBench"))
    ap.add_argument("--sandbox-src", default=str(SANDBOX_SRC))
    ap.add_argument("--levels", nargs="+", default=["level1", "level2"])
    ap.add_argument("--out", default=str(HERE / "results" / "baseline.json"))
    # One in flight per device. Going wider does not go faster - the scheduler
    # hands out one card per task - and it makes big problems share a card with
    # whatever the warm worker before them left allocated, which is how the first
    # sweep turned 12 large-tensor problems into false "out of memory" verdicts.
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None,
                    help="level/name selectors, e.g. level1/22_Tanh")
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()

    sys.path.insert(0, args.sandbox_src)
    from client import submit  # noqa: E402  the sandbox owns the wire format

    addr = args.addr or Path(args.addr_file).read_text(encoding="utf-8").strip()
    require_reachable(addr)
    problems = list(iter_problems(args.problems, tuple(args.levels)))
    if args.only:
        wanted = set(args.only)
        problems = [p for p in problems if f"{p.level}/{p.name}" in wanted]
        missing = wanted - {f"{p.level}/{p.name}" for p in problems}
        if missing:
            raise SystemExit(f"--only named problems that do not exist: {sorted(missing)}")
    print(f"sandbox: {addr}\nproblems: {len(problems)} across {args.levels}", flush=True)

    started = time.time()

    def report(done, total, problem, rec):
        mark = "ok " if rec["supported"] else "NO "
        print(f"[{done:3}/{total}] {mark} {rec['level']}/{rec['name']}"
              f"  {'' if rec['supported'] else rec['reason'][:110]}", flush=True)

    records = await gather_bounded(
        problems,
        lambda p: screen_one(p, addr, submit, args.timeout),
        args.concurrency,
        progress=report)
    records = sorted(records, key=lambda r: (r["level"], r["name"]))

    summary = {}
    for level in args.levels:
        rows = [r for r in records if r["level"] == level]
        summary[level] = {"total": len(rows),
                          "supported": sum(1 for r in rows if r["supported"])}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"summary": summary, "config": SCREEN_CONFIG, "problems": records},
        indent=2), encoding="utf-8")

    print(f"\nscreened in {time.time() - started:.0f}s -> {out}")
    for level, s in summary.items():
        print(f"  {level}: {s['supported']}/{s['total']} run on the NPU")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
