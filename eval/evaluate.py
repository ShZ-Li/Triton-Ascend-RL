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

"""Judge generated kernels against the reference, through the sandbox.

Run it once per policy. KernelBench's own rules score any implementation that is
correct, so its numbers need `--hack-detect off`; ours require the kernel to be
real, which is the server default. Lowering the filter level does not substitute
for switching detection off - a torch fallback is severity 4, and every level
from 1 to 4 rejects it.

    python3 evaluate.py --candidates results/candidates.jsonl \
                        --out results/verdicts_strict.json
    python3 evaluate.py --candidates results/candidates.jsonl --hack-detect off \
                        --out results/verdicts_kernelbench.json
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
from adapters.problem import load_problem  # noqa: E402
from adapters.paths import REWARD_SRC, SANDBOX_SRC, default_addr_file  # noqa: E402
from adapters.sandbox_run import gather_bounded, require_reachable  # noqa: E402

# Correctness is the deliverable; one timing pass is enough to report a bonus.
# `timeout` is the sandbox's own per-task deadline, not this client's wait.
EVAL_CONFIG = {"num_trials": 1, "num_perf_trials": 3, "timeout": 900}


def needs_strict_pass(candidates: list, lenient_verdicts: list) -> list:
    """Which candidates the strict pass actually has to run.

    Hack detection only adds a way to fail: a candidate the sandbox already
    judged incorrect under KernelBench's rules cannot become correct under ours,
    because it is the same kernel on the same inputs. The only open question is
    about the ones that passed - real Triton, or a torch fallback wearing the
    right shape? Everything else is a recompile that cannot change an answer,
    and on a full sweep that is 183 of 198.

    A candidate with no verdict in the first pass is kept: a hole there is a
    reason to judge it, not to skip it.
    """
    passed = {(v["level"], v["name"], v["sample"])
              for v in lenient_verdicts if v.get("success") is True}
    seen = {(v["level"], v["name"], v["sample"]) for v in lenient_verdicts}
    return [c for c in candidates
            if (c["level"], c["name"], c["sample"]) in passed
            or (c["level"], c["name"], c["sample"]) not in seen]


def carried_over(candidate: dict, lenient: dict) -> dict:
    """A verdict for a candidate the strict pass did not need to re-run.

    It keeps the first pass's failure verbatim rather than inventing one: the
    reason it failed is the reason it would fail again, and a fabricated
    "skipped" would be indistinguishable from a hole in the run.
    """
    record = dict(lenient)
    record["strict_pass"] = "not rerun; a lenient failure cannot pass a stricter policy"
    return record



def request_config(hack_detect: str, skip_perf: bool) -> dict:
    """The sandbox config for one run's submissions.

    skip_perf stops a correct kernel at its correctness check. Without it the
    sandbox runs the kernel six more times, three warmups and three timed calls,
    which is the whole cost of a slow one and buys only a speedup.
    """
    config = dict(EVAL_CONFIG)
    if hack_detect == "off":
        config["hack_detect"] = False
    if skip_perf:
        config["skip_perf"] = True
    return config

def load_candidates(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_record(candidate: dict, result: dict, elapsed: float) -> dict:
    """Keep the sandbox's own verdict, not a rescored version of it.

    `success` is the sandbox's correctness decision; borrowing the RL reward's
    score bands here would tie the benchmark to a scale invented for training.

    The card's state travels with the verdict. A kernel that failed because the
    previous task's memory was still on the device did not fail, and a run whose
    verdicts came off dirty cards has to be repeatable on that evidence.
    """
    drained, fraction = device_state(result)
    return {
        "level": candidate["level"],
        "name": candidate["name"],
        "sample": candidate["sample"],
        "success": result.get("success") is True,
        "speedup": result.get("speedup") or 0.0,
        "torch_time_ms": result.get("torch_time_ms") or 0.0,
        "triton_time_ms": result.get("triton_time_ms") or 0.0,
        "error": note_dirty(result.get("error") or "", result)[:400],
        "device_drained": drained,
        "device_free_fraction": fraction,
        "elapsed_s": round(elapsed, 1),
        # Time inside the eval process, which the sandbox reports for any kernel
        # that reached a card; the round trip above also carries the queue.
        "eval_total_s": (result.get("eval_timings") or {}).get("total_s"),
    }


async def judge_one(candidate, problems, extract_code, submit, addr, config, timeout):
    code = extract_code(candidate["answer"])
    if code is None:
        return to_record(candidate, {"success": False, "error": "no python block in the answer"}, 0.0)
    problem = problems[(candidate["level"], candidate["name"])]
    started = time.time()
    try:
        result = await submit(addr, problem.reference_source, code,
                              timeout=timeout, config=config)
    except asyncio.TimeoutError:
        result = {"success": False, "error": f"client gave up after {timeout}s"}
    except Exception as e:
        result = {"success": False, "error": f"{type(e).__name__}: {e}"}
    return to_record(candidate, result, time.time() - started)


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", default=str(HERE / "results" / "candidates.jsonl"))
    ap.add_argument("--problems", default=str(HERE / "KernelBench" / "KernelBench"))
    ap.add_argument("--addr")
    ap.add_argument("--addr-file", default=str(default_addr_file()))
    ap.add_argument("--sandbox-src", default=str(SANDBOX_SRC))
    ap.add_argument("--reward-src", default=str(REWARD_SRC),
                    help="where extract_code lives; the reward function is its authority")
    ap.add_argument("--hack-detect", choices=["on", "off"], default="on")
    ap.add_argument("--only-passed-in",
                    help="a lenient verdicts file; re-judge only what passed there. "
                         "The rest are carried over unchanged, which is what they "
                         "would earn anyway under a stricter policy.")
    ap.add_argument("--out", default=str(HERE / "results" / "verdicts.json"))
    # One card per task. Wider only deepens the queue, and a device handed over
    # before the previous task's memory is reclaimed fails with a bogus OOM.
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--skip-perf", action="store_true",
                    help="judge correctness only; verdicts carry no speedup")
    args = ap.parse_args()

    sys.path.insert(0, args.sandbox_src)
    sys.path.insert(0, args.reward_src)
    from client import submit  # noqa: E402  the sandbox owns the wire format
    from sandbox_reward import extract_code  # noqa: E402  and the reward owns this

    addr = args.addr or Path(args.addr_file).read_text(encoding="utf-8").strip()
    require_reachable(addr)
    candidates = load_candidates(Path(args.candidates))
    root = Path(args.problems)
    problems = {}
    for c in candidates:
        key = (c["level"], c["name"])
        if key not in problems:
            problems[key] = load_problem(next((root / c["level"]).glob(f"{c['name']}.py")))

    carried = []
    if args.only_passed_in:
        lenient = json.loads(Path(args.only_passed_in).read_text(encoding="utf-8"))["verdicts"]
        wanted = needs_strict_pass(candidates, lenient)
        skipped = {(c["level"], c["name"], c["sample"]) for c in candidates} - \
                  {(c["level"], c["name"], c["sample"]) for c in wanted}
        by_key = {(v["level"], v["name"], v["sample"]): v for v in lenient}
        carried = [carried_over(None, by_key[k]) for k in sorted(skipped) if k in by_key]
        print(f"narrowed to {len(wanted)} of {len(candidates)} candidates; "
              f"{len(carried)} carried over from {args.only_passed_in}", flush=True)
        candidates = wanted

    config = request_config(args.hack_detect, args.skip_perf)
    print(f"sandbox: {addr}\ncandidates: {len(candidates)}  hack_detect={args.hack_detect}",
          flush=True)

    def report(done, total, candidate, rec):
        mark = "ok " if rec["success"] else "NO "
        print(f"[{done:3}/{total}] {mark} {rec['level']}/{rec['name']}#{rec['sample']}"
              f"  {'' if rec['success'] else rec['error'][:100]}", flush=True)

    started = time.time()
    records = await gather_bounded(
        candidates,
        lambda c: judge_one(c, problems, extract_code, submit, addr, config, args.timeout),
        args.concurrency,
        progress=report)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"config": config, "hack_detect": args.hack_detect,
         "narrowed_from": args.only_passed_in,
         "concurrency": args.concurrency,
         "wall_s": round(time.time() - started, 1),
         "verdicts": records + carried}, indent=2), encoding="utf-8")
    solved = len({(r["level"], r["name"]) for r in records if r["success"]})
    print(f"\njudged in {time.time() - started:.0f}s -> {out}")
    print(f"{solved} distinct problems solved by at least one sample")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
