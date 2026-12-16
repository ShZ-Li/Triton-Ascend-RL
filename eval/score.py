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

"""Turn sandbox verdicts into KernelBench's fast_p.

    compiled = the share that produced a kernel which ran at all
    fast_p   = the share of problems that are correct *and* at least p times faster
               than the PyTorch reference. fast_0 is therefore the correctness rate.

The three are a cascade, as upstream reports them: a model stuck at compilation
and one that compiles and computes the wrong answer are stuck in different
places, and one correctness number cannot tell them apart.

A verdict the sandbox marked as produced on a card it never saw drained is
counted and named rather than scored away: it is a run to repeat, not a result.

Correctness is the deliverable here and speed is a bonus, so a missing or
unusable timing never costs a problem its "correct": it only keeps it out of
fast_1 and above. A problem with several samples counts as solved if any sample
is correct, and takes the best speedup among the samples that were.

The denominator is the screened baseline - the problems whose *reference* runs on
this device at all. Scores against a different denominator are not comparable, so
the excluded problems are reported alongside, never quietly dropped.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

# KernelBench's headline thresholds. fast_0 is the correctness rate.
THRESHOLDS = (0.0, 1.0, 2.0)

# An answer that carries no code never reached a compiler.
_NO_CODE = re.compile(r"no python block in the answer", re.I)

# Triton rejecting the source, and the python-level errors raised while building
# the module. None of these reached a launch. A grid violation deliberately is
# not here: it is raised at launch, by which point the kernel had compiled, and
# calling it a compile failure would point at the wrong fix.
_COMPILE_FAILED = re.compile(
    r"\[ERROR\]\[Triton\]|at \d+:\d+:|is not defined|Unsupported|unexpected type"
    r"|incompatible|torch_npu\.dir|takes \d+ positional|missing \d+ required"
    r"|ValueError: .*must be|ImportError|SyntaxError|IndentationError", re.I)


def compiled(verdict: dict) -> bool:
    """Did this candidate get as far as a running kernel?

    KernelBench reports compiled, then correct, then fast_p, because a model
    that cannot produce compilable Triton and one that compiles and computes the
    wrong answer are stuck at different places and need different work. Our
    sandbox returns one success flag, so the stage is recovered from the error.
    """
    if verdict.get("success") is True:
        return True
    error = verdict.get("error") or ""
    if _NO_CODE.search(error):
        return False
    return not _COMPILE_FAILED.search(error)


def aggregate_samples(verdicts: Iterable[dict]) -> Dict[tuple, dict]:
    """Collapse per-sample verdicts to one record per problem."""
    by_problem = defaultdict(list)
    for v in verdicts:
        by_problem[(v["level"], v["name"])].append(v)

    out = {}
    for key, samples in by_problem.items():
        correct = [s for s in samples if s.get("success") is True]
        speedups = [s.get("speedup") or 0.0 for s in correct]
        out[key] = {
            "level": key[0],
            "name": key[1],
            "samples": len(samples),
            "correct_samples": len(correct),
            "correct": bool(correct),
            # A problem counts as compiled if any sample got that far.
            "compiled": any(compiled(s) for s in samples),
            # Best among the correct ones; 0.0 means "correct but not timed".
            "speedup": max(speedups) if speedups else 0.0,
        }
    return out


def fast_p(problems: Iterable[dict], threshold: float) -> float:
    """Share of problems that are correct and at least `threshold` times faster."""
    problems = list(problems)
    if not problems:
        return 0.0
    if threshold <= 0:
        hits = sum(1 for p in problems if p["correct"])
    else:
        hits = sum(1 for p in problems if p["correct"] and p["speedup"] >= threshold)
    return hits / len(problems)


def score(baseline: dict, verdicts: List[dict], subset: bool = False) -> dict:
    """Score one evaluation run against the screened baseline.

    `subset` narrows the denominator to the problems that were actually
    evaluated, for a smoke test or a partial sweep. The report then says so, and
    says how much of the baseline it covered, because a fast_p over an unstated
    denominator is the one number nobody can check.
    """
    supported = [(p["level"], p["name"]) for p in baseline["problems"] if p["supported"]]
    excluded = [{"level": p["level"], "name": p["name"], "reason": p["reason"]}
                for p in baseline["problems"] if not p["supported"]]

    aggregated = aggregate_samples(verdicts)
    missing = [k for k in supported if k not in aggregated]
    if missing and subset:
        supported = [k for k in supported if k in aggregated]
        missing = []
    if missing:
        # A problem in the baseline with no verdict is a hole in the run, and
        # counting it as a failure would understate the model instead of saying so.
        raise ValueError(
            f"{len(missing)} baseline problems were never evaluated: "
            f"{['/'.join(k) for k in sorted(missing)[:5]]}")

    # A verdict produced on a card that still held the previous task is not
    # evidence about the kernel. The problems stay in the denominator - dropping
    # them would move it silently - but the report names them, because a score
    # is only reproducible if you know which rows to re-run.
    dirty = sorted({f"{v['level']}/{v['name']}" for v in verdicts
                    if v.get("device_drained") is False})

    levels = sorted({level for level, _ in supported})
    full = sum(1 for p in baseline["problems"] if p["supported"])
    report = {"levels": {}, "excluded": excluded,
              "partial": subset and len(supported) < full,
              "baseline_coverage": f"{len(supported)}/{full}",
              "dirty_card_verdicts": sum(1 for v in verdicts
                                         if v.get("device_drained") is False),
              "dirty_cards": dirty}
    for level in levels:
        rows = [aggregated[k] for k in supported if k[0] == level]
        samples = sum(r["samples"] for r in rows)
        report["levels"][level] = {
            "problems": len(rows),
            "excluded": sum(1 for e in excluded if e["level"] == level),
            "samples_per_problem": samples // len(rows) if rows else 0,
            "correct_sample_rate": (sum(r["correct_samples"] for r in rows) / samples
                                    if samples else 0.0),
            # The cascade: how far the model got, stage by stage.
            "compiled": (sum(1 for r in rows if r["compiled"]) / len(rows)
                         if rows else 0.0),
            **{f"fast_{t:g}": fast_p(rows, t) for t in THRESHOLDS},
        }
    return report


def render(report: dict) -> str:
    lines = []
    header = (f"{'level':<8}{'problems':>9}{'excluded':>9}{'compiled':>10}"
              f"{'fast_0':>9}{'fast_1':>9}{'fast_2':>9}")
    lines.append(header)
    lines.append("-" * len(header))
    for level, s in report["levels"].items():
        lines.append(f"{level:<8}{s['problems']:>9}{s['excluded']:>9}"
                     f"{s.get('compiled', 0.0):>10.3f}"
                     f"{s['fast_0']:>9.3f}{s['fast_1']:>9.3f}{s['fast_2']:>9.3f}")
    lines.append("")
    lines.append("compiled is the share that produced a kernel that ran; fast_0 the "
                 "share that also computed the right answer.")
    if report.get("dirty_card_verdicts"):
        lines.append(f"{report['dirty_card_verdicts']} verdicts came off a device "
                     f"that had not been vacated; re-run these before quoting the "
                     f"score: {', '.join(report['dirty_cards'][:8])}"
                     + (" ..." if len(report["dirty_cards"]) > 8 else ""))
    if report.get("partial"):
        lines.append(f"PARTIAL RUN: scored {report['baseline_coverage']} of the baseline. "
                     f"These numbers are not the benchmark result.")
    lines.append("fast_0 is the correctness rate; the denominator is the screened baseline.")
    if report["excluded"]:
        lines.append(f"excluded from the denominator ({len(report['excluded'])}):")
        for e in report["excluded"]:
            lines.append(f"  {e['level']}/{e['name']}  {e['reason'][:90]}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--out")
    ap.add_argument("--subset", action="store_true",
                    help="score only what was evaluated; the report records the coverage")
    args = ap.parse_args()

    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    verdicts = json.loads(Path(args.verdicts).read_text(encoding="utf-8"))
    report = score(baseline, verdicts["verdicts"], subset=args.subset)
    print(render(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
