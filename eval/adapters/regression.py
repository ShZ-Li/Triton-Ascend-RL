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

"""Judge a sandbox revision by what it does to a fixed set of kernels.

The kernels, the problems and the policy are held still, so anything that moves
between two runs is the sandbox. Two things count against a revision: a kernel
that passed and stopped passing, and a failure that can only be the sandbox's
own. A timeout or a crashed eval process can be the kernel's doing, so those are
reported with the kernel failures rather than counted here.
"""
import statistics
from typing import Dict, List, Optional

# Failures no kernel can cause. A card that never drained is read from the
# verdict's own field, which the sandbox reports, rather than from its text.
INFRASTRUCTURE_ERRORS = (
    "client gave up after",
    "not run: the client deadline passed",
    "Warm worker failed without releasing the device",
    "Failed to extract JSON from evaluation output",
)


def _key(v: dict) -> tuple:
    return (v["level"], v["name"], v["sample"])


def _label(key: tuple) -> str:
    return f"{key[0]}/{key[1]}#{key[2]}"


def compare(reference: List[dict], current: List[dict]) -> Dict[str, list]:
    """Kernels whose verdict flipped between the reference and this run."""
    ref = {_key(v): v for v in reference}
    cur = {_key(v): v for v in current}
    lost, gained = [], []
    for key in sorted(ref.keys() & cur.keys()):
        before, after = ref[key]["success"], cur[key]["success"]
        if before == after:
            continue
        flip = {"level": key[0], "name": key[1], "sample": key[2],
                "error": cur[key]["error"], "reference_error": ref[key]["error"]}
        (lost if before else gained).append(flip)
    missing = sorted(_label(k) for k in ref.keys() ^ cur.keys())
    return {"lost": lost, "gained": gained, "missing": missing}


def infrastructure_failures(verdicts: List[dict]) -> List[dict]:
    return [v for v in verdicts if v["success"] is False and (
        v.get("device_drained") is False
        or v["error"].startswith(INFRASTRUCTURE_ERRORS))]


def _spread(values: List[float]) -> Dict[str, float]:
    ordered = sorted(values)
    return {"p50": statistics.median(ordered),
            "p90": ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]}


def throughput(verdicts: List[dict], wall_s: float) -> dict:
    """Verdicts per minute over the whole run, and where the time went.

    `client_wait_s` is a request's round trip, queue included; `eval_s` is the
    time inside the eval process, for the kernels that reached a card.
    """
    on_card = [v["eval_total_s"] for v in verdicts if v["eval_total_s"] is not None]
    return {"tasks": len(verdicts),
            "per_min": len(verdicts) / (wall_s / 60.0),
            "client_wait_s": _spread([v["elapsed_s"] for v in verdicts]),
            "eval_s": _spread(on_card) if on_card else None}


def summarize(run: dict, reference: Optional[dict] = None) -> dict:
    """The report for one run, and whether the revision it measured passes."""
    verdicts = run["verdicts"]
    infra = infrastructure_failures(verdicts)
    report = {
        "wall_s": run["wall_s"],
        "concurrency": run["concurrency"],
        "solved": sum(1 for v in verdicts if v["success"]),
        "timeouts": sum(1 for v in verdicts if v["error"].startswith("Task timed out")),
        "throughput": throughput(verdicts, run["wall_s"]),
        "infrastructure_failures": [{"name": _label(_key(v)), "error": v["error"]}
                                    for v in infra],
    }
    lost = []
    if reference is not None:
        report["against_reference"] = compare(reference["verdicts"], verdicts)
        lost = report["against_reference"]["lost"]
    report["passed"] = not infra and not lost
    return report
