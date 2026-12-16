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

"""A sandbox regression: the same kernels judged again, against a frozen reference.

A reference is a verdicts file someone has read and accepted. Against it a run
answers two questions: did any kernel that passed stop passing, and did the
sandbox itself fail anywhere - the failures that say nothing about a kernel.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.regression import compare, infrastructure_failures, throughput  # noqa: E402


def _v(name, success, error="", elapsed=10.0, eval_total=2.0, drained=True):
    return {"level": "level1", "name": name, "sample": 0, "success": success,
            "error": error, "elapsed_s": elapsed, "eval_total_s": eval_total,
            "device_drained": drained}


def test_a_kernel_that_passed_and_now_fails_is_lost():
    ref = [_v("a", True), _v("b", False, "Output mismatch at trial 0")]
    cur = [_v("a", False, "Output mismatch at trial 0"),
           _v("b", False, "Output mismatch at trial 0")]
    out = compare(ref, cur)
    assert [f["name"] for f in out["lost"]] == ["a"]
    assert out["lost"][0]["error"] == "Output mismatch at trial 0"
    assert out["gained"] == [] and out["missing"] == []


def test_a_kernel_that_now_passes_is_gained():
    out = compare([_v("a", False, "Output mismatch at trial 0")], [_v("a", True)])
    assert [f["name"] for f in out["gained"]] == ["a"]
    assert out["lost"] == []
    assert out["gained"][0]["reference_error"] == "Output mismatch at trial 0"


def test_a_candidate_on_only_one_side_is_named_not_counted():
    """A hole in either run is a reason to rerun, not a pass or a failure."""
    out = compare([_v("a", True), _v("b", True)], [_v("a", True), _v("c", True)])
    assert out["missing"] == ["level1/b#0", "level1/c#0"]
    assert out["lost"] == [] and out["gained"] == []


def test_only_failures_of_the_sandbox_itself_count_as_infrastructure():
    """A timeout or a crashed process can be the kernel's own doing, so they are
    reported with the kernel failures; these can only be the sandbox's."""
    verdicts = [
        _v("gave_up", False, "client gave up after 3600.0s"),
        _v("dropped", False, "not run: the client deadline passed (12s spent in the sandbox)"),
        _v("dirty", False, "NPU out of memory", drained=False),
        _v("worker", False, "Warm worker failed without releasing the device"),
        _v("no_json", False, "Failed to extract JSON from evaluation output"),
        _v("timeout", False, "Task timed out after 900 seconds"),
        _v("crashed", False, "Evaluation process failed with code -11"),
        _v("mismatch", False, "Output mismatch at trial 0"),
        _v("ok", True),
    ]
    names = sorted(v["name"] for v in infrastructure_failures(verdicts))
    assert names == ["dirty", "dropped", "gave_up", "no_json", "worker"]


def test_throughput_divides_the_answers_by_the_wall_clock_of_the_whole_run():
    verdicts = [_v(str(i), True, elapsed=e, eval_total=t)
                for i, (e, t) in enumerate([(10, 1), (20, 2), (30, 3), (40, 4)])]
    verdicts.append(_v("no_code", False, "no python block in the answer",
                       elapsed=0.0, eval_total=None))
    out = throughput(verdicts, wall_s=150.0)
    assert out["tasks"] == 5
    assert out["per_min"] == 2.0
    assert out["client_wait_s"] == {"p50": 20.0, "p90": 40.0}
    # Only kernels that reached a card have an on-card time.
    assert out["eval_s"] == {"p50": 2.5, "p90": 4.0}


def test_a_run_without_a_reference_passes_unless_the_sandbox_failed():
    """The first run is how a reference is made; it has nothing to lose yet."""
    from adapters.regression import summarize
    run = {"wall_s": 60.0, "concurrency": 2,
           "verdicts": [_v("a", True), _v("b", False, "Output mismatch at trial 0")]}
    report = summarize(run)
    assert report["passed"] is True
    assert report["solved"] == 1
    assert "against_reference" not in report
    run["verdicts"].append(_v("c", False, "client gave up after 3600.0s"))
    assert summarize(run)["passed"] is False


def test_a_kernel_lost_against_the_reference_fails_the_run():
    from adapters.regression import summarize
    reference = {"verdicts": [_v("a", True), _v("b", True)]}
    run = {"wall_s": 60.0, "concurrency": 2,
           "verdicts": [_v("a", True), _v("b", False, "Output mismatch at trial 0")]}
    report = summarize(run, reference)
    assert report["passed"] is False
    assert [f["name"] for f in report["against_reference"]["lost"]] == ["b"]
