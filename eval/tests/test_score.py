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

"""fast_p, and the rules that keep it honest."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score import aggregate_samples, fast_p, render, score  # noqa: E402


def v(name, success, speedup=0.0, level="level1"):
    return {"level": level, "name": name, "success": success, "speedup": speedup}


def base(*rows):
    return {"problems": [{"level": l, "name": n, "supported": s, "reason": r}
                         for l, n, s, r in rows]}


def test_the_report_is_a_cascade_not_a_single_rate():
    """KernelBench reports compiled, then correct, then fast_p, because a model
    stuck at compilation and one that compiles and computes the wrong answer
    need different fixes. A correctness rate alone cannot tell them apart."""
    baseline = base(("level1", "a", True, "ok"), ("level1", "b", True, "ok"),
                    ("level1", "c", True, "ok"), ("level1", "d", True, "ok"))
    verdicts = [
        # correct and fast
        {"level": "level1", "name": "a", "success": True, "speedup": 2.5},
        # correct but slow
        {"level": "level1", "name": "b", "success": True, "speedup": 0.3},
        # compiled, then produced the wrong numbers
        {"level": "level1", "name": "c", "success": False, "speedup": 0.0,
         "error": "Output mismatch at trial 0"},
        # never compiled
        {"level": "level1", "name": "d", "success": False, "speedup": 0.0,
         "error": "at 46:28: Unsupported type for tl.load"},
    ]
    lv = score(baseline, verdicts)["levels"]["level1"]
    assert lv["compiled"] == 0.75, lv          # a, b, c compiled; d did not
    assert lv["fast_0"] == 0.5                 # a, b are correct
    assert lv["fast_1"] == 0.25                # only a is not slower


def test_an_answer_with_no_code_never_compiled():
    baseline = base(("level1", "a", True, "ok"), ("level1", "b", True, "ok"))
    verdicts = [
        {"level": "level1", "name": "a", "success": True, "speedup": 1.0},
        {"level": "level1", "name": "b", "success": False, "speedup": 0.0,
         "error": "no python block in the answer"},
    ]
    assert score(baseline, verdicts)["levels"]["level1"]["compiled"] == 0.5


def test_a_kernel_that_failed_to_launch_still_compiled():
    """A grid violation is raised at launch; the kernel had already compiled.
    Counting it as a compile failure would credit the model with less than it
    achieved and point at the wrong fix."""
    baseline = base(("level1", "a", True, "ok"))
    verdicts = [{"level": "level1", "name": "a", "success": False, "speedup": 0.0,
                 "error": "grid should be less than 65536! You can try ..."}]
    assert score(baseline, verdicts)["levels"]["level1"]["compiled"] == 1.0


def test_verdicts_from_a_dirty_card_are_counted_and_named():
    """A score built on cards that were never vacated is not a measurement.

    The problems are still scored - dropping them would silently move the
    denominator - but the report has to say how many of them were judged on a
    card that still held the previous task, so the run can be repeated.
    """
    baseline = base(("level1", "a", True, "ok"), ("level1", "b", True, "ok"))
    verdicts = [
        {"level": "level1", "name": "a", "success": True, "speedup": 1.5,
         "device_drained": True},
        {"level": "level1", "name": "b", "success": False, "speedup": 0.0,
         "device_drained": False},
    ]
    report = score(baseline, verdicts)
    assert report["dirty_card_verdicts"] == 1
    assert "level1/b" in report["dirty_cards"]
    assert "1" in render(report) and "device" in render(report).lower()


def test_a_run_with_clean_cards_says_nothing_about_them():
    baseline = base(("level1", "a", True, "ok"))
    report = score(baseline, [{"level": "level1", "name": "a", "success": True,
                               "speedup": 1.5, "device_drained": True}])
    assert report["dirty_card_verdicts"] == 0
    assert "device_not_drained" not in render(report)


def test_a_problem_is_solved_if_any_sample_is():
    agg = aggregate_samples([v("a", False), v("a", True, 1.5), v("a", False)])
    rec = agg[("level1", "a")]
    assert rec["correct"] is True
    assert rec["correct_samples"] == 1
    assert rec["samples"] == 3


def test_the_best_correct_speedup_wins():
    agg = aggregate_samples([v("a", True, 1.2), v("a", True, 3.4)])
    assert agg[("level1", "a")]["speedup"] == 3.4


def test_a_fast_wrong_sample_does_not_lend_its_speedup():
    """Speed only counts on kernels that were right."""
    agg = aggregate_samples([v("a", True, 1.1), v("a", False, 99.0)])
    assert agg[("level1", "a")]["speedup"] == 1.1


def test_correct_without_a_timing_still_counts_as_correct():
    """Timing is the bonus; losing it must not cost the problem its correctness."""
    agg = aggregate_samples([v("a", True, None)])
    rows = list(agg.values())
    assert fast_p(rows, 0.0) == 1.0
    assert fast_p(rows, 1.0) == 0.0


def test_fast_0_is_the_correctness_rate():
    rows = list(aggregate_samples([v("a", True, 0.5), v("b", False), v("c", True, 9.0)]).values())
    assert fast_p(rows, 0.0) == 2 / 3


def test_fast_1_needs_parity_with_torch():
    rows = list(aggregate_samples([v("a", True, 0.9), v("b", True, 1.0), v("c", True, 2.5)]).values())
    assert fast_p(rows, 1.0) == 2 / 3
    assert fast_p(rows, 2.0) == 1 / 3


def test_the_denominator_is_the_baseline_not_the_benchmark():
    """Two of three problems run on this device; a score over three would be wrong."""
    baseline = base(("level1", "a", True, "ok"),
                    ("level1", "b", True, "ok"),
                    ("level1", "c", False, "exec_max_pool2d_with_indices"))
    report = score(baseline, [v("a", True, 1.0), v("b", False)])
    assert report["levels"]["level1"]["problems"] == 2
    assert report["levels"]["level1"]["excluded"] == 1
    assert report["levels"]["level1"]["fast_0"] == 0.5


def test_excluded_problems_are_reported_not_dropped():
    baseline = base(("level1", "a", True, "ok"),
                    ("level1", "c", False, "exec_max_pool3d_with_indices"))
    report = score(baseline, [v("a", True)])
    assert [e["name"] for e in report["excluded"]] == ["c"]
    assert "max_pool3d" in report["excluded"][0]["reason"]


def test_an_unevaluated_baseline_problem_is_an_error_not_a_zero():
    """Silently scoring a hole as a failure understates the model instead of saying so."""
    baseline = base(("level1", "a", True, "ok"), ("level1", "b", True, "ok"))
    try:
        score(baseline, [v("a", True)])
    except ValueError as e:
        assert "never evaluated" in str(e)
        return
    raise AssertionError("a missing verdict was scored as a failure")


def test_a_verdict_for_an_excluded_problem_does_not_inflate_the_score():
    baseline = base(("level1", "a", True, "ok"), ("level1", "c", False, "unsupported"))
    report = score(baseline, [v("a", False), v("c", True, 5.0)])
    assert report["levels"]["level1"]["fast_0"] == 0.0


def test_levels_are_scored_separately():
    baseline = base(("level1", "a", True, "ok"), ("level2", "b", True, "ok"))
    report = score(baseline, [v("a", True, 3.0), v("b", False, level="level2")])
    assert report["levels"]["level1"]["fast_0"] == 1.0
    assert report["levels"]["level2"]["fast_0"] == 0.0


def test_subset_mode_narrows_the_denominator_and_says_so():
    """A smoke test over two problems must not read as a benchmark result."""
    baseline = base(("level1", "a", True, "ok"), ("level1", "b", True, "ok"),
                    ("level1", "c", True, "ok"))
    report = score(baseline, [v("a", True)], subset=True)
    assert report["levels"]["level1"]["problems"] == 1
    assert report["partial"] is True
    assert report["baseline_coverage"] == "1/3"


def test_a_full_run_is_not_flagged_partial():
    baseline = base(("level1", "a", True, "ok"), ("level1", "b", True, "ok"))
    report = score(baseline, [v("a", True), v("b", False)], subset=True)
    assert report["partial"] is False
    assert report["baseline_coverage"] == "2/2"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {name}\n      {e}")
        except Exception as e:
            failures += 1
            print(f"ERROR {name}\n      {type(e).__name__}: {e}")
    print(f"\n{failures} failing")
    sys.exit(1 if failures else 0)
