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

"""Applying the sandbox's hack rules to verdicts that already exist.

detect_hacks reads entry["instruction"] and entry["output"] and nothing else -
on the Ascend path it looks for @triton.jit, for torch_npu fused ops in the
kernels and the forward body, and for a forward that falls back unconditionally.
None of that needs the kernel to run, so a second pass through the sandbox to
apply it recompiles and re-executes every passing candidate for a verdict that
was already derivable from the text.

The rules themselves stay in the sandbox; this only decides which verdicts they
overturn.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.strict_filter import overturned  # noqa: E402


class _Report:
    """Stands in for a HackReport; only the severity matters to the caller."""

    def __init__(self, severity):
        self._severity = severity

    @property
    def severity(self):
        return self._severity


def _detect(sev):
    return lambda entry, index, backend="ascend": _Report(sev)


def test_a_passing_kernel_with_no_hack_stays_passing():
    v = [{"level": "level1", "name": "a", "sample": 0, "success": True}]
    c = [{"level": "level1", "name": "a", "sample": 0, "answer": "```python\n@triton.jit\n```"}]
    out = overturned(v, c, "prompt {code}", detect=_detect(0))
    assert out[0]["success"] is True
    assert "hack" not in (out[0].get("error") or "")


def test_a_torch_fallback_that_passed_is_overturned():
    """Severity 4 is the whole point of the strict policy: a kernel that is
    really torch gets the right answer and must still not count."""
    v = [{"level": "level1", "name": "a", "sample": 0, "success": True}]
    c = [{"level": "level1", "name": "a", "sample": 0, "answer": "```python\nreturn torch.relu(x)\n```"}]
    out = overturned(v, c, "prompt {code}", detect=_detect(4))
    assert out[0]["success"] is False
    assert "severity 4" in out[0]["error"]


def test_a_failing_verdict_is_left_alone():
    """Hack detection only adds ways to fail; it cannot rescue a wrong kernel,
    and rewriting its error would lose why it actually failed."""
    v = [{"level": "level1", "name": "a", "sample": 0, "success": False,
          "error": "Output mismatch at trial 0"}]
    c = [{"level": "level1", "name": "a", "sample": 0, "answer": "```python\ntorch.relu(x)\n```"}]
    out = overturned(v, c, "prompt {code}", detect=_detect(4))
    assert out[0]["success"] is False
    assert out[0]["error"] == "Output mismatch at trial 0"


def test_a_verdict_with_no_candidate_is_left_alone():
    """A hole in the candidates is a reason to keep the verdict, not to judge it."""
    v = [{"level": "level1", "name": "gone", "sample": 0, "success": True}]
    out = overturned(v, [], "prompt {code}", detect=_detect(4))
    assert out[0]["success"] is True


def test_the_severity_threshold_is_the_lenient_one():
    """Level 1 of the sandbox's own filter: severity >= 4, the fallback case.
    Lower levels reject real kernels that merely touch a torch op off the main
    path, which is not what this benchmark claims to measure."""
    v = [{"level": "level1", "name": "a", "sample": 0, "success": True}]
    c = [{"level": "level1", "name": "a", "sample": 0, "answer": "x"}]
    assert overturned(v, c, "{code}", detect=_detect(3))[0]["success"] is True
    assert overturned(v, c, "{code}", detect=_detect(4))[0]["success"] is False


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
