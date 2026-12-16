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

"""Turning a KernelBench problem into a sandbox submission.

Screening asks whether a problem's reference model runs on the NPU at all, so it
submits the reference against a copy of itself. The copy has to be a complete,
importable module under the name the sandbox expects - which is more than
renaming the class statement, because the constructor names the class again.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.problem import (  # noqa: E402
    iter_problems, load_problem, to_candidate_source,
)

# KernelBench is cloned beside this example rather than vendored (see the
# README): it is a third-party benchmark with its own license and history. The
# two tests that read the real problem set skip when it is absent, so the rest
# of the suite runs in a bare checkout.
KERNELBENCH = ROOT / "KernelBench" / "KernelBench"
needs_kernelbench = pytest.mark.skipif(
    not KERNELBENCH.is_dir(),
    reason=f"KernelBench is not cloned at {KERNELBENCH}")

SOURCE = '''import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, num_features, num_groups):
        super(Model, self).__init__()
        self.gn = nn.GroupNorm(num_groups, num_features)

    def forward(self, x):
        return self.gn(x)

def get_inputs():
    return [torch.rand(8, 64, 16, 16)]

def get_init_inputs():
    return [64, 8]
'''


def test_the_class_statement_is_renamed():
    assert "class ModelNew(nn.Module):" in to_candidate_source(SOURCE)


def test_super_call_is_renamed_too():
    """super(Model, self) in a module with no Model left is a NameError."""
    out = to_candidate_source(SOURCE)
    assert "super(ModelNew, self)" in out
    assert "super(Model, self)" not in out


def test_no_bare_model_identifier_survives():
    out = to_candidate_source(SOURCE)
    import re
    assert not re.search(r"\bModel\b", out), "a reference to the old name remains"


def test_renaming_is_idempotent():
    once = to_candidate_source(SOURCE)
    assert to_candidate_source(once) == once, "ModelNew must not become ModelNewNew"


def test_other_identifiers_are_untouched():
    out = to_candidate_source(SOURCE)
    assert "def get_init_inputs():" in out
    assert "nn.GroupNorm(num_groups, num_features)" in out


def test_a_problem_without_a_model_class_is_refused():
    try:
        to_candidate_source("import torch\n\ndef get_inputs():\n    return []\n")
    except ValueError:
        return
    raise AssertionError("a module with no Model class was accepted")


@needs_kernelbench
def test_every_shipped_problem_converts():
    """The real benchmark, not a fixture: all 200 level1/level2 problems."""
    problems = sorted(KERNELBENCH.glob("level1/*.py")) + sorted(KERNELBENCH.glob("level2/*.py"))
    assert len(problems) == 200, f"expected 200 problems, found {len(problems)}"
    for path in problems:
        p = load_problem(path)
        assert p.candidate_source, path.name
        assert "class ModelNew" in p.candidate_source, path.name
        import re
        assert not re.search(r"\bModel\b", p.candidate_source), path.name


@needs_kernelbench
def test_every_shipped_problem_declares_its_inputs():
    for path in sorted(KERNELBENCH.glob("level*/*.py")):
        src = path.read_text()
        assert "def get_inputs" in src, path.name
        assert "def get_init_inputs" in src, path.name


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


def test_an_unreadable_problem_file_is_named_in_the_error(tmp_path):
    """A sweep over a benchmark directory reads hundreds of files. When one of
    them is not decodable, the raw UnicodeDecodeError says only which byte
    offset failed - not which of the hundreds of files it was reading. Half an
    hour went into finding that by hand; the path belongs in the message."""
    bad = tmp_path / "level1" / "7_Conv.py"
    bad.parent.mkdir()
    bad.write_bytes(b"import torch\n# \xa3 not utf-8\n")
    with pytest.raises(ValueError, match="7_Conv.py"):
        load_problem(bad)


def test_the_sweep_names_the_file_it_choked_on(tmp_path):
    good = tmp_path / "level1" / "1_Matmul.py"
    good.parent.mkdir()
    good.write_text("class Model:\n    pass\ndef get_inputs(): return []\n"
                    "def get_init_inputs(): return []\n", encoding="utf-8")
    (tmp_path / "level1" / "2_Broken.py").write_bytes(b"\xa3\xa3\xa3")
    with pytest.raises(ValueError, match="2_Broken.py"):
        list(iter_problems(tmp_path, ("level1",)))
