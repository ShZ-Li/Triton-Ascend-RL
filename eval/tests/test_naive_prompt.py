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

"""The prompt that withholds what we know about Ascend.

README's "What the prompt did on its own" measured the same iter200 weights
under two wordings of the grid rule: level1 correctness went 11.2% -> 26.5% and
grid-limit failures fell from 45.8% of failures to 9.0%, with no change to
weights or data. That is how much of the score sits in the prompt rather than in
the model.

naive_prompt.md removes the Ascend rules entirely, so a run against it asks what
the weights know on their own. It keeps everything that decides whether an
answer can be scored at all - the ModelNew contract, the ban on structured torch
ops, the single-block output format - because dropping those would measure the
harness rejecting answers rather than the model failing to write kernels.

These tests pin both halves of that split. The corpus prompt is asserted to
still carry the priors: if it ever stops, the pair stops being a comparison.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.training_prompt import TRAINING_PROMPT, load_prompt  # noqa: E402

NAIVE_PROMPT = ROOT / "naive_prompt.md"

# Every rule in the corpus prompt that exists because the hardware is Ascend.
# Withholding these is the whole point of the naive run.
ASCEND_PRIORS = ["65536", "static_range", "Unified Buffer", "192 KB",
                 "num_warps", "num_stages", "tl.num_programs"]

# What has to stay, or the run measures the harness instead of the model.
SCORING_CONTRACT = ["{code}", "ModelNew", "manual_seed(42)", "triton.jit"]


def test_the_naive_prompt_withholds_every_ascend_rule():
    naive = load_prompt(NAIVE_PROMPT)
    leaked = [p for p in ASCEND_PRIORS if p in naive]
    assert not leaked, f"naive_prompt.md still hands the model {leaked}"


def test_it_keeps_what_makes_an_answer_scorable():
    naive = load_prompt(NAIVE_PROMPT)
    missing = [c for c in SCORING_CONTRACT if c not in naive]
    assert not missing, (
        f"naive_prompt.md dropped {missing}; the run would measure rejected "
        "answers rather than what the model can write")


def test_it_carries_no_worked_example():
    """The example is a second channel for the same priors - plain `range`, 1-D
    tiles, `&` on masks - and a format demonstration on top."""
    naive = load_prompt(NAIVE_PROMPT)
    for marker in ("Worked example", "Correct answer"):
        assert marker not in naive, f"naive_prompt.md still shows a {marker!r}"


def test_the_corpus_prompt_still_carries_the_priors_it_is_compared_against():
    """The other half of the pair. A naive run means nothing if the prompt it is
    measured against has quietly lost the rules."""
    trained = load_prompt(TRAINING_PROMPT)
    missing = [p for p in ASCEND_PRIORS if p not in trained]
    assert not missing, (
        f"{TRAINING_PROMPT} no longer states {missing}; the naive comparison "
        "no longer isolates the Ascend priors")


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
            print(f"FAIL  {name}\n      {str(e)[:400]}")
        except Exception as e:
            failures += 1
            print(f"ERROR {name}\n      {type(e).__name__}: {e}")
    print(f"\n{failures} failing")
    sys.exit(1 if failures else 0)
