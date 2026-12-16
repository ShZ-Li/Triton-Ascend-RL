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

"""The one prompt a benchmark run is allowed to use.

generate.py once defaulted to a deployed copy of the template while its own
docstring and the README named the template in the tree. Editing the template
and re-running the benchmark then scored the model against the previous prompt,
and nothing said so: load_prompt only checks that a {code} placeholder is there,
never which template it came from.
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.training_prompt import TRAINING_PROMPT, load_prompt  # noqa: E402


def test_it_resolves_to_the_template_the_distillation_owns():
    assert TRAINING_PROMPT.is_file(), f"{TRAINING_PROMPT} does not exist"
    assert TRAINING_PROMPT == ROOT / "training_prompt.md", (
        f"{TRAINING_PROMPT} is not the template the SFT and RL corpora were built from")


def test_the_template_it_points_at_is_a_real_prompt():
    assert "{code}" in load_prompt(TRAINING_PROMPT)


def test_a_template_without_the_placeholder_is_refused():
    f = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False)
    f.write("Write a Triton kernel. No reference here.")
    f.close()
    try:
        load_prompt(f.name)
    except ValueError as e:
        assert "placeholder" in str(e)
        return
    raise AssertionError("a prompt with nowhere to put the operator was accepted")


def test_neither_generation_script_carries_a_path_of_its_own():
    """Both defaults are the constant above.

    This one asserts on the text rather than on what the script resolves,
    because the failure it guards is exactly a second path written out by hand:
    a resolved default cannot see the copy it was supposed not to be.
    """
    for name in ("generate.py", "generate_api.py"):
        source = (ROOT / name).read_text()
        assert "/user/" not in source and "/workspace/" not in source, (
            f"{name} hardcodes a deployment path; where a copy of the template "
            "lives is a deployment decision and belongs in run_generate.sh")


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
