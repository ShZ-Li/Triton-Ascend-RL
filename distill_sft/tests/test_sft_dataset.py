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

"""Building one training file out of several distillation runs.

The rescaled corpus grew its operators from the original one and kept their
ids, so 2445 ids appear in both runs. Merging on id would silently drop half
of what the rescaling was for: an operator at 12288 elements and the same
operator at 50 million are two different lessons, and the large one is the
lesson the model is missing.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_sft_dataset import samples_from_run  # noqa: E402


def _run(tmp, name, operators):
    """A run directory holding exactly what the builder reads."""
    run = Path(tmp) / name
    run.mkdir(parents=True)
    with open(run / "eval.jsonl", "w") as ev, \
         open(run / "distil.jsonl", "w") as ds, \
         open(run / "responses.jsonl", "w") as rs:
        for op in operators:
            ev.write(json.dumps({"name": op["id"], "ok": op.get("ok", True)}) + "\n")
            ds.write(json.dumps({"id": op["id"], "dataset": "1to3ops",
                                 "total_tokens": op.get("tokens", 5000)}) + "\n")
            rs.write(json.dumps({"id": op["id"], "attempts": [{
                "request": {"messages": [{"content": op.get("instruction", "port this")}]},
                "response": {"choices": [{"message": {
                    "reasoning_content": op.get("reasoning", "think"),
                    "content": "```python\nk\n```"}}]},
            }]}) + "\n")
    return run


def test_only_operators_that_passed_the_sandbox_are_kept():
    with tempfile.TemporaryDirectory() as tmp:
        run = _run(tmp, "a", [{"id": "1"}, {"id": "2", "ok": False}])
        rows, stats = samples_from_run(run)
        assert [r["id"] for r in rows] == ["a:1"]
        assert stats["kept"] == 1


def test_the_same_id_in_two_runs_stays_two_samples():
    """Both runs call it 1219; one is the original shape, one is rescaled."""
    with tempfile.TemporaryDirectory() as tmp:
        first, _ = samples_from_run(_run(tmp, "sft_full", [{"id": "1219"}]))
        second, _ = samples_from_run(_run(tmp, "rescaled_sft_full", [{"id": "1219"}]))
        ids = {r["id"] for r in first + second}
        assert ids == {"sft_full:1219", "rescaled_sft_full:1219"}


def test_a_sample_over_the_training_window_is_dropped():
    """seq_len is 16384; a longer sample would be truncated mid-kernel."""
    with tempfile.TemporaryDirectory() as tmp:
        run = _run(tmp, "a", [{"id": "1", "tokens": 22687}, {"id": "2", "tokens": 7000}])
        rows, stats = samples_from_run(run, max_tokens=16384)
        assert [r["id"] for r in rows] == ["a:2"]
        assert stats["dropped_long"] == 1


def test_an_answer_with_no_reasoning_is_dropped():
    """The trace is the thing being distilled; without it there is no lesson."""
    with tempfile.TemporaryDirectory() as tmp:
        run = _run(tmp, "a", [{"id": "1", "reasoning": ""}])
        rows, stats = samples_from_run(run)
        assert rows == []
        assert stats["dropped_untraced"] == 1


def test_the_worked_example_is_stripped_from_the_instruction():
    """~1000 tokens of scaffold the student is supposed to internalise."""
    marker = "\nWorked example - this port passed the harness:"
    with tempfile.TemporaryDirectory() as tmp:
        run = _run(tmp, "a", [{"id": "1", "instruction": f"port this{marker}\nblah"}])
        rows, _ = samples_from_run(run)
        assert rows[0]["instruction"] == "port this\n"
        kept, _ = samples_from_run(run, keep_example=True)
        assert marker in kept[0]["instruction"]


def test_the_trace_is_wrapped_so_loss_covers_it():
    with tempfile.TemporaryDirectory() as tmp:
        run = _run(tmp, "a", [{"id": "1", "reasoning": "because"}])
        rows, _ = samples_from_run(run)
        assert rows[0]["output"].startswith("<think>\nbecause\n</think>\n\n")
        assert rows[0]["output"].endswith("```python\nk\n```")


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


def test_builder_rejects_empty_training_corpus(tmp_path):
    import subprocess
    run = _run(tmp_path, "empty", [{"id": "bad", "ok": False}])
    target = tmp_path / "empty.jsonl"
    result = subprocess.run([sys.executable, ROOT / "build_sft_dataset.py", "--run",
                             run, "--out", target], capture_output=True, text=True)
    assert result.returncode != 0 and "No eligible samples" in result.stderr
    assert not target.exists()
