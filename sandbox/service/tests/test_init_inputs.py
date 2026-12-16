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

"""get_init_inputs() comes in two shapes and length cannot tell them apart.

Our distillation corpus writes `[[args], {kwargs}]`. KernelBench writes the
arguments flat: `return [in_channels, out_channels, kernel_size, bias_shape]`.
Reading "length 2" as (args, kwargs) breaks every flat two-argument problem -
11 of KernelBench's 200 level1/level2 tasks, which would otherwise be recorded
as "the NPU does not support this" when the parser is what failed.

The shapes are distinguishable by structure: the pair form has a sequence first
and a mapping second. Nothing else does.
"""
import sys

from eval_template_stubs import import_eval_template  # noqa: E402

eval_template = import_eval_template()

split = eval_template.split_init_inputs


def test_corpus_pair_form():
    """`[[0.0, 1.0], {}]` - what the distillation corpus emits."""
    assert split([[0.0, 1.0], {}]) == ([0.0, 1.0], {})


def test_corpus_pair_form_with_kwargs():
    assert split([[8], {"eps": 1e-5}]) == ([8], {"eps": 1e-5})


def test_kernelbench_two_flat_args():
    """level1/35_GroupNorm_ returns [num_features, num_groups].

    The old length test read this as args=64, kwargs=8 and called
    Model(*64, **8), which raises TypeError before the kernel is ever reached.
    """
    assert split([64, 8]) == ([64, 8], {})


def test_kernelbench_many_flat_args():
    """level2/1_Conv2D_ReLU_BiasAdd returns four positional arguments."""
    assert split([64, 128, 3, (128, 1, 1)]) == ([64, 128, 3, (128, 1, 1)], {})


def test_empty():
    assert split([]) == ([], {})


def test_single_flat_arg():
    assert split([64]) == ([64], {})


def test_bare_scalar():
    assert split(64) == ([64], {})


def test_two_lists_are_not_a_pair():
    """Two sequence arguments are flat args; only a trailing mapping makes a pair."""
    assert split([[1, 2], [3, 4]]) == ([[1, 2], [3, 4]], {})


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
