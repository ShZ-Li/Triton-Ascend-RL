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

"""Structural guards for the benchmark workloads.

The benchmark's whole premise is that no two tasks share a kernel - if they
did, it would measure the Triton cache instead of the service. These tests
pin that property, and pin the shape of the generated code that the eval
pipeline depends on (class names, a real @triton.jit definition).
"""
import ast
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from ascend_bench.throughput import KERNELS, make_task


@pytest.mark.parametrize("kernel", sorted(KERNELS))
def test_generated_code_parses(kernel):
    torch_code, triton_code = make_task(0, kernel)
    ast.parse(torch_code)
    ast.parse(triton_code)


@pytest.mark.parametrize("kernel", sorted(KERNELS))
def test_contract_with_the_eval_pipeline(kernel):
    """The pipeline instantiates these names by string, so they must exist."""
    torch_code, triton_code = make_task(0, kernel)
    torch_names = {n.name for n in ast.walk(ast.parse(torch_code))
                   if isinstance(n, ast.ClassDef)}
    triton_names = {n.name for n in ast.walk(ast.parse(triton_code))
                    if isinstance(n, ast.ClassDef)}
    assert "Model" in torch_names
    assert "ModelNew" in triton_names
    for helper in ("get_inputs", "get_init_inputs"):
        assert helper in torch_code


@pytest.mark.parametrize("kernel", sorted(KERNELS))
def test_kernel_names_are_unique_per_task(kernel):
    """Two tasks sharing a kernel name would share a cache entry."""
    names = []
    for index in range(4):
        _, triton_code = make_task(index, kernel)
        jitted = [n.name for n in ast.walk(ast.parse(triton_code))
                  if isinstance(n, ast.FunctionDef)
                  and any(_is_triton_jit(d) for d in n.decorator_list)]
        assert jitted, "no @triton.jit function found"
        names.extend(jitted)
    assert len(set(names)) == len(names), f"duplicate kernel names: {names}"


def _is_triton_jit(decorator):
    node = decorator.func if isinstance(decorator, ast.Call) else decorator
    return isinstance(node, ast.Attribute) and node.attr == "jit"


def test_gemm_actually_uses_dot():
    """A GEMM without tl.dot would not exercise the cube unit at all."""
    _, triton_code = make_task(0, "gemm")
    assert "tl.dot" in triton_code


def test_unknown_kernel_is_rejected():
    with pytest.raises(KeyError):
        make_task(0, "no-such-kernel")
