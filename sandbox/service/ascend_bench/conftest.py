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

import site
from pathlib import Path

project_root = Path(__file__).parent.parent
site.addsitedir(str(project_root))

import pytest


@pytest.fixture
def torch_reference_code():
    """PyTorch reference: plain eager add, plus the input factories the eval
    subprocess imports from this module."""
    return '''
import torch
import torch.nn as nn


class VectorAdd(nn.Module):
    def forward(self, a, b):
        return a + b


def get_init_inputs():
    return [[], {}]


def get_inputs():
    return [torch.randn(4096), torch.randn(4096)]
'''


@pytest.fixture
def triton_npu_code():
    """Triton kernel that runs on Ascend through triton-ascend."""
    return '''
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


class VectorAddTriton(nn.Module):
    def forward(self, a, b):
        out = torch.empty_like(a)
        n_elements = out.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        add_kernel[grid](a, b, out, n_elements, BLOCK_SIZE=1024)
        return out
'''


@pytest.fixture
def triton_npu_code_variant():
    """A second, different kernel: used to tell shared-artifact cost apart from
    per-kernel cost."""
    return '''
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def mul_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


class VectorAddTriton(nn.Module):
    def forward(self, a, b):
        out = torch.empty_like(a)
        n_elements = out.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        mul_add_kernel[grid](a, b, out, n_elements, BLOCK_SIZE=1024)
        return out
'''
