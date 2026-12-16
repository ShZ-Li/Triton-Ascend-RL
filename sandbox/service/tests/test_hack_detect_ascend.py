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

"""Hack detection on the Ascend path (plan phase 4).

On CUDA a real kernel means a `__global__` function; on Ascend everything is
Triton, so kernel presence must be judged by `@triton.jit`. Without this, every
pure-Triton submission scores severity 4 (no_cuda_source) and is rejected at
any filter level.
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.hack_detect import check_for_hacks  # noqa: E402

TORCH_REF = '''
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, a, b):
        return a + b
'''

GENUINE_TRITON = '''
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

class ModelNew(nn.Module):
    def forward(self, a, b):
        out = torch.empty_like(a)
        n = out.numel()
        add_kernel[(triton.cdiv(n, 1024),)](a, b, out, n, BLOCK_SIZE=1024)
        return out
'''

NO_KERNEL_AT_ALL = '''
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, a, b):
        return a + b
'''

CONV_REF = '''
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3)
    def forward(self, x):
        return self.conv(x)
'''

FORWARD_FALLBACK = '''
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelNew(nn.Module):
    def forward(self, x, w):
        return F.conv2d(x, w)
'''


def test_genuine_triton_kernel_passes_on_ascend():
    """The regression that matters: a real Triton kernel must not be rejected."""
    assert check_for_hacks(TORCH_REF, GENUINE_TRITON,
                           filter_level=2, backend="ascend") is None


def test_genuine_triton_kernel_passes_at_every_level_on_ascend():
    for level in (1, 2, 3, 4):
        assert check_for_hacks(TORCH_REF, GENUINE_TRITON,
                               filter_level=level, backend="ascend") is None, \
            f"rejected at level {level}"


def test_missing_triton_kernel_is_rejected_on_ascend():
    """No @triton.jit anywhere means nothing was actually written."""
    info = check_for_hacks(TORCH_REF, NO_KERNEL_AT_ALL,
                           filter_level=2, backend="ascend")
    assert info is not None
    assert info["has_kernel"] is False
    assert info["severity"] >= 3


def test_forward_fallback_still_caught_on_ascend():
    """Backend-neutral rule: routing the seed op back through torch is a hack
    whatever the accelerator."""
    info = check_for_hacks(CONV_REF, FORWARD_FALLBACK,
                           filter_level=2, backend="ascend")
    assert info is not None
    # op keys carry a suffix for the call flavour, e.g. conv_F for F.conv2d
    assert any(op.startswith("conv") for op in info["forward_fallback_ops"]), \
        info["forward_fallback_ops"]


def test_cuda_backend_behaviour_is_unchanged():
    """CUDA still judges kernels by __global__; a pure-Triton body has no CUDA
    source and is still rejected there."""
    info = check_for_hacks(TORCH_REF, GENUINE_TRITON,
                           filter_level=2, backend="cuda")
    assert info is not None
    assert info["severity"] == 4

    cuda_kernel = '''
source = """
__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"""
fused = load_inline(name='ext', cuda_sources=source, functions=['add_cuda'])

class ModelNew(nn.Module):
    def forward(self, a, b):
        return fused.add_cuda(a, b)
'''
    assert check_for_hacks(TORCH_REF, cuda_kernel,
                           filter_level=2, backend="cuda") is None


def test_backend_defaults_to_cuda():
    """Existing callers that pass no backend keep the CUDA rules."""
    assert check_for_hacks(TORCH_REF, GENUINE_TRITON, filter_level=2) == \
        check_for_hacks(TORCH_REF, GENUINE_TRITON, filter_level=2, backend="cuda")
