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

"""A trivial Triton kernel whose only job is to populate the shared cache.

It lives in its own module because triton.jit resolves names from the module
globals of wherever the kernel is defined -- a kernel defined inside a function
cannot see a function-local `tl`. device_backend.py cannot import triton at
module level (it must stay importable with no accelerator stack), so the kernel
moves here and is loaded by path when warmup actually runs.
"""

import triton
import triton.language as tl


@triton.jit
def warmup_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=mask), mask=mask)
