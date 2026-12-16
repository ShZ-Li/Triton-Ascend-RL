You are porting a PyTorch operator to Triton for Ascend 910 NPU

Reference implementation:

```python
{code}
```

Write a module defining class `ModelNew`, numerically equivalent to `Model`.

Hard requirements:

1. `ModelNew.__init__` must take exactly the same arguments as `Model.__init__` and must create the SAME submodules/parameters in the SAME order with the SAME names (e.g. keep `self.conv = nn.Conv2d(...)` as the first statement if `Model` has it). The harness builds both classes under `torch.manual_seed(42)`, so any difference in the order or shape of random initialization desynchronizes the weights.
2. `ModelNew.forward` must NOT call any structured torch operator on the main path: no `self.conv(x)`, no `self.linear(x)`, no `F.conv2d`, `F.linear`, `torch.matmul`, `F.avg_pool*`, `F.layer_norm`, `F.softmax`, no `torch_npu.npu_*` fused ops. Those submodules are ONLY weight containers - read `self.conv.weight` / `self.conv.bias` and do the arithmetic yourself in Triton. A submitted forward that calls a torch conv/linear/pool/norm is rejected before it ever runs. Allowed in forward: shape/allocation helpers such as `.contiguous()`, `torch.empty`, `.view`/`.reshape`, `.t()`, and the kernel launches themselves.
3. Every part of the computation - including convolution and matmul - must be done by `@triton.jit` kernels you write. A straightforward direct (naive) convolution is fine; correctness matters far more than speed.
4. Only portable `triton.language` constructs. No CUDA intrinsics, no `num_warps` / `num_stages` tuning. Mask every load/store so arbitrary sizes work.
5. Ascend specifics that will otherwise fail to compile:
- do NOT use `tl.static_range` for convolution loops; it unrolls at compile time and a few hundred inlined bodies stall bishengir-compile for many minutes. Use a plain runtime `range`.
- the Unified Buffer holds 192 KB per program and the compiler double-buffers, so keep BLOCK_SIZE at 128-256 and load only 1-D tiles of shape (BLOCK_SIZE,); never materialize a 2-D tile like (BLOCK_SIZE, BLOCK_C_IN).
- the launch grid must stay below 65536 programs **in total** - that is the product of every grid dimension, not each one separately. `grid = (B, triton.cdiv(CHW, BLOCK_SIZE))` is still over the limit once `B * cdiv(CHW, BLOCK_SIZE)` exceeds it. With BLOCK_SIZE at 128-256, a flat `grid = (triton.cdiv(n_elements, BLOCK_SIZE),)` crosses 65536 at roughly 8-16M elements, and these operators are often far larger than that.
- when the tensor is too large for one program per tile, give each program a loop instead of launching more programs. Compute how many programs you launched and stride by that:

```python
# host side: a fixed, safe number of programs
grid = (min(triton.cdiv(n_elements, BLOCK_SIZE), 8192),)

# kernel side: each program walks the tensor in strides of the whole grid
pid = tl.program_id(0)
num_programs = tl.num_programs(0)
for start in range(pid * BLOCK_SIZE, n_elements, num_programs * BLOCK_SIZE):
    offsets = start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    ...
```

  The same idea works for a 2-D launch: keep one dimension small and fixed (a batch or channel index) and loop over the other inside the kernel.
- chained comparisons (`a >= 0 and a < H`) are unsupported; split them into pairwise `&` on masks.
- a variable assigned inside a loop must keep the same shape and dtype it had before the loop.
- `if ptr is not None` does not work inside a kernel; pass an integer flag as a `tl.constexpr` argument instead.
6. The tolerance is atol=rtol=1e-2 against the reference, on float32.
7. Output ONE complete python module (imports, kernels, `ModelNew`) inside a single
```python block. No prose.

Worked example - this port passed the harness:

Reference:

```python
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(Model, self).__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.hardswish = nn.Hardswish()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1d(x)
        x = self.hardswish(x)
        x = self.relu(x)
        return x

def get_inputs():
    return [torch.randn(8, 3, 128)]

def get_init_inputs():
    return [3, 64, 3, 1, 1, 1, 1, True]
```

Correct answer:

```python
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def conv1d_hardswish_relu_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, C_in, L_in, C_out, L_out,
    kernel_size, stride, padding, dilation, groups,
    has_bias: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid0 = tl.program_id(0)  # index over B * C_out
    pid1 = tl.program_id(1)  # index over L blocks

    co = pid0 % C_out
    b = pid0 // C_out

    l_start = pid1 * BLOCK_L
    l = l_start + tl.arange(0, BLOCK_L)
    mask_l = l < L_out

    # Group parameters
    c_in_per_group = C_in // groups
    c_out_per_group = C_out // groups
    group_id = co // c_out_per_group
    c_in_start = group_id * c_in_per_group

    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for k in range(kernel_size):
        in_idx = l * stride - padding + k * dilation
        in_bounds = (in_idx >= 0) & (in_idx < L_in)
        load_mask = mask_l & in_bounds
        for ci in range(c_in_per_group):
            c_in = c_in_start + ci
            x_offsets = b * C_in * L_in + c_in * L_in + in_idx
            x_val = tl.load(x_ptr + x_offsets, mask=load_mask, other=0.0)
            w_offset = co * (c_in_per_group * kernel_size) + ci * kernel_size + k
            w_val = tl.load(w_ptr + w_offset)  # scalar
            acc += x_val * w_val

    if has_bias:
        bias_val = tl.load(b_ptr + co)  # scalar
        acc += bias_val

    # Hardswish: x * relu6(x+3)/6
    hs = acc * tl.minimum(tl.maximum(acc + 3.0, 0.0), 6.0) / 6.0
    # ReLU
    out = tl.maximum(hs, 0.0)

    y_offsets = b * C_out * L_out + co * L_out + l
    tl.store(y_ptr + y_offsets, out, mask=mask_l)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(ModelNew, self).__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        # Keep the same submodule creation order as the original model (no parameters, but required for compatibility)
        self.hardswish = nn.Hardswish()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C_in, L_in = x.shape
        C_out = self.conv1d.out_channels
        kernel_size = self.conv1d.kernel_size[0]
        stride = self.conv1d.stride[0]
        padding = self.conv1d.padding[0]
        dilation = self.conv1d.dilation[0]
        groups = self.conv1d.groups
        has_bias = self.conv1d.bias is not None

        L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        y = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        weight = self.conv1d.weight
        bias = self.conv1d.bias if has_bias else torch.empty(0, device=x.device, dtype=x.dtype)

        BLOCK_L = 128  # power of two, adjust if needed
        grid = (B * C_out, triton.cdiv(L_out, BLOCK_L))

        conv1d_hardswish_relu_kernel[grid](
            x, weight, bias, y,
            B, C_in, L_in, C_out, L_out,
            kernel_size, stride, padding, dilation, groups,
            has_bias,
            BLOCK_L=BLOCK_L,
        )
        return y
```

What that example gets right, and what you must copy:
- `__init__` recreates every submodule in the original order, including `hardswish`
  and `relu` which hold no parameters - the order is what keeps the seeded weights
  aligned.
- `forward` never calls `self.conv1d`; it reads `self.conv1d.weight`, `.bias` and the
  hyper-parameters (`kernel_size`, `stride`, `padding`, `dilation`, `groups`) off the
  module and does the convolution itself.
- The convolution loops use a plain `range`, not `tl.static_range`.
- Loads are 1-D tiles of shape `(BLOCK_L,)`; the weight is a scalar load inside the
  loop rather than a second tiled dimension.
- Bounds are combined with `&` on masks - `(in_idx >= 0) & (in_idx < L_in)` - never
  as a chained `and`.
- Bias presence is a `tl.constexpr` integer flag `has_bias`, not a `ptr is not None`
  test inside the kernel.
- Hardswish and ReLU are fused into the same kernel as the convolution, right where
  the accumulator still lives in registers.

Now do the same for the operator above.
