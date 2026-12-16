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
4. Only portable `triton.language` constructs. No CUDA intrinsics. Mask every load/store so arbitrary sizes work.
5. Output ONE complete python module (imports, kernels, `ModelNew`) inside a single
```python block. No prose.
