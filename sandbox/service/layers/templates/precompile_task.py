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

"""Compile a submission's Triton kernels without occupying an accelerator.

Triton is a JIT: it compiles on first launch, and the signature it compiles for
comes from the actual arguments (dtypes, pointer alignment, integer
divisibility). So a submission's kernels cannot be compiled from its source
alone - something has to produce those arguments.

The task's own code can. Running `forward` on CPU tensors with every Triton
launch turned into a warmup compiles each kernel with the right signature and
launches nothing, so no device is touched. Two device queries have to be
stubbed for that: `run()` opens with `get_current_device()` and takes a stream,
both of which are only needed for the launch that warmup skips - the compiler
itself only needs the target, which the driver answers fine with no device.

Measured on Ascend910B3: 2.01s here, after which the real run's first call is
0.239s instead of 2.038s - a full cache hit.

This module is copied into the codespace next to device_backend.py, so it must
stay standalone and free of accelerator imports at module level.
"""

import hashlib
import os
import sys
import time
import traceback
from typing import Optional


def precompile_task(torch_code: str, triton_code: str, triton_class: str,
                    cache_dir: str, workdir: Optional[str] = None) -> dict:
    """Compile the kernels in *triton_code* into *cache_dir*, off-device.

    Returns {"ok": bool, "kernels": [...], "error": str}. Never raises:
    precompilation is an optimisation, and a failure just means the task pays
    the compile on the device instead.
    """
    result = {"ok": False, "kernels": []}

    # Belt and braces: this process must not be able to take a card even if
    # something below tries to initialise one.
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ""
    os.environ["TRITON_CACHE_DIR"] = cache_dir

    # Per-submission paths and module names. Sharing them across concurrent
    # precompiles let tasks overwrite each other's source, and a reused pool
    # worker would re-import the previous task's module out of sys.modules -
    # so some kernels got compiled several times and others not at all.
    digest = hashlib.sha256((torch_code + triton_code).encode()).hexdigest()[:16]
    workdir = workdir or os.path.join(cache_dir, "_precompile_src", digest)
    torch_module = f"pc_torch_{digest}"
    triton_module = f"pc_triton_{digest}"
    original_cwd = os.getcwd()
    try:
        os.makedirs(workdir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        # Triton spawns bishengir-compile and triton-adapter-opt, which
        # inherit this cwd and resolve paths and scratch files against it.
        # With the repo on a network mount (a shared network filesystem here) every one of those
        # lookups is a FUSE round-trip, and concurrent compiles serialise on
        # the shared directory: measured 2.6s per compile from a local cwd
        # against 11.6s at 8-way and 22.0s at 16-way from the repo, with the
        # compilers parked in D state on d_wait_lookup. Run from the task's
        # own workdir instead, which lives under the (local) cache.
        os.chdir(workdir)

        # triton.jit reads the decorated function's source, so the code has to
        # live in a real file - exec'd text fails with "could not get source".
        torch_path = os.path.join(workdir, f"{torch_module}.py")
        triton_path = os.path.join(workdir, f"{triton_module}.py")
        with open(torch_path, "w", encoding="utf-8") as f:
            f.write(torch_code)
        with open(triton_path, "w", encoding="utf-8") as f:
            f.write(triton_code)
        if workdir not in sys.path:
            sys.path.insert(0, workdir)

        # If the pool worker was prewarmed this is ~0; a multi-second reading
        # means the worker is importing torch on the task's critical path.
        _t_import = time.perf_counter()
        _torch_was_loaded = "torch" in sys.modules
        import torch  # noqa: F401
        import torch_npu  # noqa: F401  (registers the npu backend)
        import triton
        from triton.runtime.jit import JITFunction
        result["import_s"] = round(time.perf_counter() - _t_import, 2)
        result["torch_preloaded"] = _torch_was_loaded

        import importlib
        torch_mod = importlib.import_module(torch_module)
        triton_mod = importlib.import_module(triton_module)

        model_cls = getattr(triton_mod, triton_class)
        get_inputs = getattr(torch_mod, "get_inputs")
        get_init_inputs = getattr(torch_mod, "get_init_inputs", None)

        init_args, init_kwargs = [], {}
        if callable(get_init_inputs):
            init_inputs = get_init_inputs()
            if isinstance(init_inputs, (list, tuple)) and len(init_inputs) == 2:
                init_args, init_kwargs = init_inputs
            elif init_inputs:
                init_args = list(init_inputs)

        driver = triton.runtime.driver.active
        original_device = driver.get_current_device
        original_stream = driver.get_current_stream
        original_run = JITFunction.run

        compiled = []

        def warmup_only(self, *args, **kwargs):
            kwargs["warmup"] = True
            name = getattr(getattr(self, "fn", None), "__name__", None)
            if name:
                compiled.append(name)
            return original_run(self, *args, **kwargs)

        # Under warmup the device is just a cache index and the stream is
        # unused, since nothing is launched.
        driver.get_current_device = lambda: 0
        driver.get_current_stream = lambda device=None: 0
        JITFunction.run = warmup_only
        _t_compile = time.perf_counter()
        try:
            model = model_cls(*init_args, **init_kwargs)
            model(*get_inputs())          # CPU tensors; launches become warmups
        finally:
            driver.get_current_device = original_device
            driver.get_current_stream = original_stream
            JITFunction.run = original_run

        result["ok"] = bool(compiled)
        result["kernels"] = compiled
        result["compile_s"] = round(time.perf_counter() - _t_compile, 2)
        if not compiled:
            result["error"] = "no triton kernel was launched during forward"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-1500:]
    finally:
        # Pool workers are reused, so a leaked chdir would follow the next task.
        os.chdir(original_cwd)

    return result


def compile_cuda_extension(code: str, build_dir: str, arch: str) -> dict:
    """Build a load_inline CUDA extension without a GPU.

    nvcc is AOT: TORCH_CUDA_ARCH_LIST tells it what to target, so no device is
    queried. This is why the CUDA path could always precompile on CPU workers,
    and why the Triton path needed a different mechanism.
    """
    result = {"ok": False}
    try:
        os.makedirs(build_dir, exist_ok=True)
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch
        os.environ["TORCH_USE_CUDA_DSA"] = "1"

        injected = (
            "import os\n"
            f"os.environ['TORCH_EXTENSIONS_DIR'] = '{build_dir}'\n"
            + code
        )
        context = {}
        compile(injected, "<string>", "exec")
        exec(injected, context)
        result["ok"] = True
    except SyntaxError as e:
        result["error"] = f"Syntax error in torch code: {e}"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-1500:]
    return result


def main():
    """Entry point for running as a subprocess: reads one JSON job on stdin."""
    import json

    payload = json.loads(sys.stdin.readline())
    outcome = precompile_task(
        torch_code=payload["torch_code"],
        triton_code=payload["triton_code"],
        triton_class=payload["triton_class"],
        cache_dir=payload["cache_dir"],
        workdir=payload.get("workdir"),
    )
    print("===PRECOMPILE_JSON_START===")
    print(json.dumps(outcome))
    print("===PRECOMPILE_JSON_END===")


if __name__ == "__main__":
    main()
