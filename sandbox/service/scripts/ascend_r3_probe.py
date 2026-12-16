#!/usr/bin/env python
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

"""R3: can Triton kernels be compiled WITHOUT an Ascend device?

The CUDA path owes its 4.1x speedup to compiling on CPU workers while the
GPUs stay free (TORCH_CUDA_ARCH_LIST lets nvcc skip device queries). This
script decides whether the same split holds on Ascend, by answering three
questions in increasing order of what the sandbox actually needs:

  A  With ASCEND_RT_VISIBLE_DEVICES="", can the triton driver initialise
     and report a compilation target at all?
  B  With no device, can a kernel be compiled to a .npubin via an explicit
     target (no driver probing)?
  C  The one that matters: does a cache populated by a device-less process
     get HIT by a later process that does have a device? Measured as
     first-call latency, cold vs warm.

Run on the NPU box:
    python scripts/ascend_r3_probe.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time

WORKDIR = tempfile.mkdtemp(prefix="r3_probe_")

# The kernel must live in a real file: triton.jit reads the decorated
# function's source, which exec()'d code does not have.
KERNEL_MODULE = textwrap.dedent('''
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
''')

with open(os.path.join(WORKDIR, "kern.py"), "w") as f:
    f.write(KERNEL_MODULE)


def run(script_body, env_extra, timeout=900, tag=""):
    path = os.path.join(WORKDIR, f"step_{tag}.py")
    with open(path, "w") as f:
        f.write(f"import sys; sys.path.insert(0, {WORKDIR!r})\n" + script_body)
    env = dict(os.environ)
    env.update(env_extra)
    p = subprocess.run([sys.executable, path], capture_output=True, text=True,
                       timeout=timeout, env=env)
    parsed = None
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                pass
    return {"rc": p.returncode, "parsed": parsed,
            "stdout_tail": p.stdout[-1500:], "stderr_tail": p.stderr[-1500:]}


# ---------------------------------------------------------------- A: driver

A_SCRIPT = textwrap.dedent('''
    import json, os, traceback
    out = {"visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "<unset>")}
    try:
        import triton
        from triton.backends import backends
        out["backends"] = sorted(backends.keys())
        try:
            drv = triton.runtime.driver.active
            out["driver_active"] = type(drv).__name__
            out["current_target"] = str(drv.get_current_target())
        except Exception as e:
            out["driver_error"] = f"{type(e).__name__}: {e}"
        try:
            from triton.backends.compiler import GPUTarget
            out["gputarget_fields"] = list(GPUTarget._fields) if hasattr(GPUTarget, "_fields") \\
                else str(GPUTarget.__init__.__doc__)
        except Exception as e:
            out["gputarget_error"] = f"{type(e).__name__}: {e}"
    except Exception as e:
        out["fatal"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-800:]
    print(json.dumps(out))
''')


# ------------------------------------------------------- B: explicit target

B_SCRIPT = textwrap.dedent('''
    import json, os, time, traceback
    out = {"visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "<unset>")}
    try:
        import triton
        from kern import add_kernel
        t0 = time.perf_counter()
        sig = {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32",
               "n_elements": "i32", "BLOCK_SIZE": "constexpr"}
        src = triton.compiler.ASTSource(fn=add_kernel, signature=sig,
                                        constants={"BLOCK_SIZE": 1024})
        try:
            compiled = triton.compile(src)
            out["compile_no_target"] = {"ok": True,
                                        "elapsed_s": round(time.perf_counter() - t0, 2),
                                        "asm": sorted(getattr(compiled, "asm", {}).keys())}
        except Exception as e:
            out["compile_no_target"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

        # Explicit target: no driver probing at all
        try:
            from triton.backends.compiler import GPUTarget
            t1 = time.perf_counter()
            target = GPUTarget("npu", "Ascend910B3", 32)
            compiled = triton.compile(src, target=target)
            out["compile_explicit_target"] = {"ok": True,
                                              "elapsed_s": round(time.perf_counter() - t1, 2),
                                              "asm": sorted(getattr(compiled, "asm", {}).keys())}
        except Exception as e:
            out["compile_explicit_target"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    except Exception as e:
        out["fatal"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(out))
''')


# ------------------------------------------------ C: cross-process cache hit

C_RUN_SCRIPT = textwrap.dedent('''
    import json, os, time, traceback
    out = {"cache": os.environ.get("TRITON_CACHE_DIR")}
    try:
        import torch, torch_npu, triton
        from kern import add_kernel
        dev = torch.device("npu:0")
        torch.npu.set_device(dev)
        n = 4096
        x = torch.randn(n, device=dev); y = torch.randn(n, device=dev)
        o = torch.empty_like(x)
        t0 = time.perf_counter()
        add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK_SIZE=1024)
        torch.npu.synchronize()
        out["first_call_s"] = round(time.perf_counter() - t0, 3)
        out["correct"] = bool(torch.allclose(o, x + y, atol=1e-3, rtol=1e-3))
        files = []
        for root, _, fs in os.walk(out["cache"] or ""):
            files += [f for f in fs]
        out["cache_files"] = len(files)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(out))
''')

C_COMPILE_ONLY = textwrap.dedent('''
    import json, os, time, traceback
    out = {"cache": os.environ.get("TRITON_CACHE_DIR"),
           "visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "<unset>")}
    try:
        import triton
        from kern import add_kernel
        from triton.backends.compiler import GPUTarget
        sig = {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32",
               "n_elements": "i32", "BLOCK_SIZE": "constexpr"}
        src = triton.compiler.ASTSource(fn=add_kernel, signature=sig,
                                        constants={"BLOCK_SIZE": 1024})
        t0 = time.perf_counter()
        triton.compile(src, target=GPUTarget("npu", "Ascend910B3", 32))
        out["compile_s"] = round(time.perf_counter() - t0, 2)
        files = []
        for root, _, fs in os.walk(out["cache"] or ""):
            files += [f for f in fs]
        out["cache_files"] = len(files)
        out["ok"] = True
    except Exception as e:
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(out))
''')


def main():
    results = {}

    print("=" * 70, "\n[A] driver init with no visible device\n", "=" * 70)
    results["A_no_device"] = run(A_SCRIPT, {"ASCEND_RT_VISIBLE_DEVICES": ""}, tag="a0")
    results["A_with_device"] = run(A_SCRIPT, {"ASCEND_RT_VISIBLE_DEVICES": "0"}, tag="a1")
    for k in ("A_no_device", "A_with_device"):
        print(f"  {k}: {json.dumps(results[k]['parsed'], ensure_ascii=False)}")

    print("=" * 70, "\n[B] compile with no visible device\n", "=" * 70)
    cache_b = os.path.join(WORKDIR, "cache_b")
    results["B_no_device"] = run(B_SCRIPT,
                                 {"ASCEND_RT_VISIBLE_DEVICES": "",
                                  "TRITON_CACHE_DIR": cache_b}, tag="b0")
    print(f"  {json.dumps(results['B_no_device']['parsed'], ensure_ascii=False)}")
    if results["B_no_device"]["parsed"] is None:
        print(f"  stderr: {results['B_no_device']['stderr_tail'][-600:]}")

    print("=" * 70, "\n[C] cross-process cache reuse (the decisive test)\n", "=" * 70)
    # C1 cold: device present, empty cache -> baseline compile+run cost
    cache_cold = os.path.join(WORKDIR, "cache_cold")
    results["C1_cold_run"] = run(C_RUN_SCRIPT,
                                 {"ASCEND_RT_VISIBLE_DEVICES": "0",
                                  "TRITON_CACHE_DIR": cache_cold}, tag="c1")
    print(f"  C1 cold run: {json.dumps(results['C1_cold_run']['parsed'], ensure_ascii=False)}")

    # C2 precompile with NO device into a fresh cache
    cache_pre = os.path.join(WORKDIR, "cache_pre")
    results["C2_precompile_no_device"] = run(C_COMPILE_ONLY,
                                             {"ASCEND_RT_VISIBLE_DEVICES": "",
                                              "TRITON_CACHE_DIR": cache_pre}, tag="c2")
    print(f"  C2 precompile: {json.dumps(results['C2_precompile_no_device']['parsed'], ensure_ascii=False)}")

    # C3 warm: device present, reusing the cache C2 built
    results["C3_warm_run"] = run(C_RUN_SCRIPT,
                                 {"ASCEND_RT_VISIBLE_DEVICES": "0",
                                  "TRITON_CACHE_DIR": cache_pre}, tag="c3")
    print(f"  C3 warm run: {json.dumps(results['C3_warm_run']['parsed'], ensure_ascii=False)}")

    # Verdict
    cold = (results["C1_cold_run"]["parsed"] or {}).get("first_call_s")
    warm = (results["C3_warm_run"]["parsed"] or {}).get("first_call_s")
    pre_ok = (results["C2_precompile_no_device"]["parsed"] or {}).get("ok")
    verdict = {
        "precompile_without_device_ok": bool(pre_ok),
        "cold_first_call_s": cold,
        "warm_first_call_s": warm,
        "speedup": round(cold / warm, 2) if (cold and warm and warm > 0) else None,
    }
    if pre_ok and cold and warm and warm < cold * 0.5:
        verdict["decision"] = "PLAN 3-A: CPU precompile / NPU eval split is viable"
    elif pre_ok:
        verdict["decision"] = "PARTIAL: device-less compile works but cache reuse is weak -> inspect cache keys"
    else:
        verdict["decision"] = "PLAN 3-B: compilation requires a device; fold compile into the NPU phase"
    results["verdict"] = verdict

    out_path = "/tmp/ascend_r3_facts.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n" + "=" * 70)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=1))
    print(f"(full JSON: {out_path}; workdir kept at {WORKDIR})")


if __name__ == "__main__":
    main()
