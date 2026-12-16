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

"""Ascend environment probe for the triton-ascend port (plan phase 0).

Answers the open questions in ASCEND_PORT_PLAN.md that cannot be resolved
without real hardware:

  Q1  toolchain versions (CANN / torch_npu / triton-ascend)
  Q2  device discovery: torch_npu API vs `npu-smi info -l` output shape
  Q3  timing primitive: is torch.npu.Event(enable_timing=True) usable?
  Q4  baseline: does a Triton kernel compile and run correctly on the NPU?
      (R3 — compiling without a device — is answered by ascend_r3_probe.py)
  Q5  is TRITON_CACHE_DIR honoured, so content-hash cache dirs can isolate
      per-task build artifacts?
  Q6  does ASCEND_RT_VISIBLE_DEVICES isolate a child process to one card?

Each probe is independent: a failure is a RESULT, not a crash. Run with:

    python scripts/ascend_env_probe.py            # full probe
    python scripts/ascend_env_probe.py --json     # machine-readable only
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
import traceback

RESULTS = {}


def probe(name):
    """Register a probe; record ok/error instead of propagating."""
    def deco(fn):
        def wrapped():
            print(f"\n{'=' * 70}\n[{name}]\n{'=' * 70}")
            try:
                value = fn()
                RESULTS[name] = {"ok": True, "value": value}
                print(f"-> OK: {json.dumps(value, ensure_ascii=False, default=str)[:600]}")
            except Exception as e:
                RESULTS[name] = {
                    "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(),
                }
                print(f"-> FAILED: {type(e).__name__}: {e}")
        wrapped.probe_name = name
        return wrapped
    return deco


def _run(cmd, timeout=60):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return {"rc": p.returncode, "stdout": p.stdout[-4000:], "stderr": p.stderr[-2000:]}


# ---------------------------------------------------------------- Q1 versions

@probe("q1_versions")
def q1_versions():
    import importlib
    out = {
        "python": sys.version.split()[0],
        "platform": os.uname().machine,
        "ASCEND_HOME_PATH": os.environ.get("ASCEND_HOME_PATH"),
        "ASCEND_TOOLKIT_HOME": os.environ.get("ASCEND_TOOLKIT_HOME"),
    }
    for mod in ("torch", "torch_npu", "triton"):
        try:
            m = importlib.import_module(mod)
            out[mod] = getattr(m, "__version__", "unknown")
            out[f"{mod}_path"] = getattr(m, "__file__", None)
        except Exception as e:
            out[mod] = f"MISSING ({type(e).__name__}: {e})"

    # triton-ascend ships as a triton backend; the distribution name differs
    try:
        from importlib.metadata import distributions
        dists = {d.metadata["Name"].lower(): d.version for d in distributions()
                 if d.metadata.get("Name")}
        out["dist_triton_ascend"] = dists.get("triton-ascend", "NOT INSTALLED")
        out["dist_triton"] = dists.get("triton", "NOT INSTALLED")
        out["dist_torch_npu"] = dists.get("torch-npu", "NOT INSTALLED")
    except Exception as e:
        out["dist_error"] = str(e)

    # which triton backends are registered
    try:
        import triton
        from triton.backends import backends
        out["triton_backends"] = sorted(backends.keys())
    except Exception as e:
        out["triton_backends"] = f"unavailable: {type(e).__name__}: {e}"

    cann_ver = os.path.join(
        os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"),
        "version.cfg")
    if os.path.exists(cann_ver):
        with open(cann_ver) as f:
            out["cann_version_cfg"] = f.read().strip()[:500]
    return out


# ---------------------------------------------------------------- Q2 devices

@probe("q2_device_discovery")
def q2_device_discovery():
    out = {}
    out["npu_smi_on_path"] = shutil.which("npu-smi") is not None
    if out["npu_smi_on_path"]:
        out["npu_smi_info"] = _run("npu-smi info")
        out["npu_smi_list"] = _run("npu-smi info -l")
        out["npu_smi_mapping"] = _run("npu-smi info -m")

    import torch
    import torch_npu  # noqa: F401  (registers the npu backend)
    out["npu_is_available"] = torch.npu.is_available()
    out["npu_device_count"] = torch.npu.device_count()
    names = []
    for i in range(torch.npu.device_count()):
        names.append(torch.npu.get_device_name(i))
    out["device_names"] = names
    for attr in ("get_device_capability", "get_device_properties"):
        try:
            out[attr] = str(getattr(torch.npu, attr)(0))
        except Exception as e:
            out[attr] = f"unavailable: {type(e).__name__}: {e}"
    try:
        out["soc_version"] = torch_npu._C._npu_getSocVersion()
    except Exception as e:
        out["soc_version"] = f"unavailable: {type(e).__name__}: {e}"
    return out


# ---------------------------------------------------------------- Q3 timing

@probe("q3_timing_primitive")
def q3_timing_primitive():
    import torch
    import torch_npu  # noqa: F401

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    a = torch.randn(4096, 4096, device=dev)

    out = {}

    # Path A: Event-based timing (what the CUDA path uses)
    try:
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        for _ in range(3):
            a @ a
        torch.npu.synchronize()
        samples = []
        for _ in range(10):
            start.record()
            a @ a
            end.record()
            torch.npu.synchronize()
            samples.append(start.elapsed_time(end))
        out["event_timing"] = {
            "usable": True,
            "samples_ms": [round(s, 4) for s in samples],
            "mean_ms": round(sum(samples) / len(samples), 4),
            "spread_ms": round(max(samples) - min(samples), 4),
        }
    except Exception as e:
        out["event_timing"] = {"usable": False, "error": f"{type(e).__name__}: {e}"}

    # Path B: wall-clock fallback
    try:
        for _ in range(3):
            a @ a
        torch.npu.synchronize()
        samples = []
        for _ in range(10):
            t0 = time.perf_counter()
            a @ a
            torch.npu.synchronize()
            samples.append((time.perf_counter() - t0) * 1000)
        out["perf_counter_timing"] = {
            "usable": True,
            "mean_ms": round(sum(samples) / len(samples), 4),
            "spread_ms": round(max(samples) - min(samples), 4),
        }
    except Exception as e:
        out["perf_counter_timing"] = {"usable": False, "error": f"{type(e).__name__}: {e}"}

    return out


# ------------------------------------------------- Q4 (R3) offline compilation

TRITON_ADD_KERNEL = textwrap.dedent('''
    import torch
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


@probe("q4_on_device_run")
def q4_on_device_run():
    """Baseline: does a Triton kernel compile AND run correctly on the NPU?

    The kernel is written to a real module first — triton.jit reads the
    decorated function's source, which exec()'d code does not have.
    """
    import torch
    import torch_npu  # noqa: F401
    import triton

    kern_dir = "/tmp/_probe_kern"
    os.makedirs(kern_dir, exist_ok=True)
    with open(os.path.join(kern_dir, "probe_kern.py"), "w") as f:
        f.write(TRITON_ADD_KERNEL)
    if kern_dir not in sys.path:
        sys.path.insert(0, kern_dir)
    from probe_kern import add_kernel

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    n = 4096
    x = torch.randn(n, device=dev)
    y = torch.randn(n, device=dev)
    out = torch.empty_like(x)

    t0 = time.perf_counter()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    torch.npu.synchronize()
    first_call_s = time.perf_counter() - t0

    ok = torch.allclose(out, x + y, atol=1e-3, rtol=1e-3)
    return {
        "correct": bool(ok),
        "max_abs_diff": float((out - (x + y)).abs().max()),
        "first_call_s": round(first_call_s, 3),
    }


# ---------------------------------------------------------------- Q5 cache dir

@probe("q5_cache_dir_isolation")
def q5_cache_dir_isolation():
    """Does TRITON_CACHE_DIR isolate build artifacts per task?"""
    script = TRITON_ADD_KERNEL + textwrap.dedent('''
        import torch, torch_npu, triton, os, json
        dev = torch.device("npu:0")
        torch.npu.set_device(dev)
        n = 2048
        x = torch.randn(n, device=dev); y = torch.randn(n, device=dev)
        out = torch.empty_like(x)
        add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK_SIZE=1024)
        torch.npu.synchronize()
        cache = os.environ.get("TRITON_CACHE_DIR", "")
        files = []
        for root, _, fs in os.walk(cache):
            for f in fs:
                files.append(os.path.relpath(os.path.join(root, f), cache))
        print(json.dumps({"cache_dir": cache, "n_files": len(files), "sample": sorted(files)[:20]}))
    ''')
    path = "/tmp/_probe_cache_dir.py"
    with open(path, "w") as f:
        f.write(script)

    cache = "/tmp/_probe_cache_isolated"
    shutil.rmtree(cache, ignore_errors=True)
    res = _run(f'TRITON_CACHE_DIR={cache} python {path}', timeout=600)
    parsed = None
    for line in res["stdout"].splitlines():
        if line.strip().startswith("{"):
            try:
                parsed = json.loads(line.strip())
            except json.JSONDecodeError:
                pass
    return {"parsed": parsed, "rc": res["rc"],
            "stderr_tail": res["stderr"][-800:],
            "honoured": bool(parsed and parsed.get("n_files", 0) > 0)}


# -------------------------------------------------------- Q6 device isolation

@probe("q6_visible_devices_isolation")
def q6_visible_devices_isolation():
    """Does ASCEND_RT_VISIBLE_DEVICES=N make the child see exactly one card?"""
    script = textwrap.dedent('''
        import json, torch, torch_npu, os
        print(json.dumps({
            "env": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "device_count": torch.npu.device_count(),
            "name_0": torch.npu.get_device_name(0) if torch.npu.device_count() else None,
        }))
    ''')
    path = "/tmp/_probe_visible.py"
    with open(path, "w") as f:
        f.write(script)

    results = {}
    for value in ("0", "3", "0,1"):
        res = _run(f'ASCEND_RT_VISIBLE_DEVICES={value} python {path}', timeout=300)
        parsed = None
        for line in res["stdout"].splitlines():
            if line.strip().startswith("{"):
                try:
                    parsed = json.loads(line.strip())
                except json.JSONDecodeError:
                    pass
        results[value] = parsed or {"rc": res["rc"], "stderr": res["stderr"][-400:]}
    single_ok = (results.get("0") or {}).get("device_count") == 1
    return {"per_value": results, "single_card_isolation_works": single_ok}


PROBES = [q1_versions, q2_device_discovery, q3_timing_primitive,
          q4_on_device_run, q5_cache_dir_isolation,
          q6_visible_devices_isolation]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print only the JSON summary")
    ap.add_argument("--only", help="comma-separated probe names to run")
    ap.add_argument("--out", default="/tmp/ascend_env_facts.json", help="write JSON here")
    args = ap.parse_args()

    selected = PROBES
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        selected = [p for p in PROBES if p.probe_name in wanted]

    if args.json:
        sys.stdout = open(os.devnull, "w")
    for p in selected:
        p()
    if args.json:
        sys.stdout = sys.__stdout__

    with open(args.out, "w") as f:
        json.dump(RESULTS, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'=' * 70}\nSUMMARY (full JSON written to {args.out})\n{'=' * 70}")
    for name, r in RESULTS.items():
        print(f"  {'PASS' if r['ok'] else 'FAIL'}  {name}"
              + ("" if r["ok"] else f"  <- {r['error'][:120]}"))

    print("\n  R3 (off-device compilation) is answered by "
          "scripts/ascend_r3_probe.py, run it separately.")


if __name__ == "__main__":
    main()
