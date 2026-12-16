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

"""Tests for the device backend abstraction (plan phase 1).

These run on any machine: no torch, no torch_npu, no accelerator. Device
probing is injected, so both backends are exercised from fixed samples.
"""
import ast
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.templates.device_backend import (  # noqa: E402
    AscendBackend,
    CudaBackend,
    DeviceType,
    get_backend,
)

# Real `nvidia-smi -L` output from an 8x A800 node, including a MIG-partitioned card.
NVIDIA_SMI_SAMPLE = """\
GPU 0: NVIDIA A800-SXM4-80GB (UUID: GPU-45843605-fae2-81e7-5229-99a8810d75f9)
GPU 1: NVIDIA A800-SXM4-80GB (UUID: GPU-1b2c3d4e-5f60-7182-93a4-b5c6d7e8f901)
GPU 7: NVIDIA A800-SXM4-80GB (UUID: GPU-aabbccdd-eeff-0011-2233-445566778899)
  MIG 1g.10gb Device 0: (UUID: MIG-27915ac5-4bae-5386-a89f-673fe3eb04b0)
  MIG 1g.10gb Device 3: (UUID: MIG-11111111-2222-3333-4444-555555555555)
"""

# Shape of what torch_npu reports on an 8x Ascend910B3 node (see docs/ascend_env_facts.md).
ASCEND_DEVICE_SAMPLE = [
    {"index": i, "name": "Ascend910B3", "memory_gb": 60.9} for i in range(8)
]

# Real `npu-smi info -m` output from a node with two cards visible. Physical
# NPU IDs are 6 and 7 while the logic ids torch uses are 0 and 1, so the two
# cannot be assumed equal. The Mcu rows are management controllers, not
# compute devices, and carry "-" as their logic id.
NPU_SMI_M_SAMPLE = """\
	NPU ID                         Chip ID                        Chip Logic ID                  Chip Name
	6                              0                              0                              Ascend 910B3
	6                              1                              -                              Mcu
	7                              0                              1                              Ascend 910B3
	7                              1                              -                              Mcu
"""


# ---------------------------------------------------------------- selection

def test_get_backend_explicit_names():
    assert get_backend("cuda").name == "cuda"
    assert get_backend("ascend").name == "ascend"


def test_get_backend_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("rocm")


def test_get_backend_auto_picks_the_available_one(monkeypatch):
    monkeypatch.setattr(CudaBackend, "is_available", lambda self: False)
    monkeypatch.setattr(AscendBackend, "is_available", lambda self: True)
    assert get_backend("auto").name == "ascend"

    monkeypatch.setattr(CudaBackend, "is_available", lambda self: True)
    monkeypatch.setattr(AscendBackend, "is_available", lambda self: False)
    assert get_backend("auto").name == "cuda"


def test_get_backend_auto_raises_when_none_available(monkeypatch):
    """Fail fast: a silent fallback would evaluate kernels on the wrong device."""
    monkeypatch.setattr(CudaBackend, "is_available", lambda self: False)
    monkeypatch.setattr(AscendBackend, "is_available", lambda self: False)
    with pytest.raises(RuntimeError, match="no accelerator backend"):
        get_backend("auto")


# ------------------------------------------------------------ cuda parity

def test_cuda_backend_parses_gpus_and_migs(monkeypatch):
    backend = CudaBackend()
    monkeypatch.setattr(backend, "_smi_lines",
                        lambda: NVIDIA_SMI_SAMPLE.strip().split("\n"))
    devices = {d.canonical_id: d for d in backend.list_devices()}

    assert "GPU_0_GPU-45843605-fae2-81e7-5229-99a8810d75f9" in devices
    assert "MIG_7:0_MIG-27915ac5-4bae-5386-a89f-673fe3eb04b0" in devices
    assert len(devices) == 5  # 3 GPUs + 2 MIG instances

    gpu0 = devices["GPU_0_GPU-45843605-fae2-81e7-5229-99a8810d75f9"]
    assert gpu0.device_type is DeviceType.GPU
    assert gpu0.memory_gb == 80.0
    assert gpu0.name == "NVIDIA A800-SXM4-80GB"


def test_cuda_backend_validate_by_index_uuid_and_mig_index(monkeypatch):
    backend = CudaBackend()
    monkeypatch.setattr(backend, "_smi_lines",
                        lambda: NVIDIA_SMI_SAMPLE.strip().split("\n"))

    assert backend.validate_device("1").canonical_id.startswith("GPU_1_")
    assert backend.validate_device(
        "MIG-27915ac5-4bae-5386-a89f-673fe3eb04b0").device_type is DeviceType.MIG
    assert backend.validate_device("7:3").device_type is DeviceType.MIG
    assert backend.validate_device("99") is None
    assert backend.validate_device("not-a-device") is None


def test_cuda_backend_extract_device_id():
    backend = CudaBackend()
    assert backend.extract_device_id("GPU_0_GPU-45843605-fae2") == "0"
    assert backend.extract_device_id("MIG_7:3_MIG-abc123") == "MIG-abc123"
    with pytest.raises(ValueError):
        backend.extract_device_id("NPU_0_Ascend910B3")


def test_cuda_backend_env_and_arch():
    backend = CudaBackend()
    assert backend.visible_devices_env == "CUDA_VISIBLE_DEVICES"
    assert backend.resolve_arch("Ampere") == "8.0;8.6"
    assert backend.resolve_arch("8.0") == "8.0"
    env = backend.compile_env(arch="8.0", build_dir="/tmp/build")
    assert env["TORCH_CUDA_ARCH_LIST"] == "8.0"
    assert env["TORCH_EXTENSIONS_DIR"] == "/tmp/build"


# ---------------------------------------------------------------- ascend

def test_ascend_backend_lists_npus(monkeypatch):
    backend = AscendBackend()
    monkeypatch.setattr(backend, "_probe_devices", lambda: ASCEND_DEVICE_SAMPLE)
    devices = backend.list_devices()

    assert len(devices) == 8
    assert devices[0].canonical_id == "NPU_0_Ascend910B3"
    assert devices[0].device_type is DeviceType.NPU
    assert devices[0].name == "Ascend910B3"
    assert devices[3].canonical_id == "NPU_3_Ascend910B3"


def test_ascend_backend_validate_device(monkeypatch):
    backend = AscendBackend()
    monkeypatch.setattr(backend, "_probe_devices", lambda: ASCEND_DEVICE_SAMPLE)

    assert backend.validate_device("0").canonical_id == "NPU_0_Ascend910B3"
    assert backend.validate_device("7").canonical_id == "NPU_7_Ascend910B3"
    assert backend.validate_device("8") is None
    assert backend.validate_device("MIG-whatever") is None


def test_ascend_discovery_reads_npu_smi_not_a_device(monkeypatch):
    """Logic ids, not physical NPU ids: torch indexes by the former."""
    backend = AscendBackend()
    monkeypatch.setattr(backend, "_smi_lines",
                        lambda: NPU_SMI_M_SAMPLE.strip().split("\n"))
    devices = backend._probe_devices()

    assert [d["index"] for d in devices] == [0, 1]
    # The canonical id is built from this name, so the space npu-smi prints
    # inside "Ascend 910B3" has to go or NPU_0_Ascend910B3 stops parsing.
    assert devices[0]["name"] == "Ascend910B3"
    assert backend.list_devices()[1].canonical_id == "NPU_1_Ascend910B3"


def test_ascend_discovery_skips_the_header_and_mcu_rows(monkeypatch):
    """Four data rows, two of which are management controllers."""
    backend = AscendBackend()
    monkeypatch.setattr(backend, "_smi_lines",
                        lambda: NPU_SMI_M_SAMPLE.strip().split("\n"))
    assert len(backend._probe_devices()) == 2


def test_ascend_discovery_opens_no_device():
    """The fix this file exists to hold.

    Measured on a 910B3: `import torch_npu` registers the process on no card
    at all, but the first `get_device_properties` call opens a context on
    card 0. Discovery runs at module scope in every eval worker, long before
    one is handed a card, so a torch device call here piles one context per
    warm worker onto card 0 - which is what E30003 ("the number of started NN
    processes exceeds the limit") was counting in run R16.
    """
    source = (PROJECT_ROOT / "layers" / "templates" / "device_backend.py").read_text()
    tree = ast.parse(source)
    probe = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_probe_devices"
        and any(isinstance(p, ast.ClassDef) and p.name == "AscendBackend"
                for p in ast.walk(tree)
                if isinstance(p, ast.ClassDef) and node in ast.walk(p))
    )
    banned = {"device_count", "get_device_properties", "is_available",
              "set_device", "current_device"}
    called = {n.attr for n in ast.walk(probe) if isinstance(n, ast.Attribute)}
    assert not (banned & called), f"discovery opens a device: {banned & called}"


def test_ascend_backend_extract_device_id():
    backend = AscendBackend()
    assert backend.extract_device_id("NPU_5_Ascend910B3") == "5"
    with pytest.raises(ValueError):
        backend.extract_device_id("GPU_0_GPU-abc")


def test_ascend_setup_device_binds_the_physical_card(monkeypatch):
    """Measured on a 910B3: a warm worker cannot be isolated by the variable.

    eval_template builds its backend at module scope, and `get_backend("auto")`
    walks every card with get_device_properties. That first device call fixes
    CANN's visible set at all eight, so the ASCEND_RT_VISIBLE_DEVICES that
    setup_device writes afterwards changes nothing and `npu:0` means physical
    card 0 - for every worker at once. Eight concurrent tasks piled onto one
    card, which is where the "out of memory" verdicts and the 44 GiB held by
    nobody came from.

    Binding the index the scheduler actually handed out was verified to land on
    that card with all eight visible: npu:3 on card 3, npu:6 on card 6.
    """
    import types

    calls = {}
    fake_npu = types.SimpleNamespace(set_device=lambda d: calls.__setitem__("bound", d))
    fake_torch = types.SimpleNamespace(device=lambda spec: spec, npu=fake_npu)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    device = AscendBackend().setup_device("5")

    assert device == "npu:5", "bound npu:0 again; every worker would share card 0"
    assert calls["bound"] == "npu:5"
    assert "ASCEND_RT_VISIBLE_DEVICES" not in os.environ, (
        "the variable does not isolate a warm worker, and setting it would make "
        "the physical index we just bound point at the wrong card")


def test_ascend_backend_env_and_arch(monkeypatch):
    backend = AscendBackend()
    monkeypatch.setattr(backend, "_probe_devices", lambda: ASCEND_DEVICE_SAMPLE)

    assert backend.visible_devices_env == "ASCEND_RT_VISIBLE_DEVICES"
    # soc name comes from the device itself; there is no CUDA-style capability
    assert backend.resolve_arch("auto") == "Ascend910B3"
    assert backend.resolve_arch("Ascend910B4") == "Ascend910B4"

    env = backend.compile_env(arch="Ascend910B3", build_dir="/tmp/build")
    assert env["TRITON_CACHE_DIR"] == "/tmp/build"
    assert "TORCH_CUDA_ARCH_LIST" not in env


def test_ascend_backend_precompiles_triton_kernels():
    """Triton kernels are compiled off-device: it costs 2-16s and needs no card,
    so leaving it to the eval run would hold a device for nothing.
    load_inline is ignored - a CUDA concept that cannot target an NPU."""
    backend = AscendBackend()
    assert backend.needs_precompile("import triton\n@triton.jit\ndef k(): ...") is True
    assert backend.needs_precompile("load_inline(...)") is False


def test_cuda_backend_precompile_detects_inline_extensions():
    backend = CudaBackend()
    assert backend.needs_precompile("x = load_inline(name='ext')") is True
    assert backend.needs_precompile("from torch.utils import cpp_extension.load") is True
    assert backend.needs_precompile("import triton\n@triton.jit\ndef k(): ...") is False


# ------------------------------------------------------- structural guards

def test_device_backend_has_no_toplevel_accelerator_imports():
    """L1 tests must run on a laptop with no torch installed, and the eval
    subprocess imports this module before it has picked a device."""
    source = (PROJECT_ROOT / "layers" / "templates" / "device_backend.py").read_text()
    tree = ast.parse(source)
    banned = {"torch", "torch_npu", "triton"}
    offenders = []
    for node in tree.body:  # module level only; function-level imports are fine
        if isinstance(node, ast.Import):
            offenders += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            offenders.append(node.module.split(".")[0])
    assert not (banned & set(offenders)), f"top-level accelerator import: {offenders}"


def test_device_backend_is_self_contained():
    """It is copied next to eval_template.py into the codespace, where the
    `layers` package is not importable, so it must not import from it."""
    source = (PROJECT_ROOT / "layers" / "templates" / "device_backend.py").read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import breaks standalone copy: {ast.dump(node)}"
            assert not (node.module or "").startswith("layers"), \
                f"must not import from layers: {node.module}"


def test_no_module_references_the_removed_device_utils():
    """device_utils.py was folded into the backend; a stale import or call
    only surfaces at task runtime, where it fails every task.

    Checked through the AST so that prose mentioning the old module (this
    docstring included) does not count as a reference.
    """
    stale = []
    for path in sorted(PROJECT_ROOT.rglob("*.py")):
        if ".git" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        rel = str(path.relative_to(PROJECT_ROOT))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and "device_utils" in (node.module or ""):
                stale.append(f"{rel}:{node.lineno} import from device_utils")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "device_utils" in alias.name:
                        stale.append(f"{rel}:{node.lineno} import device_utils")
            elif isinstance(node, ast.Name) and node.id == "extract_gpuid":
                stale.append(f"{rel}:{node.lineno} calls extract_gpuid")
    assert not stale, f"stale references to the removed module: {stale}"
