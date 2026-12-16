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

"""Device backend abstraction: one contract, two accelerators.

This module is deliberately self-contained. `PersistLayer` copies it next to
`eval_template.py` into the codespace, where the eval subprocess runs with a
`sys.path` that does not include the `layers` package -- so it must not import
from `layers`, and must not import torch / torch_npu / triton at module level
(the eval subprocess imports it before choosing a device, and L1 tests run on
machines with no accelerator stack at all).

Backend differences this abstraction hides:

  discovery   nvidia-smi -L text          vs  torch_npu device properties
  visibility  CUDA_VISIBLE_DEVICES        vs  ASCEND_RT_VISIBLE_DEVICES
  arch        compute capability "8.0"    vs  soc name "Ascend910B3"
  compile     load_inline via nvcc, 40-80s,  vs  Triton on device, 2.0s,
              worth moving off the device      not worth moving

See docs/ascend_env_facts.md for the measurements behind the compile decision.
"""

import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class DeviceType(Enum):
    """Device type"""
    GPU = "gpu"
    MIG = "mig"
    NPU = "npu"


@dataclass
class DeviceInfo:
    """Information about a compute device"""
    device_id: str  # what the eval subprocess is told to use: "0", "MIG-xxx"
    device_type: DeviceType
    name: str  # e.g. "NVIDIA A800-SXM4-80GB", "Ascend910B3"
    memory_gb: Optional[float] = None
    in_use: bool = False
    current_task: Optional[str] = None
    canonical_id: Optional[str] = None  # scheduler-internal key, see below


# ---------------------------------------------------------------------------
# CUDA
# ---------------------------------------------------------------------------

_ARCH_NAME_TO_CC = {
    "Maxwell": "5.0;5.2",
    "Pascal": "6.0;6.1",
    "Volta": "7.0",
    "Turing": "7.5",
    "Ampere": "8.0;8.6",
    "Ada": "8.9",
    "Hopper": "9.0",
}


class CudaBackend:
    """NVIDIA GPUs and MIG instances, discovered through `nvidia-smi -L`.

    canonical_id formats: ``GPU_{index}_{uuid}`` and ``MIG_{parent}:{idx}_{uuid}``.
    """

    name = "cuda"
    visible_devices_env = "CUDA_VISIBLE_DEVICES"
    torch_device_type = "cuda"

    def __init__(self):
        self._cache: Optional[Tuple[Dict, Dict]] = None

    # -- discovery ----------------------------------------------------------

    def _smi_lines(self) -> List[str]:
        """Raw `nvidia-smi -L` lines. Overridden in tests with fixed samples."""
        try:
            result = subprocess.run(['nvidia-smi', '-L'], capture_output=True,
                                    text=True, check=True)
            return result.stdout.strip().split('\n')
        except (subprocess.CalledProcessError, FileNotFoundError, OSError) as e:
            logger.error(f"Failed to run nvidia-smi: {e}")
            return []

    def is_available(self) -> bool:
        return shutil.which('nvidia-smi') is not None and bool(self._parse()[0])

    def _parse(self) -> Tuple[Dict, Dict]:
        """Parse smi output into {(kind, key): info} and {uuid: (kind, key)}."""
        if self._cache is not None:
            return self._cache

        device_to_info: Dict[Tuple[str, str], Dict] = {}
        uuid_to_device: Dict[str, Tuple[str, str]] = {}
        current_gpu_index = None

        for line in self._smi_lines():
            line = line.strip()
            if not line:
                continue

            gpu_match = re.match(
                r'GPU\s+(\d+):\s+(.+?)\s+\(UUID:\s+(GPU-[a-f0-9\-]+)\)', line)
            if gpu_match:
                gpu_index, gpu_name, gpu_uuid = (gpu_match.group(1),
                                                 gpu_match.group(2).strip(),
                                                 gpu_match.group(3))
                current_gpu_index = gpu_index
                device_to_info[('GPU', gpu_index)] = {
                    'uuid': gpu_uuid,
                    'name': gpu_name,
                    'memory_gb': _extract_memory_gb(gpu_name),
                }
                uuid_to_device[gpu_uuid] = ('GPU', gpu_index)
                continue

            mig_match = re.search(
                r'MIG\s+(\S+)\s+Device\s+(\d+):\s+\(UUID:\s+(MIG-[a-f0-9\-]+)\)', line)
            if mig_match and current_gpu_index is not None:
                mig_type, mig_device_index, mig_uuid = mig_match.groups()
                mig_id = f"{current_gpu_index}:{mig_device_index}"
                device_to_info[('MIG', mig_id)] = {
                    'uuid': mig_uuid,
                    'name': f"MIG {mig_type}",
                    'memory_gb': _extract_memory_gb(mig_type),
                    'parent_gpu': current_gpu_index,
                }
                uuid_to_device[mig_uuid] = ('MIG', mig_id)

        self._cache = (device_to_info, uuid_to_device)
        return self._cache

    def clear_cache(self):
        self._cache = None

    def list_devices(self) -> List[DeviceInfo]:
        device_to_info, _ = self._parse()
        devices = []
        for (kind, key), info in device_to_info.items():
            if kind == 'GPU':
                devices.append(DeviceInfo(
                    device_id=key, device_type=DeviceType.GPU, name=info['name'],
                    memory_gb=info.get('memory_gb'),
                    canonical_id=f"GPU_{key}_{info['uuid']}"))
            else:
                devices.append(DeviceInfo(
                    device_id=info['uuid'], device_type=DeviceType.MIG,
                    name=info['name'], memory_gb=info.get('memory_gb'),
                    canonical_id=f"MIG_{key}_{info['uuid']}"))
        return devices

    def validate_device(self, device_id: str) -> Optional[DeviceInfo]:
        """Accepts a GPU index ('0'), a MIG UUID, or a MIG index ('7:3')."""
        device_to_info, uuid_to_device = self._parse()

        if device_id.startswith('MIG-'):
            if device_id not in uuid_to_device:
                logger.warning(f"MIG device {device_id} not found in nvidia-smi output")
                return None
            kind, key = uuid_to_device[device_id]
            info = device_to_info[(kind, key)]
            return DeviceInfo(device_id=device_id, device_type=DeviceType.MIG,
                              name=info['name'], memory_gb=info.get('memory_gb'),
                              canonical_id=f"MIG_{key}_{device_id}")

        if re.match(r'^(\d+):(\d+)$', device_id):
            if ('MIG', device_id) not in device_to_info:
                logger.warning(f"MIG device {device_id} not found in nvidia-smi output")
                return None
            info = device_to_info[('MIG', device_id)]
            return DeviceInfo(device_id=info['uuid'], device_type=DeviceType.MIG,
                              name=info['name'], memory_gb=info.get('memory_gb'),
                              canonical_id=f"MIG_{device_id}_{info['uuid']}")

        try:
            gpu_index = str(int(device_id))
        except ValueError:
            logger.warning(f"Invalid device ID: {device_id}")
            return None

        if ('GPU', gpu_index) not in device_to_info:
            logger.warning(f"GPU {device_id} not found in nvidia-smi output")
            return None
        info = device_to_info[('GPU', gpu_index)]
        return DeviceInfo(device_id=device_id, device_type=DeviceType.GPU,
                          name=info['name'], memory_gb=info.get('memory_gb'),
                          canonical_id=f"GPU_{gpu_index}_{info['uuid']}")

    def extract_device_id(self, canonical_id: str) -> str:
        if not canonical_id:
            raise ValueError("canonical_id cannot be None or empty")
        parts = canonical_id.split('_')
        if canonical_id.startswith('GPU_'):
            return parts[1]
        if canonical_id.startswith('MIG_'):
            return parts[2]
        raise ValueError(f"Invalid canonical_id format for cuda backend: {canonical_id}")

    # -- runtime ------------------------------------------------------------

    def setup_device(self, device_id):
        """Pin the process to one device and return the torch device to use.

        Visibility is restricted first, so the process sees a single device at
        index 0 regardless of which physical card it was given.
        """
        os.environ[self.visible_devices_env] = str(device_id)
        # Device-side assertions turn silent kernel corruption into a real error;
        # must be set before torch initialises CUDA.
        os.environ["TORCH_USE_CUDA_DSA"] = "1"
        import torch
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        return device

    def synchronize(self, device) -> None:
        import torch
        torch.cuda.synchronize(device=device)

    def device_name(self, device) -> str:
        import torch
        return torch.cuda.get_device_name(device)

    def memory_info(self, device):
        """(free, total) bytes on the card, including other processes' usage."""
        import torch
        return torch.cuda.mem_get_info(device)

    def empty_cache(self, device) -> None:
        import torch
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device=device)
            torch.cuda.synchronize(device=device)

    def elapsed_ms(self, fn, device) -> float:
        """Time one call with device events, in milliseconds."""
        import torch
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device=device)
        return start.elapsed_time(end)

    # -- compilation --------------------------------------------------------

    def resolve_arch(self, arch: str) -> str:
        """Normalise 'auto' / 'Ampere' / '8.0' into a TORCH_CUDA_ARCH_LIST value."""
        if arch == "auto":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("No CUDA GPU available for arch detection")
            major, minor = torch.cuda.get_device_capability(0)
            detected = f"{major}.{minor}"
            logger.info(f"Auto-detected GPU arch: {detected} "
                        f"({torch.cuda.get_device_name(0)})")
            return detected
        return _ARCH_NAME_TO_CC.get(arch, arch)

    def compile_env(self, arch: str, build_dir: str) -> Dict[str, str]:
        """Env that lets load_inline compile without querying a GPU."""
        return {
            "TORCH_EXTENSIONS_DIR": build_dir,
            "TORCH_CUDA_ARCH_LIST": arch,
            "TORCH_USE_CUDA_DSA": "1",
        }

    def needs_precompile(self, code: str) -> bool:
        """CUDA extensions cost 40-80s in nvcc, worth compiling off the device."""
        return 'load_inline' in code or 'cpp_extension.load' in code

    def compile_kernel(self, torch_code: str, triton_code: str,
                       triton_class: str, build_dir: str, arch: str) -> dict:
        """Build the load_inline extension ahead of the eval run.

        nvcc is AOT: given TORCH_CUDA_ARCH_LIST it never queries a GPU, so this
        runs on a CPU pool worker. Whichever of the two sources carries the
        extension is the one to build.
        """
        code = torch_code if self.needs_precompile(torch_code) else triton_code
        return _load_precompile_task().compile_cuda_extension(code, build_dir, arch)

    def warmup_shared_artifacts(self) -> None:
        """No kernel-independent artifacts to warm up on the CUDA path."""
        return None


def _extract_memory_gb(text: str) -> float:
    mem_match = re.search(r'(\d+)gb', text.lower())
    return float(mem_match.group(1)) if mem_match else 0.0


# ---------------------------------------------------------------------------
# Ascend
# ---------------------------------------------------------------------------

class AscendBackend:
    """Ascend NPUs, discovered through torch_npu.

    canonical_id format: ``NPU_{index}_{soc_name}``.

    `npu-smi` is not used for discovery: its table layout shifts between CANN
    releases, while `torch.npu.get_device_properties` is stable and already
    required by the eval path.
    """

    name = "ascend"
    visible_devices_env = "ASCEND_RT_VISIBLE_DEVICES"
    torch_device_type = "npu"

    def __init__(self):
        self._cache: Optional[List[Dict]] = None

    # -- discovery ----------------------------------------------------------

    def _smi_lines(self) -> List[str]:
        """Raw `npu-smi info -m` lines. Overridden in tests with fixed samples."""
        try:
            result = subprocess.run(['npu-smi', 'info', '-m'],
                                    capture_output=True, text=True, check=True)
            return result.stdout.strip().split('\n')
        except (subprocess.CalledProcessError, FileNotFoundError, OSError) as e:
            logger.error(f"Failed to run npu-smi: {e}")
            return []

    def _probe_devices(self) -> List[Dict]:
        """[{index, name}] read off npu-smi, without opening a device.

        Discovery must not call into torch. Measured on a 910B3: importing
        torch_npu registers the process on no card at all, but the first
        get_device_properties opens a context on card 0 - 119 MB and one
        entry in that card's process table. This runs at module scope in
        every eval worker, long before one is handed a card, so the pool put
        one stray context per warm worker onto card 0 while the other seven
        cards stayed empty. That is what E30003 ("the number of started NN
        processes exceeds the limit") counted in run R16.

        `npu-smi info -m` is the only table here that carries the chip logic
        id, which is what torch indexes by; the physical NPU id beside it can
        differ (6 and 7 on a two-card container).
        """
        devices = []
        for line in self._smi_lines():
            # NPU ID / Chip ID / Chip Logic ID / Chip Name. The header row and
            # the Mcu rows - management controllers, not compute devices - are
            # both filtered by the logic id, which they leave as text or "-".
            parts = line.split()
            if len(parts) < 4 or not parts[2].isdigit():
                continue
            devices.append({
                "index": int(parts[2]),
                # "Ascend 910B3" -> "Ascend910B3": canonical_id is built from
                # this and has to stay parseable by extract_device_id.
                "name": "".join(parts[3:]),
            })
        return devices

    def _devices(self) -> List[Dict]:
        if self._cache is None:
            self._cache = self._probe_devices()
        return self._cache

    def clear_cache(self):
        self._cache = None

    def is_available(self) -> bool:
        try:
            import torch  # noqa: F401
            import torch_npu  # noqa: F401
        except ImportError:
            return False
        return bool(self._devices())

    def list_devices(self) -> List[DeviceInfo]:
        return [
            DeviceInfo(
                device_id=str(d["index"]),
                device_type=DeviceType.NPU,
                name=d["name"],
                memory_gb=None,
                canonical_id=f"NPU_{d['index']}_{d['name']}",
            )
            for d in self._devices()
        ]

    def validate_device(self, device_id: str) -> Optional[DeviceInfo]:
        try:
            index = int(device_id)
        except (ValueError, TypeError):
            logger.warning(f"Invalid NPU device ID: {device_id}")
            return None
        for device in self.list_devices():
            if device.device_id == str(index):
                return device
        logger.warning(f"NPU {device_id} not found among visible devices")
        return None

    def extract_device_id(self, canonical_id: str) -> str:
        if not canonical_id:
            raise ValueError("canonical_id cannot be None or empty")
        if not canonical_id.startswith('NPU_'):
            raise ValueError(
                f"Invalid canonical_id format for ascend backend: {canonical_id}")
        return canonical_id.split('_')[1]

    # -- runtime ------------------------------------------------------------

    def setup_device(self, device_id):
        """Bind this process to the card it was given, by physical index.

        Visibility cannot do this job here. eval_template builds its backend at
        module scope, and `get_backend("auto")` walks every card with
        get_device_properties; that first device call fixes CANN's visible set,
        so a warm worker - which pays its imports long before it is handed a
        card - is already pinned to all eight by the time setup_device runs.
        Writing ASCEND_RT_VISIBLE_DEVICES then changes nothing, `npu:0` stays
        physical card 0, and every concurrent worker lands on the same one.

        Measured on a 910B3, three processes, all eight cards visible:
        setting the variable after that probe left device_count() at 8 and put
        the allocation on card 0 whatever the target; binding npu:3 and npu:6
        directly put them on cards 3 and 6. So bind the index, and do not touch
        the variable - with every card visible, a restricted view would make
        this index point somewhere else.
        """
        import torch
        import torch_npu  # noqa: F401
        device = torch.device(f"npu:{device_id}")
        torch.npu.set_device(device)
        return device

    def synchronize(self, device) -> None:
        import torch
        torch.npu.synchronize(device=device)

    def device_name(self, device) -> str:
        import torch
        return torch.npu.get_device_name(device)

    def memory_info(self, device):
        """(free, total) bytes on the card, including other processes' usage.

        Verified on a 910B3: a clean card reports 60.60 of 60.96 GiB free, and
        allocating 1 GiB drops it by exactly that.
        """
        import torch
        return torch.npu.mem_get_info(device)

    def empty_cache(self, device) -> None:
        import torch
        with torch.npu.device(device):
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats(device=device)
            torch.npu.synchronize(device=device)

    def elapsed_ms(self, fn, device) -> float:
        """Time one call with npu events; measured equivalent to a
        synchronize + perf_counter pair (see docs/ascend_env_facts.md)."""
        import torch
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize(device=device)
        return start.elapsed_time(end)

    # -- compilation --------------------------------------------------------

    def resolve_arch(self, arch: str) -> str:
        """Ascend has no compute capability; the soc name plays that role."""
        if arch == "auto":
            devices = self._devices()
            if not devices:
                raise RuntimeError("No Ascend NPU available for arch detection")
            return devices[0]["name"]
        return arch

    def compile_env(self, arch: str, build_dir: str) -> Dict[str, str]:
        """Triton writes its artifacts under TRITON_CACHE_DIR; pointing it at the
        shared cache is what makes cross-request reuse work."""
        return {"TRITON_CACHE_DIR": build_dir}

    def compile_kernel(self, torch_code: str, triton_code: str,
                       triton_class: str, build_dir: str, arch: str) -> dict:
        """Build the submission's kernels without taking a card.

        Both sources are needed: the kernels live in triton_code, while the
        inputs that determine their signatures come from torch_code's
        get_inputs. Runs in a compile-pool worker with no visible device.
        Returns a report rather than raising - a failure only means the task
        pays the compile on the device instead.
        """
        return _load_precompile_task().precompile_task(
            torch_code=torch_code,
            triton_code=triton_code,
            triton_class=triton_class,
            cache_dir=build_dir,
        )

    def needs_precompile(self, code: str) -> bool:
        """True when the code defines a Triton kernel worth building off-device.

        Compiling costs 4-8s per kernel (8-16s under autotune) and holds a card
        the whole time if left to the eval run, yet needs no device at all --
        see precompile_task.py. load_inline is ignored: it is a CUDA concept
        and cannot be built for an NPU.
        """
        return "@triton.jit" in code or "triton.jit" in code

    def warmup_shared_artifacts(self) -> None:
        """Build the kernel-independent artifacts once, at server start.

        Triton's cache holds a launcher .so, a precompiled header and
        npu_utils.so that are identical across kernels. Building them costs
        ~24.5s and every fresh cache pays it -- so the first task would
        otherwise wait, and under concurrency every eval subprocess would pay
        it separately. Per-kernel work after that is only ~2.0s.
        """
        import torch
        import torch_npu  # noqa: F401

        warmup_kernel = _load_warmup_kernel()

        device = torch.device("npu:0")
        torch.npu.set_device(device)
        x = torch.randn(1024, device=device)
        out = torch.empty_like(x)
        warmup_kernel[(1,)](x, out, 1024, BLOCK_SIZE=1024)
        torch.npu.synchronize()
        logger.info("Ascend shared Triton artifacts warmed up")


def _load_module_beside_me(filename: str, module_name: str):
    """Load a sibling module by path.

    By path rather than by import name because this file is copied flat into
    the codespace, where the `layers` package does not exist and a relative
    import would fail.
    """
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {filename} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_precompile_task():
    return _load_module_beside_me("precompile_task.py", "tbench_precompile_task")


def _load_warmup_kernel():
    """Load warmup_kernel.py from next to this file.

    Loading by path rather than by import name keeps this working both inside
    the `layers.templates` package and in the flat codespace copy.
    """
    return _load_module_beside_me("warmup_kernel.py", "tbench_warmup_kernel").warmup_kernel


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

_BACKENDS = {"cuda": CudaBackend, "ascend": AscendBackend}


def get_backend(name: str = "auto"):
    """Resolve a backend by name, or detect one when *name* is 'auto'.

    Detection never falls back silently: running a Triton benchmark on the wrong
    device class would produce numbers that look valid but mean nothing.
    """
    if name != "auto":
        if name not in _BACKENDS:
            raise ValueError(
                f"unknown backend {name!r}; expected one of {sorted(_BACKENDS)} or 'auto'")
        return _BACKENDS[name]()

    for candidate in (AscendBackend, CudaBackend):
        backend = candidate()
        if backend.is_available():
            logger.info(f"Auto-detected backend: {backend.name}")
            return backend

    raise RuntimeError(
        "no accelerator backend available: neither Ascend NPUs (torch_npu) nor "
        "NVIDIA GPUs (nvidia-smi) were found")
