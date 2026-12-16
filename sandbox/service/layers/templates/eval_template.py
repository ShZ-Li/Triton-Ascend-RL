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

"""
Evaluation script template for zmq_tbench tasks.
Usage:
    python eval_template.py --mode valid --gpu-id 0
    python eval_template.py --mode bench --task-id test_001 --gpu-id 0
"""
import os
import sys
import json
import argparse
import dataclasses
import time
import tempfile
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional, Literal, Union

import torch
import numpy as np
# triton.jit resolves names from the *module* globals of wherever the kernel is
# defined, so `tl` must be imported here, not inside the defining function.
import triton
import triton.language as tl

# Copied next to this script by PersistLayer; the codespace has no `layers`
# package, so this import must stay flat.
from device_backend import get_backend

BACKEND = get_backend(os.environ.get("TBENCH_BACKEND", "auto"))


@dataclasses.dataclass
class EvalArgs:
    mode: Literal['valid', 'bench', 'serve'] = 'bench'
    gpu_id: Union[int, str] = 0
    task_id: str = '{TASK_ID}'
    torch_class: str = '{TORCH_CLASS}'
    triton_class: str = '{TRITON_CLASS}'
    codespace: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    num_trials: int = 5
    num_perf_trials: int = 100
    skip_perf: bool = False
    seed: int = 42
    atol: float = 1e-2
    rtol: float = 1e-2
    warmup_trials: int = 3

    def __post_init__(self):
        # In serve mode the card is assigned later, over stdin.
        if self.mode != 'serve':
            if isinstance(self.gpu_id, int) and self.gpu_id < 0:
                raise ValueError("gpu_id must be non-negative")
            elif isinstance(self.gpu_id, str) and not self.gpu_id.strip():
                raise ValueError("gpu_id cannot be empty string")

        if self.codespace is None:
            self.codespace = str(Path(__file__).parent)
        else:
            self.codespace = str(Path(self.codespace).resolve())

        if self.num_trials <= 0 or self.num_perf_trials <= 0:
            raise ValueError("trials must be positive")

        if self.config is None:
            self.config = {}

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):
        def parse_gpu_id(value):
            if value.isdigit() or (value.startswith('-') and value[1:].isdigit()):
                return int(value)
            return value

        parser.add_argument('--mode', choices=['valid', 'bench', 'serve'], default=EvalArgs.mode, help='Mode')
        parser.add_argument('--gpu-id', type=parse_gpu_id, default=EvalArgs.gpu_id, help='GPU ID')
        parser.add_argument('--task-id', default=EvalArgs.task_id, help='Task ID for bench mode')
        parser.add_argument('--torch-class', default=EvalArgs.torch_class, help='PyTorch class')
        parser.add_argument('--triton-class', default=EvalArgs.triton_class, help='Triton class')
        parser.add_argument('--codespace', default=EvalArgs.codespace, help='Code directory')
        parser.add_argument('--config', type=json.loads, default=EvalArgs.config, help='JSON config')
        parser.add_argument('--num-trials', type=int, default=EvalArgs.num_trials, help='Correctness trials')
        parser.add_argument('--num-perf-trials', type=int, default=EvalArgs.num_perf_trials, help='Performance trials')
        parser.add_argument('--skip-perf', action='store_true', help='Skip performance')
        parser.add_argument('--seed', type=int, default=EvalArgs.seed, help='Random seed')
        parser.add_argument('--atol', type=float, default=EvalArgs.atol, help='Absolute tolerance')
        parser.add_argument('--rtol', type=float, default=EvalArgs.rtol, help='Relative tolerance')
        parser.add_argument('--warmup-trials', type=int, default=EvalArgs.warmup_trials, help='Warmup trials')

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> 'EvalArgs':
        attrs = [field.name for field in dataclasses.fields(cls)]
        kwargs = {}
        for attr in attrs:
            cli_arg = attr.replace('_', '-')
            if hasattr(args, attr):
                kwargs[attr] = getattr(args, attr)
            elif hasattr(args, cli_arg.replace('-', '_')):
                kwargs[attr] = getattr(args, cli_arg.replace('-', '_'))
        return cls(**kwargs)


def parse_args() -> EvalArgs:
    parser = argparse.ArgumentParser(description='Evaluate Triton kernel against PyTorch reference')
    EvalArgs.add_cli_args(parser)
    raw_args = parser.parse_args()
    return EvalArgs.from_cli_args(raw_args)


def setup_device(gpu_id: Union[int, str]) -> torch.device:
    return BACKEND.setup_device(gpu_id)


# Measured over all 200 KernelBench references at concurrency 8, one task per
# card: the free fraction a task sees when it binds is 0.9871 at worst and
# 0.9943 typically - a band 0.7 percentage points wide, and nothing below 0.95.
#
# The previous value was 0.6, chosen because cards "in service" appeared to sit
# at 43-45 GiB free of 60.96. That appearance was eight tasks sharing physical
# card 0 (see AscendBackend.setup_device); it was never what a card in normal
# use looks like. With the binding fixed the threshold sits just under the real
# floor instead of 24 GiB below it, which is the difference between noticing a
# card that is still occupied and noticing only a card that is entirely full.
DRAINED_FRACTION = float(os.environ.get("TBENCH_DRAINED_FRACTION", "0.95"))
DRAIN_TIMEOUT_S = float(os.environ.get("TBENCH_DRAIN_TIMEOUT", "30"))
DRAIN_POLL_S = 0.5


def wait_for_drained_device(backend, device, timeout: float = DRAIN_TIMEOUT_S,
                            sleep=time.sleep, now=time.monotonic) -> float:
    """Give the driver a bounded moment to reclaim the previous task's memory.

    A device returns to the scheduler's pool as soon as the previous worker is
    reaped, but the driver reclaims that worker's memory asynchronously, so a
    task can bind a card that is still emptying.

    This never decides the task's fate. An earlier version raised when the card
    looked occupied and turned eight passing problems into hard failures, because
    "occupied" was calibrated against an idle card and a working one never looks
    that empty. Whether a particular allocation fits is for the allocator to
    answer - and it often is not about the total at all: a 6 GiB tensor has been
    refused on a card reporting 16 GiB free, which is a contiguity problem that no
    amount of waiting fixes.

    Returns the fraction of the card that was free when it stopped waiting.
    """
    query = getattr(backend, "memory_info", None)
    if query is None:
        return 1.0
    deadline = now() + timeout
    free_fraction = 0.0
    while True:
        free, total = query(device)
        free_fraction = free / total if total > 0 else 1.0
        if free_fraction >= DRAINED_FRACTION or now() >= deadline:
            if free_fraction < DRAINED_FRACTION:
                print(f"[device] {device} only {free / 2**30:.2f} GiB free of "
                      f"{total / 2**30:.2f} after {timeout:.0f}s; running anyway",
                      file=sys.stderr, flush=True)
            return free_fraction
        sleep(DRAIN_POLL_S)


def device_state_metadata(free_fraction: float) -> dict:
    """What the drain check saw, in a form the verdict can carry.

    Without this the two ways a task can die - the kernel asks for too much, or
    the card is still held by the task before it - produce the same allocation
    error and the same verdict. Twelve KernelBench problems were filed as
    unsupported operators on that ambiguity. A caller that sees
    `device_drained: false` should retry rather than score.
    """
    return {
        "device_free_fraction": round(free_fraction, 4),
        "device_drained": free_fraction >= DRAINED_FRACTION,
    }


def get_error_name(e: Exception) -> str:
    """Get full error name including module"""
    return f"{e.__class__.__module__}.{e.__class__.__name__}"


def register_and_format_exception(exception_type: str, exception_msg, metadata: dict,
                                verbose: bool = False, truncate: bool = False, max_length: int = 200):
    """Register and format exception with metadata"""
    exception_str = str(exception_msg)
    if truncate and len(exception_str) > max_length:
        exception_str = exception_str[:max_length - 3] + "..."

    if verbose:
        print(f"[Exception {exception_type}] {exception_str}")
    metadata[exception_type] = exception_str
    metadata[f"{exception_type}_name"] = get_error_name(exception_msg) if isinstance(exception_msg, Exception) else exception_type
    return metadata


def graceful_cleanup(device: torch.device, temp_file=None):
    """Clean up device memory and temporary files"""
    try:
        BACKEND.empty_cache(device)

        if temp_file and hasattr(temp_file, 'name') and os.path.exists(temp_file.name):
            temp_file.close()
            os.unlink(temp_file.name)
    except Exception as e:
        print(f"Warning: Cleanup failed: {e}")


def get_validation_models():
    """Simple vector addition models for validation"""
    class VectorAdd(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    @triton.jit
    def vector_add_kernel(x_ptr, y_ptr, z_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        z = x + y
        tl.store(z_ptr + offsets, z, mask=mask)

    class VectorAddTriton(torch.nn.Module):
        def forward(self, x, y):
            output = torch.empty_like(x)
            n_elements = output.numel()
            grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
            vector_add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
            return output

    def get_init_inputs():
        return [[], {}]

    def get_inputs():
        return [torch.randn(1024), torch.randn(1024)]

    return VectorAdd, VectorAddTriton, get_init_inputs, get_inputs


def load_task_models(args: EvalArgs):
    """Load models from task files with enhanced error handling"""
    if args.codespace is None:
        raise ValueError("Codespace path cannot be None")
    codespace_path = Path(args.codespace)
    sys.path.insert(0, str(codespace_path))

    try:
        import importlib

        torch_module = importlib.import_module(f'torch_.task_{args.task_id}_code')
        triton_module = importlib.import_module(f'triton_.task_{args.task_id}_code')

        TorchModel = getattr(torch_module, args.torch_class)
        TritonModel = getattr(triton_module, args.triton_class)
        get_init_inputs = getattr(torch_module, 'get_init_inputs')
        get_inputs = getattr(torch_module, 'get_inputs')

        return TorchModel, TritonModel, get_init_inputs, get_inputs

    except ImportError as e:
        # Check for concurrent compilation issues
        if "lock" in str(e) or "No such file or directory" in str(e):
            raise ImportError(f"Lock file error during compilation. Please retry. Error: {e}")
        else:
            raise ImportError(f"Failed to load task models for {args.task_id}: {e}")
    except Exception as e:
        raise RuntimeError(f"Unexpected error loading models: {e}")


def split_init_inputs(init_inputs) -> Tuple[List[Any], Dict[str, Any]]:
    """Split get_init_inputs() into constructor args and kwargs.

    Two shapes are in circulation and length cannot separate them. The
    distillation corpus writes a pair, `[[0.0, 1.0], {}]`; KernelBench writes the
    arguments flat, `[in_channels, out_channels, kernel_size, bias_shape]`.
    Treating any length-2 value as a pair breaks every flat two-argument problem
    - 11 of KernelBench's 200 level1/level2 tasks, including 35_GroupNorm_ - by
    calling Model(*64, **8), which raises TypeError long before the kernel runs
    and reads afterwards like the device not supporting the operator.

    Structure separates them: only the pair form has a sequence followed by a
    mapping.
    """
    if not isinstance(init_inputs, (list, tuple)):
        return [init_inputs], {}
    if (len(init_inputs) == 2
            and isinstance(init_inputs[0], (list, tuple))
            and isinstance(init_inputs[1], dict)):
        return list(init_inputs[0]), dict(init_inputs[1])
    return list(init_inputs), {}


def initialize_models(TorchModel, TritonModel, get_init_inputs, device: torch.device, seed: int = 42):
    """Initialize both models with same parameters"""
    init_args, init_kwargs = [], {}
    if callable(get_init_inputs):
        init_args, init_kwargs = split_init_inputs(get_init_inputs())

    torch.manual_seed(seed)
    torch_model = TorchModel(*init_args, **init_kwargs).to(device)

    torch.manual_seed(seed)
    triton_model = TritonModel(*init_args, **init_kwargs).to(device)

    return torch_model, triton_model


def check_correctness(torch_model, triton_model, get_inputs, device: torch.device, args: EvalArgs) -> Dict[str, Any]:
    """Check correctness by comparing outputs with enhanced error reporting"""
    max_diff = 0.0
    sum_diff = 0.0
    total_elements = 0
    metadata = {}

    # Generate deterministic trial seeds
    torch.manual_seed(args.seed)
    trial_seeds = [torch.randint(0, 2**32-1, (1,)).item() for _ in range(args.num_trials)]

    with torch.no_grad():
        for trial, trial_seed in enumerate(trial_seeds):
            try:
                torch.manual_seed(trial_seed)
                inputs = get_inputs()
                inputs = [x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs]

                # Run torch model
                torch.manual_seed(trial_seed)
                torch_out = torch_model(*inputs)

                # Run triton model
                torch.manual_seed(trial_seed)
                triton_out = triton_model(*inputs)

                # Shape check with detailed error
                if torch_out.shape != triton_out.shape:
                    error_msg = f'Shape mismatch: Expected {torch_out.shape}, got {triton_out.shape}'
                    metadata = register_and_format_exception('correctness_issue', error_msg, metadata)
                    return {
                        'passed': False,
                        'error': error_msg,
                        'metadata': metadata,
                        'trial': trial
                    }

                # Value check with enhanced diff tracking
                if not torch.allclose(torch_out, triton_out, atol=args.atol, rtol=args.rtol):
                    diff = torch.abs(torch_out - triton_out)
                    trial_max_diff = torch.max(diff).item()
                    trial_sum_diff = torch.sum(diff).item()
                    trial_elements = diff.numel()

                    max_diff = max(max_diff, trial_max_diff)
                    sum_diff += trial_sum_diff
                    total_elements += trial_elements

                    # Store per-trial statistics
                    metadata.setdefault('max_difference', []).append(f"{trial_max_diff:.6f}")
                    metadata.setdefault('avg_difference', []).append(f"{trial_sum_diff/trial_elements:.6f}")

                    return {
                        'passed': False,
                        'error': f'Output mismatch at trial {trial}',
                        'max_diff': max_diff,
                        'avg_diff': sum_diff / total_elements if total_elements > 0 else 0,
                        'metadata': metadata,
                        'trial': trial
                    }

            except Exception as e:
                error_msg = f"Exception during correctness check at trial {trial}: {e}"
                metadata = register_and_format_exception('runtime_error', e, metadata, truncate=True)
                return {
                    'passed': False,
                    'error': error_msg,
                    'metadata': metadata,
                    'trial': trial
                }

    return {
        'passed': True,
        'max_diff': max_diff,
        'avg_diff': sum_diff / total_elements if total_elements > 0 else 0,
        'metadata': metadata
    }


def measure_performance(model, inputs, device: torch.device, num_trials: int = 100, warmup: int = 3, verbose: bool = False) -> Dict[str, float]:
    """Measure model performance with detailed statistics"""
    # Warmup phase
    for i in range(warmup):
        model(*inputs)
        BACKEND.synchronize(device)

    if verbose:
        print(f"[Profiling] Using device: {device} {BACKEND.device_name(device)}, warmup {warmup}, trials {num_trials}")

    times = []
    for trial in range(num_trials):
        elapsed_time = BACKEND.elapsed_ms(lambda: model(*inputs), device)
        times.append(elapsed_time)

        if verbose and trial < 5:  # Show first few trials
            print(f"Trial {trial + 1}: {elapsed_time:.3g} ms")

    # Enhanced statistics with proper formatting
    stats = {
        'mean': float(f"{np.mean(times):.3g}"),
        'std': float(f"{np.std(times):.3g}"),
        'min': float(f"{np.min(times):.3g}"),
        'max': float(f"{np.max(times):.3g}"),
        'num_trials': len(times),
        'hardware': BACKEND.device_name(device),
        'device': str(device)
    }

    return stats


READY_MARKER = "__WORKER_READY__"


def serve_forever(args: EvalArgs):
    """Pre-warmed worker: import first, take a card later.

    Everything expensive and device independent (the torch import, this module,
    the backend) has already happened by the time this runs. The worker
    announces readiness, blocks on stdin, and only touches a device once the
    scheduler assigns one -- which is what lets the pool keep processes warm
    without pinning them to a card.

    One task per process: evaluated code is LLM-generated and may leak or hang,
    so the caller kills the worker afterwards.
    """
    print(READY_MARKER, flush=True)

    line = sys.stdin.readline()
    if not line:
        return
    payload = json.loads(line)

    for field in dataclasses.fields(EvalArgs):
        if field.name in payload:
            setattr(args, field.name, payload[field.name])
    args.mode = payload.get("mode", "bench")

    run_evaluation(args)

    # Leave immediately once the result is out. This process is single-use and
    # about to be killed anyway, but interpreter teardown with torch_npu loaded
    # takes seconds - and the caller only releases the card after the process
    # exits, so that teardown would sit inside the device's occupancy window.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def main():
    """Main evaluation function with enhanced error handling"""
    args = parse_args()
    if args.mode == "serve":
        serve_forever(args)
        return
    run_evaluation(args)


def run_evaluation(args: EvalArgs):
    _t_dev = time.perf_counter()
    device = setup_device(args.gpu_id)
    # The card may still be held by the task before this one; binding is not the
    # same as owning an empty device.
    _free_fraction = wait_for_drained_device(BACKEND, device)
    _device_setup_s = round(time.perf_counter() - _t_dev, 2)
    temp_file = None

    result = {
        'mode': args.mode,
        'gpu_id': args.gpu_id,
        'task_id': args.task_id if args.mode == 'bench' else 'validation',
        'success': False,
        'stage': 'init',
        'error': None,
        'config': args.config,
        'metadata': {
            'backend': BACKEND.name,
            'hardware': BACKEND.device_name(device),
            'device': str(device),
            # Travels with every verdict, pass or fail: a failure on a card that
            # never drained is not evidence about the kernel.
            **device_state_metadata(_free_fraction),
        }
    }

    _t0 = time.perf_counter()
    _timings = {}
    _perf_started = False

    try:
        result['stage'] = 'compilation'
        if args.mode == 'valid':
            TorchModel, TritonModel, get_init_inputs, get_inputs = get_validation_models()
        else:
            TorchModel, TritonModel, get_init_inputs, get_inputs = load_task_models(args)
        _timings['load_models_s'] = round(time.perf_counter() - _t0, 2)

        _t1 = time.perf_counter()
        result['stage'] = 'init'
        torch_model, triton_model = initialize_models(TorchModel, TritonModel, get_init_inputs, device, args.seed)
        _timings['init_models_s'] = round(time.perf_counter() - _t1, 2)

        _t2 = time.perf_counter()
        result['stage'] = 'correctness'
        correctness = check_correctness(torch_model, triton_model, get_inputs, device, args)
        _timings['correctness_s'] = round(time.perf_counter() - _t2, 2)

        if 'metadata' in correctness:
            result['metadata'].update(correctness['metadata'])

        if not correctness['passed']:
            result['success'] = False
            result['error'] = correctness['error']
            if 'max_diff' in correctness:
                result['max_diff'] = correctness['max_diff']
            if 'avg_diff' in correctness:
                result['avg_diff'] = correctness['avg_diff']
            if 'trial' in correctness:
                result['failed_trial'] = correctness['trial']
        else:
            result['success'] = True
            result['max_diff'] = correctness['max_diff']
            result['avg_diff'] = correctness['avg_diff']

            if not args.skip_perf:
                _t3 = time.perf_counter()
                _perf_started = True
                result['stage'] = 'performance'

                torch.manual_seed(args.seed)
                inputs = get_inputs()
                inputs = [x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs]

                verbose_perf = args.num_perf_trials <= 20

                torch_perf = measure_performance(torch_model, inputs, device, args.num_perf_trials, args.warmup_trials, verbose_perf)
                triton_perf = measure_performance(triton_model, inputs, device, args.num_perf_trials, args.warmup_trials, verbose_perf)

                speedup = torch_perf['mean'] / triton_perf['mean'] if triton_perf['mean'] > 0 else 0

                result.update({
                    'torch_time_ms': torch_perf['mean'],
                    'triton_time_ms': triton_perf['mean'],
                    'speedup': round(speedup, 3),
                    'torch_stats': torch_perf,
                    'triton_stats': triton_perf
                })

    except ImportError as e:
        result['success'] = False
        result['stage'] = 'compilation'
        result['error'] = str(e)
        result['metadata'] = register_and_format_exception('compilation_error', e, result.get('metadata', {}))

    except RuntimeError as e:
        result['success'] = False
        result['error'] = str(e)
        result['metadata'] = register_and_format_exception('runtime_error', e, result.get('metadata', {}))

    except Exception as e:
        import traceback
        result['success'] = False
        result['error'] = f"{type(e).__name__}: {str(e)}"
        result['traceback'] = traceback.format_exc()
        result['metadata'] = register_and_format_exception('unexpected_error', e, result.get('metadata', {}))

    finally:
        # Always clean up resources
        graceful_cleanup(device, temp_file)

    _timings['device_setup_s'] = _device_setup_s
    _timings['total_s'] = round(time.perf_counter() - _t0, 2)
    if _perf_started:
        _timings['performance_s'] = round(time.perf_counter() - _t3, 2)
    result['eval_timings'] = _timings

    print("===JSON_START===")
    print(json.dumps(result, indent=2))
    print("===JSON_END===")


if __name__ == "__main__":
    main()
