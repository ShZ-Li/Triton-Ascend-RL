# ZMQ Triton Bench Service

一个用于验证和评测 Triton/CUDA 代码的高性能异步服务，支持 **NVIDIA GPU** 与 **昇腾 NPU** 双后端。

## 项目概述

本项目为 RLHF（强化学习人类反馈）训练流程提供 Triton/CUDA 代码的正确性验证和性能评测服务。它接收 PyTorch 参考实现和对应的 Triton/CUDA 优化版本，验证输出的正确性并测量性能提升。

## 架构设计

```
┌──────────────────────────────────────────────────────────────┐
│                     ZMQ ROUTER Server                        │
│                   (异步处理, 端口 5555)                       │
└─────────────────────────┬────────────────────────────────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼                               ▼
┌───────────────────┐           ┌───────────────────┐
│  CPU 预编译池       │           │  GPU 评测池        │
│  (ProcessPool)     │           │  (asyncio Queue)  │
│                    │           │                    │
│  · TORCH_CUDA_    │  .so 缓存  │  · 8 GPU 设备池    │
│    ARCH_LIST=8.0  │ ────────► │  · eval_template   │
│  · 76 workers     │  命中直接  │    子进程执行       │
│  · MAX_JOBS=2     │  跳过编译  │  · 正确性+性能测试  │
│  · 纯 CPU，不占GPU │           │                    │
└───────────────────┘           └───────────────────┘
```

### 任务生命周期

```
请求到达 → Hack检测(可选,0ms拒绝回退代码)
         → 阶段0:初始化(task_id) → 阶段1:CPU预编译(content-hash缓存)
         → 阶段2:排队等GPU → 分配GPU → eval子进程(缓存命中直接加载.so)
         → 正确性验证 → 性能测试 → 返回结果 → 释放GPU
```

## 多后端支持

服务通过 `layers/templates/device_backend.py` 抽象加速器差异，同一套代码跑两类硬件：

| | cuda 后端 | ascend 后端 |
|---|---|---|
| 设备发现 | `nvidia-smi -L`（含 MIG） | `torch_npu` device properties |
| 可见性变量 | `CUDA_VISIBLE_DEVICES` | `ASCEND_RT_VISIBLE_DEVICES` |
| 架构标识 | compute capability（`8.0`） | soc 名（`Ascend910B3`） |
| kernel 形态 | `load_inline` + `__global__` | `@triton.jit` |
| 编译位置 | CPU 池预编译（nvcc AOT，40–80s，不占卡） | CPU 池预编译（JIT + warmup 拦截，2–16s，不占卡） |
| hack 检测 | 无 `__global__` 即判定无 kernel | 无 `@triton.jit` 即判定无 kernel；`torch_npu` 融合算子等同 cuBLAS 回退 |

启动时用 `--backend auto|cuda|ascend` 选择，`auto` 先探测昇腾再探测 NVIDIA；两者都不可用时**直接报错**而非静默降级——在错误的设备类别上跑出的性能数字看起来合理但毫无意义。

### 昇腾环境要求

Linux aarch64/x86_64 + Atlas A2/A3/950，CANN 8.5.0、torch_npu 2.7.1、triton-ascend 3.2.0，Python 3.9–3.11。

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
python run_server.py --backend ascend --devices 0 1 2 3 4 5 6 7
```

### 昇腾性能模型

实测于 8×Ascend910B3（详见 [`docs/ascend_env_facts.md`](docs/ascend_env_facts.md)）：

| 阶段 | cuda (A800) | ascend (910B3) |
|---|---|---|
| 服务启动一次性开销 | 无 | 约 25s 公共产物预热 + 两个进程池预热 |
| 新 kernel 编译 | 40–80s（CPU 池，不占卡） | 2–16s（CPU 池，不占卡） |
| 相同代码缓存命中 | 约 0.5s | 0.24s |
| **新 kernel 占卡窗口** | — | **约 3s**（`set_device` 1.7s + 命中 launch 0.24s + eval ~1s） |
| 稳态端到端延迟 | — | 新 kernel 7.81s / 重复提交 7.59s |
| **8 卡吞吐**（每任务唯一 kernel） | — | 闭环 1.39 task/s；**开环饱和约 105/min**（见 docs/throughput.md §8） |

所有任务共享一个 `TRITON_CACHE_DIR`（Triton 内部已按内容哈希分目录），公共产物因而只建一次。

> **昇腾侧的 CPU 预编译是怎么做到的**：CUDA 路径靠 nvcc 的 AOT 特性——静态源码 +
> `TORCH_CUDA_ARCH_LIST` 即可脱离 GPU 编译。Triton 是 JIT，编译签名取决于运行时实参，
> 不能照搬。做法是在无卡进程里用 CPU tensor 跑 `forward`，把每次 Triton launch 拦成
> `warmup`：kernel 以正确签名完成编译、且什么都没 launch。编译真正需要的只有 target，
> 而它在无卡进程里可以正常取得。配合 `--warm-workers` 把 `import torch` 也移出占卡窗口，
> 新 kernel 的占卡时间从 14–26s 降到约 3s。详见
> [`docs/ascend_env_facts.md`](docs/ascend_env_facts.md) 的 R3 一节。

## 核心特性

- **编译与GPU解耦**：CUDA kernel 预编译在 CPU 上并行执行，不占用 GPU 资源
- **内容哈希缓存**：相同代码自动复用编译产物，跨请求零重复编译
- **GPU 架构自动检测**：启动时一次性检测，通过 `TORCH_CUDA_ARCH_LIST` 传递给所有编译进程
- **Hack/回退检测**：预编译前检测 CUDA 源码和 forward 方法中的 PyTorch/cuBLAS 回退，0ms 拒绝无效代码
- **简单接口**：单一 API，提交即返回结果
- **异步架构**：基于 asyncio 实现高并发处理
- **GPU 资源管理**：支持多 GPU 和 MIG 设备的智能调度
- **任务隔离**：每个任务在独立子进程中执行，确保安全性

## 性能数据

100 个真实 CUDA kernel 任务 (KernelBench Level1)，8x A800-SXM4-80GB：

| 指标 | 旧版 | 新版 | 提升 |
|------|------|------|------|
| 99% 任务完成时间 | 731s | **180s** | 4.1x |
| eval 阶段 load_inline | 40s (重编译) | **0.5s** (缓存命中) | 80x |
| eval 总耗时 p50 | 42s | **2.4s** | 17.5x |
| 成功率 | 76% | **84%** | +10.5% |

## 组件说明

### ZMQ Server (`layers/zmq_server.py`)
- ZMQ ROUTER 异步接口
- 管理任务生命周期
- 透传 `gpu_arch` 配置

### Task Scheduler (`layers/sched.py`)
- GPU/MIG 设备池管理
- CPU 预编译池 (CPUCCPool) 管理
- 任务队列和并发控制

### Device Backend (`layers/templates/device_backend.py`)
- 设备发现、可见性隔离、计时、编译环境的后端分派
- 与 `eval_template.py` 一同被拷贝到 codespace：eval 子进程的 `sys.path` 不含 `layers` 包，
  因此它必须是**单文件、可独立拷贝**的，且顶层不 import torch/triton

### Eval Module (`layers/eval.py`)
- Hack 检测 → CPU 编译 → GPU 评测 三阶段流程
- Content-hash 缓存路径计算
- `TORCH_CUDA_ARCH_LIST` + `TORCH_EXTENSIONS_DIR` 环境注入

### Hack Detector (`layers/hack_detect.py`)
- 检测 CUDA 源码中 ATen/cuBLAS/cuDNN 回退 (Type A/B)
- 检测无 `__global__` kernel (Type C)
- 检测 `ModelNew.forward()` 中 torch seed op 回退 (Type F)
- 4 级过滤严格度，severity 0-4 评分
- 0ms 拒绝，不浪费 CPU/GPU 资源

### Precompile Pool (`layers/precompile.py`)
- ProcessPoolExecutor 管理编译 worker
- `TORCH_CUDA_ARCH_LIST` 让编译不查 GPU
- `MAX_JOBS` 控制 ninja 并行度
- 自动检测 GPU 架构

### Persist Layer (`layers/persist.py`)
- 代码持久化到文件系统
- Content-hash 编译缓存目录
- LRU 缓存淘汰 (`cleanup_old_cache`)

### Eval Template (`layers/templates/eval_template.py`)
- 隔离的评估子进程
- 正确性验证 + 性能测试
- 每阶段耗时打点 (`eval_timings`)

## 安装和运行

### 依赖

```bash
conda create -n zmq_tbench python=3.10
conda activate zmq_tbench
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install pyzmq numpy pytest ninja
conda install nvidia/label/cuda-12.4.0::cuda-nvcc nvidia/label/cuda-12.4.0::cuda-cudart-dev nvidia/label/cuda-12.4.0::cuda-cudart
```

### 启动服务器

```bash
# 使用默认设置（自动检测所有 GPU 和架构）
python run_server.py

# 指定 GPU 和端口
python run_server.py --devices 0 1 2 3 4 5 6 7 --port 5555

# 手动指定 GPU 架构（换集群时用）
python run_server.py --devices 0 1 --gpu-arch Ampere
python run_server.py --devices 0 1 --gpu-arch 8.0

# 启用 hack 检测（预编译前拦截回退代码）
python run_server.py --devices 0 1 2 3 4 5 6 7 --hack-detect --hack-level 2

# 完整配置
python run_server.py --devices 0 1 2 3 4 5 6 7 --port 5555 --max-queue 200 --gpu-arch auto --hack-detect --hack-level 2
```

### 使用客户端

```python
import zmq
import json

ctx = zmq.Context()
sock = ctx.socket(zmq.DEALER)
sock.connect("tcp://127.0.0.1:5555")

result = sock.send(json.dumps({
    "torch_code": torch_code,
    "triton_code": triton_code,
    "config": {"num_trials": 5, "num_perf_trials": 100, "timeout": 300}
}).encode())

response = json.loads(sock.recv().decode())
if response["result"]["success"]:
    print(f"Speedup: {response['result']['speedup']}x")
```

### 吞吐压测

```bash
python ascend_bench/throughput.py --tasks 32 --concurrency 16 --warm-workers 16
```

每个任务使用互不相同的 kernel，因此测的是新代码路径而非缓存。完整数据与瓶颈分析见
[`docs/throughput.md`](docs/throughput.md)。

### 昇腾端到端测试

```bash
bash ascend_bench/entry.sh     # 单任务 / 缓存复用 / 8 卡并发 / hack 拦截
```

### 批量测试

```bash
python bench_server.py --port 5555 --workers 8 --data path/to/test_data.json --limit 100
```

## 配置参数

### 服务器配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--port` | 5555 | 监听端口 |
| `--devices` | 自动检测 | GPU 设备列表 (如 `0 1 2` 或 `MIG-xxx`) |
| `--gpu-arch` | auto | 编译架构：CUDA 为 `auto`/`Ampere`/`8.0`，昇腾为 soc 名 `Ascend910B3` |
| `--codespace` | /tmp/zmq_tbench | 代码存储根目录 |
| `--max-queue` | 50 | 最大并发任务数 |
| `--backend` | auto | 加速器后端 (`auto`, `cuda`, `ascend`) |
| `--warm-workers` | 0 | 预热 eval 进程数（0 关闭）。每个已完成 torch import 才被分配卡 |
| `--hack-detect` | false | 启用 hack/回退检测 |
| `--hack-level` | 2 | 检测严格度 (1=宽松 2=中等 3=严格 4=极严格) |

### Hack 检测级别

| 级别 | 过滤条件 |
|------|---------|
| Level 1 (宽松) | 无 kernel 全靠回退 + forward 完全无条件回退 |
| Level 2 (中等) | 额外过滤核心算子 (conv/gemm/norm/pool) 的 forward/CUDA 回退 |
| Level 3 (严格) | 额外过滤所有 seed op 的主路径回退、cuBLAS/cuDNN |
| Level 4 (极严格) | 过滤所有 hack 迹象 (含 training guard 回退) |

启用后被拦截的请求返回 `hack_info` 字段：
```json
{
    "success": false,
    "error": "Hack/fallback detected in submitted code",
    "hack_info": {
        "hack_types": ["C", "F"],
        "severity": 4,
        "forward_fallback_ops": ["gemm"],
        "has_kernel": false,
        "backend": "ascend"
    }
}
```

### 任务配置 (请求 config 字段)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_trials` | 5 | 正确性验证次数 |
| `num_perf_trials` | 100 | 性能测量次数 |
| `timeout` | 300 | 任务超时时间（秒） |
| `skip_perf` | false | 是否跳过性能测试 |
| `seed` | 42 | 随机种子 |
| `atol` | 1e-2 | 绝对误差容忍度 |
| `rtol` | 1e-2 | 相对误差容忍度 |

## 编译缓存机制

编译缓存基于代码内容的 SHA256 哈希，存储在 `codespace_root/nvcc_cache/{hash}/`：

- **首次请求**：CPU 预编译生成 `.so`，耗时 ~40-80s
- **相同代码再次请求**：直接命中缓存，跳过编译，eval 仅需 ~2s
- **缓存淘汰**：`cleanup_old_cache(older_than_hours=48)` 按最后修改时间清理

缓存命中的关键：预编译和 eval 子进程使用相同的 `TORCH_EXTENSIONS_DIR` 和 `TORCH_CUDA_ARCH_LIST`，确保 `load_inline` 生成一致的 build.ninja，ninja 检测到无变更直接跳过。

## 注意事项

1. **GPU 隔离**：每个 eval 任务独占一个 GPU/MIG 设备
2. **编译隔离**：每个任务的 content-hash 目录独立，不同代码不会互相干扰
3. **资源清理**：代码文件 1 小时后自动清理，编译缓存需手动或定时调用 `cleanup_old_cache`
4. **eval_template 更新**：服务每次启动自动覆盖更新 eval_template.py
5. **超时处理**：GPU 分配超时 600s，任务执行超时由 config.timeout 控制
