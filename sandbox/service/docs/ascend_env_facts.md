# 昇腾环境实测事实

测试环境：一台 8 卡 910B3 开发机，8 × Ascend910B3，镜像
CANN 8.5.0 + torch_npu 2.7.1，2026-08。

采集脚本：`scripts/ascend_env_probe.py`、`scripts/ascend_r3_probe.py`。

## 1. 工具链

| 组件 | 版本 | 备注 |
|---|---|---|
| CANN | 8.5.0 | `ASCEND_HOME_PATH=/usr/local/Ascend/cann-8.5.0` |
| torch | 2.7.1**+cpu** | NPU 能力由 torch_npu 提供 |
| torch_npu | 2.7.1 | |
| **triton-ascend** | **3.2.0** | 镜像已预装，提供 `triton` 3.2.0 |
| Python | 3.11.14 | aarch64，位于 `/usr/local/python3.11.14/bin` |
| pytest / numpy | 8.1.1 / 1.26.0 | 测试依赖已就绪 |

已注册的 Triton 后端只有 `['ascend']`。

**SSH 环境坑**：非交互 shell 拿不到容器 ENV，`python3` 与 `npu-smi` 都不在 PATH，
且 `npu-smi` 缺 `libc_sec.so`。所有远程命令需前置：

```bash
export PATH=/usr/local/python3.11.14/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 2. 设备发现

- `torch.npu.device_count()` = 8，`torch.npu.is_available()` = True
- `torch.npu.get_device_properties(0)` → `name='Ascend910B3', total_memory=62420MB,
  cube_core_num=20, vector_core_num=40, L2_cache_size=192MB`
- `torch_npu._C._npu_getSocVersion` **不存在**；soc 名取 `get_device_properties(i).name`
- `torch.npu.get_device_capability` 返回 `None`（无 CUDA CC 对应物）
- `npu-smi info -l` 可用（rc=0），报 Total Count 8

**结论**：设备发现优先走 torch_npu API，`npu-smi` 仅作补充。计划 D3 成立。

## 3. 计时原语（关闭风险 R1）

| 方式 | mean | 抖动 |
|---|---|---|
| `torch.npu.Event(enable_timing=True)` | 1.9352 ms | 0.0454 ms |
| `perf_counter` + `synchronize` | 1.9624 ms | 0.0192 ms |

**结论**：Event 计时完全可用，两者读数一致。`measure_performance` 的现有语义可原样
保留，无需降级方案。**R1 关闭**。

## 4. 设备隔离

| `ASCEND_RT_VISIBLE_DEVICES` | 子进程 `device_count()` |
|---|---|
| `0` | 1 |
| `3` | 1 |
| `0,1` | 2 |

**结论**：按卡隔离有效，调度器可沿用"一任务一卡"模型。

## 5. 编译与缓存（关闭风险 R3）

`TRITON_CACHE_DIR` 生效，产物为 `add_kernel.npubin` / `.ttir` / `.ttadapter` / `.json`。

实测数据（vector add kernel，4096 elem）：

| # | 场景 | 首次调用耗时 |
|---|---|---|
| 1 | 冷启动：有设备 + 空缓存 | **26.7 s** |
| 4/5 | 同一缓存的第二个进程（全热） | **0.21 s** |
| 8 | **全新 kernel** + 已有公共产物的缓存 | **2.03 s** |
| 9 | 全新 kernel + 全空缓存（对照） | 26.5 s |

缓存目录里有两类产物：

- **kernel 相关**：`<hash>/add_kernel.npubin` 等，每个 kernel 一份
- **kernel 无关的公共产物**：`launcher_cxx11abi1.*.so`、`precompiled.h.gch`、
  `npu_utils.so` —— 在不同缓存目录中 hash 相同，**全局可复用**

对比 8 与 9 可知：**26.5 s 里约 24.5 s 是公共产物的一次性 C++ 编译**，可在服务启动时
预热掉。

### per-kernel 编译成本随复杂度与 autotune 宽度变化

上表的 2.03 s 来自 vector add，是最便宜的一档，**不能代表真实负载**。按复杂度重测
（每个 kernel 独立进程，共享已预热的缓存，因此测到的是纯 per-kernel 成本）：

| kernel | 编译耗时 | 新增 cache 目录 |
|---|---|---|
| tiled matmul（`tl.dot` + 累加循环） | 3.87 s | 2 |
| layernorm（两趟 reduction） | 5.68 s | 2 |
| softmax（row-wise reduction） | 5.74 s | 2 |
| flash-attention 风格（嵌套循环 + online softmax） | **7.51 s** | 2 |
| matmul + autotune 2 config | 2.17 s | 2 |
| matmul + autotune 4 config | 4.09 s | 4 |
| matmul + autotune 8 config | **7.93 s** | 8 |

两个结论：

1. **单 config 的 per-kernel 编译在 4–8 s 区间**，不是 vector add 那档的 2 s。
2. **autotune 严格线性放大**：新增 cache 目录数精确等于 config 数，约 1.0 s/config。
   RLHF 产出的 kernel 带 8–16 个 config 很常见，对应 **8–16 s**。

（测量提示：不要在同一进程里连续编译多个 kernel 取数——先编译的产物会被后编译的复用，
把耗时压低。早期一次这样的测量给出「4 config 仅 3.41 s」的假象。）

**口径修正（后补）**：上表的 3.87 s 与前文 vector add 的 2.03 s **不是同一个量**。3.87 s
由旧探针测得，计时区间是真卡上的 `module.run(dev)` + `synchronize()`，含模块加载到设备、
launch 与同步；2.03 s 是无卡纯编译。用同一个 tiled GEMM 把两种口径各测一遍（共享已预热
缓存，取进程内首次之后的稳定值）：

| kernel | 无卡编译 | 真卡首次调用 |
|---|---|---|
| elementwise | 2.10 / 2.13 s | 1.93 s |
| tiled GEMM（`tl.dot`，512³，BLOCK 128×128×64） | 2.49 / 2.42 s | 2.36 s |

两种口径量级相同——**设备侧的模块加载与 launch 不是主要成本**，一次性的设备上下文建立
（首个进程 24.9 s / 5.0 s）已被公共产物预热吸收。因此上表 kernel 之间的**相对**关系
（matmul < layernorm < softmax < flash-attention）与 autotune 的线性放大仍然成立，但绝对值
不应与无卡编译的数字并排比较。

按无卡编译口径，本仓库基准用的两个负载相差有限：**elementwise 2.06 s、GEMM 2.52 s（+22%）**。

### 无设备编译的可行性### 无设备编译的可行性

| 路径 | 无设备可行 | key 与运行时一致 |
|---|---|---|
| `driver.active.get_current_target()` | ✅ 返回 `GPUTarget(backend='npu', arch='Ascend910B3', warp_size=0)` | — |
| `ASTSource` + 显式 target + `triton.compile` | ✅ 编译成功，1.9 s | ❌ key 不同（手工 signature 与 JIT specialization 不一致） |
| `JITFunction.warmup()` | ❌ 触发 `aclInit`，报 `Invalid device ID` | — |

### R3 结论（第三次修订，已实现）

**编译可以从卡上解耦，且已实现。** 结论前后错了两次，记录在此以免重蹈：

| 版本 | 结论 | 错在哪 |
|---|---|---|
| 初版 | 不需要解耦，编译仅 2.0 s | 2.0 s 取自 vector add（最便宜的一档），且多 kernel 在同一进程连续编译互相复用产物、压低了读数 |
| 二版 | 架构上不可能解耦 | 把「`forward()` 需要设备」当成了「编译需要设备」；`warmup()` 的失败只看错误码没看调用栈 |
| **三版（当前）** | **可以解耦，已实现** | — |

#### 为什么可行

`run()` 开头无条件调 `get_current_device()`，在无卡进程里触发 `aclInit` 失败：

```
jit.py:590  device = driver.active.get_current_device()
ascend/driver.py:198 → torch_npu/npu/utils.py:95 → _lazy_init → aclInit 107001
```

但那个 device 只用作 `self.cache[device]` 的字典键、以及给 launch 取 stream，而
`warmup=True` 根本不 launch。**编译真正需要的只有 target**，而
`driver.get_current_target()` 在无卡进程里能正常返回
`GPUTarget(backend='npu', arch='Ascend910B3', warp_size=0)`。

#### 怎么拿到 kernel 签名

Triton 是 JIT，编译签名来自实参（dtype、指针对齐、整数可除性），而提交上来的只有代码
字符串。解法是**让任务代码自己说**：在无卡进程里用 CPU tensor 跑 `forward`，同时把每次
Triton launch 拦成 warmup——kernel 以正确签名完成编译，且什么都没 launch。

#### 实测（8×Ascend910B3）

| 场景 | 结果 |
|---|---|
| 无卡进程 warmup 编译新 kernel | ok，1.98 s，产生新 cache 目录 |
| 真卡执行该 kernel | **0.248 s**，`cache_hit: true`，结果正确 |
| 对照：从未预编译的 kernel | 1.98 s，`cache_hit: false` |
| 无卡进程跑 forward 拦截编译（完整方案） | ok，2.01 s，自动识别出 kernel 名 |
| 真卡执行该任务 | **0.239 s**，`cache_hit: true` |
| 对照：未预编译 | 2.038 s，`cache_hit: false` |

端到端（两池均预热，8 卡）：

```
steady-state new-kernel latency:  7.81 s
repeat submission latency:        7.59 s
```

新 kernel 与缓存命中几乎同速，说明编译已不在占卡路径上。

#### 与 CUDA 路径的关系

CUDA 侧预编译的是 `load_inline` 的静态 C++/CUDA 源码（nvcc 是 AOT，给定
`TORCH_CUDA_ARCH_LIST` 即不查 GPU）。昇腾侧机制不同——JIT + warmup 拦截——但**达成了同一
个目的**：编译不占加速卡。

#### 实现要点

- 预编译在编译池 worker 中执行，worker 启动时通过 `initializer` 清空
  `ASCEND_RT_VISIBLE_DEVICES`，从机制上杜绝占卡；
- 池规模按后端区分：昇腾每个 worker 要 `import torch`（~7.5 s、数百 MB），上限 16，
  而 nvcc 场景是 CPU 核数 × 0.6；
- 编译池同样需要预热，否则第一个任务要等 worker 冷启动的 7.5 s；
- 预编译失败**不影响任务**，只是退回卡上编译（多占几秒）。

### 占卡窗口

| 阶段 | 耗时 | 状态 |
|---|---|---|
| `import torch` | 7.5 s | ✅ 已移出（预热 eval 进程池） |
| kernel 编译 | 2–16 s | ✅ 已移出（无卡预编译） |
| `set_device` + 建 tensor | 1.7 s | 必须占卡 |
| 命中缓存的首次 launch | 0.24 s | 必须占卡 |
| 实际 eval | ~1 s | 必须占卡 |

**新 kernel 占卡窗口：14–26 s → 约 3 s。**

## 6. 昇腾性能模型## 6. 昇腾性能模型## 6. 昇腾性能模型## 6. 昇腾性能模型（用于 README 与 reward 侧预期）

| 阶段 | CUDA (A800) | Ascend (910B3) |
|---|---|---|
| 服务启动一次性开销 | 无 | ~25 s 公共产物预热 + 两个进程池预热 |
| 新 kernel 编译 | 40–80 s（CPU 池，不占卡） | 2–16 s（**CPU 池，不占卡**） |
| 相同代码缓存命中 | ~0.5 s | 0.24 s |
| 新 kernel 占卡窗口 | — | **约 3 s** |
| 稳态端到端延迟（新 kernel） | — | 7.81 s（含不占卡的预编译与调度） |
