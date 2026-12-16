# 从算子语料到昇腾实机评测

所有命令从仓库根目录执行。先按任务选择环境，准备可信的算子源码、训练语料和权重。原项目数据、内部镜像、教师服务和模型权重均未打包。可以从已有的 SFT 权重开始 GRPO，也可以直接评测已有模型。

## 硬件要求

| 用途 | 规格 |
|---|---|
| RL 训练 | Atlas 900 A2 PODc（910B3），2 节点 × 8 卡 |
| 奖励沙箱 | 同型号 1 节点 × 8 卡，**必须与训练分离** |
| 评测生成 | 同型号 4 卡（TP=4） |

沙箱不能和训练挤在同一批卡上：它要独占卡来编译并执行候选 kernel，而训练全程占着显存。
分开还有一个好处——沙箱崩了不会带走训练进程。

## 软件要求

训练镜像由 `verl.Dockerfile` 构建，版本组合取自 verl 官方的昇腾 A2 Dockerfile：

| 组件 | 版本 |
|---|---|
| 基础镜像 | `ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11` |
| CANN | 8.5.0 |
| Python | 3.11 |
| vLLM / vllm-ascend | 0.18.0 |
| MindSpeed / Megatron-LM | 0.12.1 / core_v0.12.1 |
| verl | main（含 TransferQueue） |
| triton-ascend | 3.2.2 |
| transformers / numpy | 4.57.6 / 1.26.4 |

沙箱镜像另装：CANN 8.5.0、torch_npu 2.7.1、triton-ascend 3.2.0、Python 3.11。

> **生成与判定需要两个不同镜像。** 生成需要 vLLM，判定需要沙箱，没有单个镜像同时具备。
> 升级训练侧的 torch 可能打破沙箱，而沙箱是 RL 的唯一奖励来源 —— 两者应当分离，通过 ZMQ 通信。

在各环境运行 `python3 -m pip install -r requirements.txt` 安装额外依赖。SFT 还需要单独配置 MindSpeed-LLM 和匹配的 Megatron-LM，训练镜像只覆盖 GRPO 和生成。

原样例在 910B3 单机八卡上验证过服务启动、单个算子判定、6 道题筛选和奖励分档。独立版尚未重新跑过完整多机训练。下列构建使用了可移动分支，复现实验时请记录实际检出的提交。

## 构建 GRPO 镜像

```bash
mkdir -p verl_build && cd verl_build
git clone --depth 1 -b v0.18.0           https://github.com/vllm-project/vllm.git        vllm
git clone --depth 1 -b releases/v0.18.0  https://github.com/vllm-project/vllm-ascend.git vllm-ascend
git clone --depth 1 -b 2.3.0_core_r0.12.1 https://gitcode.com/Ascend/MindSpeed.git       MindSpeed
git clone --depth 1 -b core_v0.12.1      https://github.com/NVIDIA/Megatron-LM.git       Megatron-LM
git clone --depth 1 -b main              https://github.com/volcengine/verl.git          verl
git clone --depth 1 https://gitcode.com/Ascend/TransferQueue.git                         TransferQueue

cp ../verl.Dockerfile ./Dockerfile
docker build --network=host -t verl-ascend:cann8.5.0-a2-910b .
cd ..
```

## 运行约定

在训练、沙箱和评测节点挂载同一份共享工作目录，各自设置下列变量。每次独立实验使用新的目录，防止读到旧的地址和断点。两个训练容器内的仓库路径也应一致。

```bash
export ROOT="$HOME/triton-run"
mkdir -p "$ROOT/rl" "$ROOT/models"
```

服务会执行提交的 Python 代码。只在隔离的可信内网部署，限制端口访问，不向公网开放。服务容器不要挂载凭据、宿主机控制接口或无关目录。代码检查只用于评测判定，不能提供安全隔离。

在独占的沙箱节点以前台任务启动服务。地址将在服务绑定端口后写入 `$ROOT/rl/sandbox_addr.txt`。

```bash
bash sandbox/run_sandbox_service.sh
```

![沙箱架构](../figures/sandbox_architecture.png)

## 自备数据

将算子放在 `$ROOT/operators`，把各分组的索引放在 `$ROOT/splits`。每个算子文件定义 `Model`、`get_inputs()` 和 `get_init_inputs()`。每条索引占一行。下面是一条示例记录。

```json
{"id":"add_001","dataset":"demo","path":"add.py"}
```

路径相对算子目录。每组内 ID 唯一，原始算子与形状放大版的 ID 保持相同，避免同一算子跨训练集和验证集。请分开准备 SFT、RL 和评测题目，避免泄漏。原实验使用 4924 条 SFT 语料、5818 条 RL 训练数据和 256 条验证数据。

## 蒸馏与监督微调

已有 HF 格式微调权重可跳到下一节。蒸馏需要授权的聊天补全服务，非流式返回 `reasoning_content`、正文和 `usage.total_tokens`。设置 `LLM_API_URL` 为完整接口地址、`TEACHER_MODEL` 为模型名。由运行环境通过受保护的凭据文件注入 `LLM_KEY`，只在蒸馏进程中使用。运行前确认允许将算子内容发给所选服务。

以下命令读取 `sft.jsonl`。每个输出目录只可使用一次。蒸馏调用共享提示词，对候选代码做静态检查和实机判定，数据构建脚本再过滤超长和缺少推理过程的样本。通过判定的回答与训练文件保存在共享工作目录，请将它们与公开源码分开。

```bash
python3 -m distill_sft.run_distill --split sft --model "$TEACHER_MODEL" \
  --splits-dir "$ROOT/splits" --sources-dir "$ROOT/operators" --out "$ROOT/runs/sft"
python3 -m distill_sft.build_sft_dataset --run "$ROOT/runs/sft" \
  --max-tokens 16384 --out "$ROOT/data/sft_ascend_triton_v2.jsonl"
```

若有放大形状的 SFT 数据，用不同的分组名和目录再次蒸馏，构建时重复传入 `--run` 合并两组。先检查保留条数，再在配置好 MindSpeed-LLM 的环境中将 Qwen3-8B 放入 `$ROOT/models/Qwen3-8B`。设置 `CODE_DIR` 指向可运行的 MindSpeed-LLM 源码，默认使用容器内的 `/workspace/MindSpeed-LLM`。

```bash
bash distill_sft/train/preprocess_sft.sh
bash distill_sft/train/convert_ckpt_hf2mcore.sh
```

在两个训练节点分别设置相同的 `MASTER_ADDR` 和 `MASTER_PORT`，`WORLD_SIZE=2`，`RANK` 依次设为 0、1。这些变量需要导出到进程环境。以下示例设置保存间隔以保留第 171 步，训练结束后只在一个节点导出，转换时不要并发写入同一断点目录。

```bash
SAVE_INTERVAL=171 bash distill_sft/train/tune_qwen3_8b_16card.sh
```

```bash
ITER=171 bash distill_sft/train/convert_ckpt_mcore2hf.sh
```

## GRPO 训练

读取 `rl.jsonl` 和 `rescaled_rl.jsonl`。只有一组时使用 `--split rl`。默认验证集为 256 条，调试小数据时请用 `--val-size` 指定更小的正数并留出训练样本。

```bash
python3 prepare_rl_data.py --splits-dir "$ROOT/splits" --sources-dir "$ROOT/operators" \
  --out "$ROOT/rl/data/rl_triton"
python3 preflight.py
```

默认微调权重为 `$ROOT/models/sft_ascend_triton_v2-iter171`。使用其他权重时设置 `MODEL_PATH`。在两个独占训练节点配置上节的分布式环境变量，确保沙箱已启动，分别执行

```bash
bash launch_grpo_multinode.sh
```

关键配置（全部可用环境变量覆盖，默认值见脚本内注释，每条都注明了实测来由）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `MAX_PROMPT_LENGTH` | 4096 | 实测最长 prompt 3643 token |
| `MAX_RESPONSE_LENGTH` | 12288 | SFT 输出均 4652、p95 约 6000 |
| `TRAIN_BATCH_SIZE` / `ROLLOUT_N` | 32 / 8 | 每 step 256 次实机评测 |
| `PPO_MINI_BATCH_SIZE` | 4 | 与 `rollout.n` 之积须整除 DP 组；64 时全 rank OOM |
| `PPO_MAX_TOKEN_LEN_PER_GPU` | 16384 | 须 ≥ 最长序列；32768 时熵峰值 27.8 GiB 并 OOM |
| `KL_LOSS_COEF` | 0.001 | |
| `SAVE_FREQ` | 10 | 单个 checkpoint 约 92 GB |

改动批次或长度后请先跑 `python3 preflight.py` 校验显存与整除约束。

### 奖励分档

```
0.0    没有代码块
0.05   回退到 torch 算子 / 没有 @triton.jit（沙箱的回退检测拒绝）
0.1    真写了 kernel 但编译不过
0.2    能跑但数值不对
1.0    正确
```

分档保留了梯度 —— 编译失败（0.1）比彻底不写（0.0）好，能跑但算错（0.2）又比编译失败好。

训练默认使用 `skip_perf`，不按速度加分。若沙箱不可达，应先处理服务问题。请保持 `sync_refill_failed_groups` 关闭，避免丢弃失败的轨迹组后无限重试。

导出已有的第 80 步断点

```bash
CKPT="$ROOT/rl/checkpoints" STEPS=80 NAME=triton bash merge_rl_ckpt.sh
```

### KernelBench

评测集不内联，单独克隆（第三方仓，MIT License）。原实验全部分数在以下 commit 上测得，
换 commit 题面可能变化、分数不可比：

```bash
git clone https://github.com/ScalingIntelligence/KernelBench.git eval/KernelBench
git -C eval/KernelBench checkout 423217d9fda91e0c2d67e4a43bf62f96f6d104f1
```

训练与沙箱节点通常访问不到 github（`verl.Dockerfile` 里依赖仓库同样是在构建机上克隆后
COPY 进镜像的）。在能联网的机器上克隆后整目录拷到 `eval/KernelBench`，效果相同。

筛选参考实现在昇腾上能跑的题目：

```bash
python3 eval/screen_npu.py --concurrency 8   # 一卡一任务
```

level1 的 `41_Max_Pooling_1D` 与 `43_Max_Pooling_3D` 被排除（参考实现本身在 `torch_npu` 的
`exec_max_pool{2,3}d_with_indices` 内失败），**筛选后 198 题**是原实验全部分数的分母。
换分母的分数不可比，被排除的题目一律并列报出而非静默丢弃。

## 生成与判定

确保两侧共享仓库中的 `eval/results` 目录，或者按步骤同步其中的 `baseline.json` 和候选文件。先在生成环境执行

```bash
MODEL="$ROOT/models/triton-step80" OUT=results/candidates_step80.jsonl bash eval/run_generate.sh
```

再在能够访问沙箱的环境执行下列两条命令中的一条。后者额外对通过的样本执行回退检查。

```bash
bash eval/run_evaluate.sh step80
STRICT=1 bash eval/run_evaluate.sh step80
```

主结果保存在 `eval/results/score_kb_step80.json`。严格判定记录单独保存。对照组可使用 `eval/generate_api.py`，其流式接口与蒸馏的非流式接口要求不同。
