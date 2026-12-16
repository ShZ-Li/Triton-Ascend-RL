# Triton-Ascend-RL

在昇腾 910B 上用真实执行反馈训练 Qwen3-8B，把 PyTorch 算子改写为 Triton 内核。

训练过程覆盖教师模型蒸馏、监督微调和 GRPO。每个候选内核由独立的昇腾沙箱编译、执行，并与 PyTorch 参考输出对比。训练奖励反映编译和数值正确性，默认跳过计时。

[训练与评测指南](docs/training.md) · [实验设置与消融](docs/experiments.md) · [第三方依赖](NOTICE.md)

## 实验结果

在昇腾 910B 上筛选出 198 道能运行参考实现的 KernelBench 题，每题采样一次。第 80 步模型比 SFT 起点多解出 46 道题。

| 模型 | 正确题数 | 正确率 |
|---|---:|---:|
| Qwen3-8B | 8 | 4.0% |
| DeepSeek-R1-0528 | 56 | 28.3% |
| Qwen3-8B 经 SFT | 67 | 33.8% |
| SFT 后经 GRPO 第 80 步 | **113** | **57.1%** |

主评测采用 `--skip-perf --hack-detect off`。结果只衡量数值正确性，未证明相对 PyTorch 有加速。去除昇腾硬件提示后，第 80 步模型仅解出 24 题，使用不同提示词时应分别报告结果。

![不同 GRPO 训练步数下的 KernelBench 正确率](figures/kernelbench.svg)

## 在普通电脑上试跑

从仓库根目录运行。只需要 Python 3.11 或更高版本，无需下载模型或连接沙箱。

```bash
python3 preflight.py
python3 eval/score.py --baseline examples/baseline.json --verdicts examples/verdicts.json
```

第一条命令检查训练脚本的默认批次和序列长度配置。第二条命令汇总两道模拟题，一道数值正确，一道数值不匹配，预期 `fast_0` 为 `0.500`。示例没有运行真实内核。

## 从哪里开始

| 目标 | 入口 |
|---|---|
| 用自己的算子构建 SFT 语料 | [蒸馏入口](distill_sft/run_distill.py) 和 [数据筛选](distill_sft/build_sft_dataset.py) |
| 启动 Qwen3-8B 监督微调 | [MindSpeed-LLM 脚本](distill_sft/train/) |
| 从已有模型开始强化学习 | [数据准备](prepare_rl_data.py) 和 [多机训练](launch_grpo_multinode.sh) |
| 理解实机奖励如何计算 | [奖励函数](reward/sandbox_reward.py) 和 [沙箱服务](sandbox/service/) |
| 评测已有权重 | [评测代码](eval/) 和 [训练提示词](eval/training_prompt.md) |

本仓库提供代码和离线示例。完整训练需要用户自行准备有权使用的算子语料、模型权重和昇腾环境。原实验使用 16 张训练卡和另外 8 张沙箱卡。沙箱会执行生成代码，只应在隔离的可信环境中运行。

## 离线测试

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
(cd sandbox/service && python -m pytest -q tests)
```

没有本地 KernelBench、可用的预编译环境或真实沙箱时，相关测试会标记为跳过。两组测试分别使用各自的配置。

## 许可

Copyright (c) 2026 Harbin Institute of Technology.

本项目代码采用 [Apache License 2.0](LICENSE)。第三方依赖、数据和模型的使用条件见[第三方说明](NOTICE.md)。
