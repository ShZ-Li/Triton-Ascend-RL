# 第三方依赖与实验材料

项目通过外部安装或下载使用以下组件。对应项目的许可、署名和使用条件以实际采用的版本为准。

| 用途 | 项目 |
|---|---|
| 算子评测 | [KernelBench](https://github.com/ScalingIntelligence/KernelBench)（MIT，版本见[评测指南](docs/training.md)） |
| 基座模型 | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| 监督微调 | [MindSpeed-LLM](https://gitcode.com/Ascend/MindSpeed-LLM)、[Megatron-LM](https://github.com/NVIDIA/Megatron-LM) |
| 强化学习 | [verl](https://github.com/volcengine/verl)、[MindSpeed](https://gitcode.com/Ascend/MindSpeed)、[TransferQueue](https://gitcode.com/Ascend/TransferQueue) |
| 生成与执行 | [vLLM](https://github.com/vllm-project/vllm)、[vLLM-Ascend](https://github.com/vllm-project/vllm-ascend)、[Triton-Ascend](https://gitcode.com/Ascend/triton-ascend) |

模型权重、训练数据、教师模型响应和 KernelBench 题库均未打包。使用自备语料时，请核对其来源、教师服务的输入和输出使用条件以及模型发布范围。
