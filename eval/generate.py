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

"""Generate a Triton kernel for every baseline problem.

The prompt is the one the model was trained against - `eval/training_prompt.md`
is read, never copied, because a benchmark run that prompts differently from
training measures something else. Decoding follows what the distillation runs
settled on: Qwen3's recommended temperature 0.6 / top_p 0.95 / top_k 20 with a
1.05 repetition penalty, and a token budget wide enough that the reasoning trace
is not cut off mid-thought.

    python3 generate.py --model $ROOT/models/qwen3-8b-triton-sft-iter200 \
                        --baseline results/baseline.json --out results/candidates.jsonl
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapters.problem import load_problem  # noqa: E402
from adapters.training_prompt import TRAINING_PROMPT, load_prompt  # noqa: E402

# below 4096 the reasoning trace is truncated and the model
# looks like it refuses to write code. The SFT outputs averaged ~4.6k tokens.
MAX_TOKENS = 16384
# The RL rollouts run at 0.5 because the trainer's weights share the card. A
# generation run owns the device, and throughput here is bounded by how many
# sequences fit in the KV cache rather than by compute - the same engine managed
# 49 tok/s with 4 prompts in flight and 744 tok/s with 198. Leaving half the
# card unused buys nothing. 0.85 keeps headroom for the weights and activations.
GPU_MEMORY_UTILIZATION = 0.85
DECODING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
            "repetition_penalty": 1.05, "max_tokens": MAX_TOKENS}


def build_prompts(problems, template: str, tokenizer):
    """One chat-formatted prompt per problem, rendered exactly as in training."""
    prompts = []
    for p in problems:
        content = template.format(code=p.reference_source)
        prompts.append(tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True))
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", default=str(HERE / "results" / "baseline.json"))
    ap.add_argument("--problems", default=str(HERE / "KernelBench" / "KernelBench"))
    ap.add_argument("--prompt", default=str(TRAINING_PROMPT))
    ap.add_argument("--out", default=str(HERE / "results" / "candidates.jsonl"))
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--tensor-parallel", type=int, default=int(os.environ.get("TP", "4")))
    ap.add_argument("--limit", type=int, default=0, help="smoke-test a few problems")
    ap.add_argument("--gpu-memory-utilization", type=float,
                    default=GPU_MEMORY_UTILIZATION)
    args = ap.parse_args()

    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    supported = [(p["level"], p["name"]) for p in baseline["problems"] if p["supported"]]
    if args.limit:
        supported = supported[:args.limit]
    root = Path(args.problems)
    problems = [load_problem(next((root / level).glob(f"{name}.py")))
                for level, name in supported]
    template = load_prompt(args.prompt)
    print(f"{len(problems)} problems x {args.samples} samples", flush=True)

    # torch builds its OpenMP thread pool on import, and that pool does not survive
    # a fork: vLLM's multiproc executor forks one worker per card, and the child
    # aborts with "Invalid thread pool!" from ParallelOpenMP.cpp before it can load
    # anything. Spawning re-imports torch in a clean process instead. This must be
    # set before vllm is imported.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = build_prompts(problems, template, tokenizer)

    # Say what is about to happen before the engine goes quiet: loading and
    # graph capture take tens of minutes on this hardware and emit nothing
    # through a pipe, so without this a running job is indistinguishable from a
    # hung one for the whole of it.
    print(f"loading {args.model} (tp={args.tensor_parallel}, "
          f"gpu_mem={args.gpu_memory_utilization})...", flush=True)
    load_started = time.time()
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel,
              max_model_len=MAX_TOKENS + 8192, trust_remote_code=True,
              gpu_memory_utilization=args.gpu_memory_utilization)
    print(f"engine ready in {time.time() - load_started:.0f}s", flush=True)
    started = time.time()
    outputs = llm.generate(prompts, SamplingParams(n=args.samples, **DECODING))
    print(f"generated in {time.time() - started:.0f}s", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for problem, output in zip(problems, outputs):
            for i, completion in enumerate(output.outputs):
                f.write(json.dumps({
                    "level": problem.level,
                    "name": problem.name,
                    "sample": i,
                    "answer": completion.text,
                    "finish_reason": completion.finish_reason,
                }) + "\n")
    n = len(problems) * args.samples
    print(f"wrote {n} candidates -> {out}")
    truncated = sum(1 for o in outputs for c in o.outputs if c.finish_reason == "length")
    if truncated:
        # Not fatal, but it is the difference between "the model cannot" and
        # "the model was cut off", and the scores must not confuse the two.
        print(f"WARNING: {truncated}/{n} hit the token limit and were truncated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
