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

"""Check the verl invariants that otherwise fail 20-45 minutes into a 16-card run.

verl asserts these inside workers, so a violation only surfaces after the queue
wait, the model load, validation, and however many rollouts precede the offending
stage. Each check below cites the assertion it mirrors.

    python3 preflight.py                 # check run_grpo_triton.sh's defaults
    python3 preflight.py ROLLOUT_N=3     # check an override before submitting
"""
import re
import sys
from dataclasses import dataclass
from pathlib import Path

SCRIPT = Path(__file__).parent / "run_grpo_triton.sh"


@dataclass
class Config:
    train_batch_size: int
    rollout_n: int
    ppo_mini_batch_size: int
    max_prompt_length: int
    max_response_length: int
    ppo_max_token_len_per_gpu: int
    n_gpus_per_node: int
    nnodes: int
    ulysses_sequence_parallel_size: int = 1
    parameter_sync_step: int = 1
    vocab_size: int = 151936            # Qwen3
    gpu_memory_utilization: float = 0.5
    device_memory_gib: float = 60.96    # 910B3
    entropy_chunking: bool = True

    @property
    def entropy_peak_gib(self) -> float:
        """Peak of the entropy computation in compute_log_prob.

        Measured on a 910B3 across 8192/12288/16384 tokens: the peak is 3x the bf16
        logits tensor when chunked and 6x when not, because each chunk is cast to
        fp32 and the allocator holds them. chunk_size does not change it.
        """
        logits_gib = self.ppo_max_token_len_per_gpu * self.vocab_size * 2 / 2**30
        return logits_gib * (3 if self.entropy_chunking else 6)

    @property
    def world_size(self) -> int:
        return self.n_gpus_per_node * self.nnodes

    @property
    def dp_size(self) -> int:
        # FSDP data-parallel group; sequence parallelism carves ranks out of it.
        return self.world_size // self.ulysses_sequence_parallel_size

    @property
    def mini_batch_size(self) -> int:
        # trainer_base.py:1724 multiplies the configured mini batch by rollout.n.
        return self.ppo_mini_batch_size * self.rollout_n

    @property
    def max_seq_len(self) -> int:
        return self.max_prompt_length + self.max_response_length


def check(c: Config) -> list[str]:
    failures = []

    # engine_workers.py:266
    if c.mini_batch_size % c.dp_size:
        failures.append(
            f"mini_batch_size={c.mini_batch_size} (ppo_mini_batch_size={c.ppo_mini_batch_size} "
            f"x rollout_n={c.rollout_n}) is not divisible by dp_size={c.dp_size}. "
            f"Since gcd(rollout_n, dp_size) is often 1, ppo_mini_batch_size usually has to be "
            f"a multiple of {c.dp_size // _gcd(c.rollout_n, c.dp_size)}."
        )

    # ppo_mini_batch_size is a slice of the collected batch, so it cannot exceed it.
    if c.ppo_mini_batch_size > c.train_batch_size:
        failures.append(
            f"ppo_mini_batch_size={c.ppo_mini_batch_size} exceeds train_batch_size={c.train_batch_size}"
        )

    # seqlen_balancing.py:384
    if c.ppo_max_token_len_per_gpu < c.max_seq_len:
        failures.append(
            f"ppo_max_token_len_per_gpu={c.ppo_max_token_len_per_gpu} < max_seq_len={c.max_seq_len} "
            f"(prompt {c.max_prompt_length} + response {c.max_response_length})"
        )

    # trainer_base.py:511
    if c.train_batch_size % c.parameter_sync_step:
        failures.append(
            f"train_batch_size={c.train_batch_size} not divisible by "
            f"parameter_sync_step={c.parameter_sync_step}"
        )

    # vLLM keeps its KV cache through compute_log_prob even with free_cache_engine,
    # so budget as if it never releases. MODEL_BASELINE_GIB is the post-FSDP figure
    # logged by run R3 with param and optimizer offload on.
    MODEL_BASELINE_GIB = 5.6
    vllm_gib = c.gpu_memory_utilization * c.device_memory_gib
    needed = vllm_gib + MODEL_BASELINE_GIB + c.entropy_peak_gib
    if needed > c.device_memory_gib:
        failures.append(
            f"memory: vLLM {vllm_gib:.1f} + model {MODEL_BASELINE_GIB} + entropy peak "
            f"{c.entropy_peak_gib:.1f} = {needed:.1f} GiB exceeds {c.device_memory_gib} GiB. "
            f"Lower gpu_memory_utilization, or the token budget (which is pinned at "
            f"max_seq_len={c.max_seq_len}), or enable entropy chunking."
        )

    if c.ulysses_sequence_parallel_size > 1 and c.world_size % c.ulysses_sequence_parallel_size:
        failures.append(
            f"world_size={c.world_size} not divisible by "
            f"ulysses_sequence_parallel_size={c.ulysses_sequence_parallel_size}"
        )

    return failures


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def from_script(overrides: dict[str, str]) -> Config:
    """Read the launch script's ${VAR:-default} values, applying any overrides."""
    text = SCRIPT.read_text(encoding="utf-8")

    def var(name: str, fallback: int | None = None) -> int:
        if name in overrides:
            return int(overrides[name])
        m = re.search(rf"^{name}=\$\{{{name}:-([^}}]+)\}}", text, re.M)
        if not m:
            if fallback is None:
                raise SystemExit(f"{name} not found in {SCRIPT.name}")
            return fallback
        raw = m.group(1)
        if ":-" in raw:  # nested default, e.g. ${NNODES:-${WORLD_SIZE:-2}}
            raw = raw.rsplit(":-", 1)[1].rstrip("}")
        if raw.startswith("$(("):  # arithmetic expansion, e.g. $((A + B))
            expr = raw[3:-2] if raw.endswith("))") else raw[3:]
            for token in re.findall(r"[A-Z_]+", expr):
                expr = expr.replace(token, str(var(token)))
            return eval(expr)  # noqa: S307 - arithmetic over ints we just substituted
        return int(raw)

    return Config(
        train_batch_size=var("TRAIN_BATCH_SIZE"),
        rollout_n=var("ROLLOUT_N"),
        ppo_mini_batch_size=var("PPO_MINI_BATCH_SIZE"),
        max_prompt_length=var("MAX_PROMPT_LENGTH"),
        max_response_length=var("MAX_RESPONSE_LENGTH"),
        ppo_max_token_len_per_gpu=var("PPO_MAX_TOKEN_LEN_PER_GPU"),
        n_gpus_per_node=var("N_GPUS_PER_NODE", 8),
        nnodes=var("NNODES", 2),
    )


def main() -> int:
    overrides = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
    c = from_script(overrides)
    print(f"world_size={c.world_size}  dp_size={c.dp_size}  "
          f"mini_batch_size={c.mini_batch_size}  max_seq_len={c.max_seq_len}")
    failures = check(c)
    for f in failures:
        print(f"FAIL  {f}")
    print("preflight OK" if not failures else f"\n{len(failures)} blocking issue(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
