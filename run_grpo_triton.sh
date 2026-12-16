#!/usr/bin/env bash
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

# GRPO on the distilled Triton corpus, rewarded by running kernels on real NPUs.
#
# Topology: two nodes train (16 cards), one separate job runs the sandbox (8 cards).
# The sandbox publishes its address to a file on the shared filesystem because pods get dynamic IPs
# and a BATCH job has no DNS name.
set -xo pipefail

export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export PYTHONPATH=${PYTHONPATH:-}
for env_script in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
  [ -f "$env_script" ] && source "$env_script"
done
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_CONNECT_TIMEOUT=1800
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export TRANSFORMERS_VERBOSITY=error

ROOT=${ROOT:-/workspace/triton_rl}
RL=$ROOT/rl
# The rescaled-corpus model trained at lr 1e-5: 35.7%/21.0% level1/level2 correct
# against iter200's 26.5%/7.0%, and 94% of its answers carry a kernel.
MODEL_PATH=${MODEL_PATH:-$ROOT/models/sft_ascend_triton_v2-iter171}
TRAIN_FILE=${TRAIN_FILE:-$RL/data/rl_triton/train.parquet}
TEST_FILE=${TEST_FILE:-$RL/data/rl_triton/test.parquet}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REWARD_FILE=${REWARD_FILE:-$HERE/reward/sandbox_reward.py}

# Wait for the sandbox to publish its address rather than hardcoding one.
ADDR_FILE=${ADDR_FILE:-$RL/sandbox_addr.txt}
for i in $(seq 1 60); do
  [ -f "$ADDR_FILE" ] && break
  echo "waiting for sandbox address ($i/60)"; sleep 20
done
SANDBOX_ADDR=$(cat "$ADDR_FILE" 2>/dev/null)
[ -z "$SANDBOX_ADDR" ] && { echo "no sandbox address at $ADDR_FILE"; exit 1; }
echo "sandbox: $SANDBOX_ADDR"

NNODES=${NNODES:-${WORLD_SIZE:-2}}
NPUS_PER_NODE=8
TP=${TP:-4}
# Prompts run to 3643 tokens (the worked example is kept, as in SFT); responses need
# room for a full reasoning trace plus a kernel - SFT outputs averaged 4652 tokens.
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-12288}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
# verl multiplies this by rollout.n and asserts the product divides the DP group
# (engine_workers.py:266). rollout_n=4 shares a factor with the 16-card DP group, so
# unlike rollout_n=5 -- which pinned this to a single legal value -- several sizes
# work here. 8 gives four gradient updates per step instead of one.
# Run preflight.py after touching this.
# Halved when rollout_n went to 8, to keep the product at the 32 that run R4
# proved fits. At 8 x 8 = 64 every rank OOMed in update_actor (run R9:
# 52.5 GiB allocated, another 5.4 GiB requested, 60.96 GiB card). The memory
# model in preflight.py has no term that scales with the mini batch, so it
# passed that config - the ceiling here is measured, not derived.
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-4}
# Every rollout is a kernel the sandbox has to compile and run, so this sets the
# reward load as much as the gradient signal: 32 prompts x 8 = 256 evaluations
# per step against 128 before. Run R4 averaged 10.5 min/step at 4, and the
# sandbox was already the bottleneck there rather than the training cards.
ROLLOUT_N=${ROLLOUT_N:-8}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-100}
# Checkpoints are keyed only by step, so runs sharing a directory share a resume
# pointer: `auto` reads latest_checkpointed_iteration.txt and continues from it.
# That is what makes extending a finished run a one-liner
# (TOTAL_TRAINING_STEPS=140 ./run_grpo_triton.sh), and it is why a throwaway run -
# a few steps to time a config - must get its own CHECKPOINT_DIR. Writing a 3-step
# checkpoint into the main tree rewrites that pointer and the next resume picks it up.
RESUME_MODE=${RESUME_MODE:-auto}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$RL/checkpoints}
# Runs R10 and R11 saved every 20 steps, so the whole record of that
# lineage is two checkpoints: step 20 solved 67 KernelBench problems and step 40
# solved 44. Nothing in between exists, and the collapse was found by the
# benchmark weeks later rather than by the run. At 10 a 60-step run leaves six
# points instead of three - enough to see a turn - without filling the
# filesystem, which each checkpoint costs 92 GB of.
# A clean run needs its own CHECKPOINT_DIR: resume_mode=auto follows
# latest_checkpointed_iteration.txt, and this cadence rewrites it twice as often.
SAVE_FREQ=${SAVE_FREQ:-10}
# Left at run R10's value on purpose: the corpus is the one variable this run
# changes, so the result is attributable. Worth knowing what the old value did -
# across steps 11-23 entropy fell 0.493 -> 0.451 and kl_loss rose 0.0021 ->
# 0.0082 without pausing, while responses shrank 6634 -> 5449 tokens. If the
# same drift appears against the mixed corpus, 0.01 is the next lever.
KL_LOSS_COEF=${KL_LOSS_COEF:-0.001}
# trainer.v1.sampler.sync_refill_failed_groups stays at verl's default, off. It
# is how the reward breaker stops a run: a tripped breaker raises on every call,
# verl marks each group failed, and a batch with no trajectories makes the replay
# buffer raise "no materializable trajectories". Run R11 died exactly so, after
# 651 "sandbox unreachable". Refill replaces failed groups with fresh prompts
# instead: run R13 had it on and trained fifteen steps past its tripped
# breaker, one of them eleven hours of refilling.
# Token budget per card for the forward/backward passes. Dynamic batching packs
# sequences up to this, which is what makes variable-length RL batches tractable.
# Must be >= the longest single sequence: seqlen_balancing.py asserts
# max_token_len >= max_seq_len. Anything larger just lets dynamic_bsz pack two full
# sequences into one micro-batch, which doubles the entropy peak for no gain -- at
# 32768 that peak measured 27.8 GiB on a 910B3 and OOM'd run R2.
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}

set -e
mkdir -p "$RL/logs"
cd "${VERL_DIR:-/workspace/verl}"
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$TEST_FILE" \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TP \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    reward.custom_reward_function.path="$REWARD_FILE" \
    reward.custom_reward_function.name=compute_score \
    +reward.custom_reward_function.reward_kwargs.sandbox_addr="$SANDBOX_ADDR" \
    trainer.logger='["console"]' \
    trainer.project_name=verl_grpo_triton \
    trainer.experiment_name=qwen3_8b_triton_$(date +%Y%m%d_%H%M) \
    trainer.n_gpus_per_node=$NPUS_PER_NODE \
    trainer.nnodes=$NNODES \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.total_training_steps=$TOTAL_TRAINING_STEPS \
    trainer.resume_mode=$RESUME_MODE \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=$SAVE_FREQ \
    trainer.default_local_dir="$CHECKPOINT_DIR" \
    2>&1 | tee "$RL/logs/grpo_$(date +%Y%m%d_%H%M).log"
