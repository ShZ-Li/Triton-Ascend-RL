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

# Multi-node entrypoint: build the Ray cluster, then let rank 0 drive training.
#
# verl schedules through Ray, not torchrun, so both nodes must join one cluster
# before the trainer starts. PyTorchJob injects MASTER_ADDR / RANK / WORLD_SIZE, so
# the role is derived from RANK rather than by comparing IPs as the official example
# does - pods have dynamic IPs and the comparison is fragile.
set -xo pipefail

export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export PYTHONPATH=${PYTHONPATH:-}
for env_script in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
  [ -f "$env_script" ] && source "$env_script"
done

# Where this example is deployed; run_grpo_triton.sh is read from here.
RL=${RL:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
NNODES=${WORLD_SIZE:-2}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
RAY_PORT=${RAY_PORT:-6766}
RAY_WAIT_TRIES=${RAY_WAIT_TRIES:-120}
RAY_WAIT_SLEEP=${RAY_WAIT_SLEEP:-10}

export RAY_DEDUP_LOGS=0
export HYDRA_FULL_ERROR=1
export TASK_QUEUE_ENABLE=1
export HCCL_ASYNC_ERROR_HANDLING=0
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_DEACTIVATE_ASYNC_LOAD=1
export TRANSFORMERS_VERBOSITY=error
ulimit -n 32768

CURRENT_IP=$(hostname -I | awk '{print $1}')
IFNAME=$(ip route get "$MASTER_ADDR" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}')
export HCCL_SOCKET_IFNAME=${IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${IFNAME:-eth0}
echo "rank=$NODE_RANK/$NNODES ip=$CURRENT_IP master=$MASTER_ADDR ifname=$HCCL_SOCKET_IFNAME"

# Ray actors inherit the cwd of `ray start`. With cwd=/workspace the source tree at
# /workspace/vllm shadows the installed package as a namespace package and
# `from vllm import LLM` fails with "unknown location". Verified: /workspace fails,
# /workspace/verl and /root both work.
cd "${VERL_DIR:-/workspace/verl}" || exit 1

if [ "$NODE_RANK" = "0" ]; then
  ray start --head --port "$RAY_PORT" --node-ip-address="$CURRENT_IP" \
      --dashboard-host="$CURRENT_IP" --dashboard-port=8260 \
      --resources="{\"NPU\": $NPUS_PER_NODE}" || exit 1
  # Wait for every node to register before starting. Running out of patience must
  # exit rather than train: verl reports a short cluster as "Total available GPUs
  # 8.0 is less than total desired GPUs 16", which reads like a scheduling bug and
  # is not one. One run held 16 cards for 30 minutes there after its master
  # container restarted and the worker, already exited, could never rejoin.
  for i in $(seq 1 "$RAY_WAIT_TRIES"); do
    n=$(ray status 2>/dev/null | awk '/NPU/{split($1, a, "/"); print int(a[2]); exit}')
    have=$(( ${n:-0} / NPUS_PER_NODE ))
    [ "$have" -eq "$NNODES" ] && { echo "ray cluster ready: $have nodes"; break; }
    echo "waiting for ray nodes: $have/$NNODES ($i/$RAY_WAIT_TRIES)"; sleep "$RAY_WAIT_SLEEP"
  done
  ray status
  if [ "${have:-0}" -ne "$NNODES" ]; then
    echo "ray cluster never formed: ${have:-0}/$NNODES nodes after $((RAY_WAIT_TRIES * RAY_WAIT_SLEEP))s"
    exit 1
  fi
  bash "$RL/run_grpo_triton.sh"
else
  for i in $(seq 1 120); do
    ray start --address="$MASTER_ADDR:$RAY_PORT" --node-ip-address="$CURRENT_IP" \
        --resources="{\"NPU\": $NPUS_PER_NODE}" && break
    echo "retry joining ray ($i/120)"; sleep 10
  done
  ray status
  # Worker stays alive for the duration; rank 0 owns the training loop.
  while ray status >/dev/null 2>&1; do sleep 60; done
  echo "ray cluster gone, worker exiting"
fi
