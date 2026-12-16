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

# FSDP shards -> one HF model per RL checkpoint step, for KernelBench generation.
#
# The actor is saved as 16 rank shards; generation needs one HF directory. verl
# ships the merger and verl only exists in the training image, so this runs in
# that image rather than wherever generation happens:
#
#   CKPT=$ROOT/rl/checkpoints STEPS="70 80" NAME=rl_triton \
#     bash merge_rl_ckpt.sh        # -> $ROOT/models/rl_triton-step{70,80}
#
# Nothing is defaulted: an earlier copy of this script had one run's tree and
# steps written into it, so merging a new run meant hand-editing the script.
set -uo pipefail
export PATH=/usr/local/python3.11.14/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ] && source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1

ROOT=${ROOT:-/workspace/triton_rl}
VERL_DIR=${VERL_DIR:-/workspace/verl}
: "${CKPT:?CKPT is required: the checkpoint tree holding global_step_<N>/actor}"
: "${STEPS:?STEPS is required: the steps to merge, e.g. \"10 20\"}"
: "${NAME:?NAME is required: models are written to \$ROOT/models/<NAME>-step<N>}"

# Every step is checked before any merge starts, so a typo in STEPS does not
# surface an hour later, after the others have been written.
for step in $STEPS; do
  [ -d "$CKPT/global_step_${step}/actor" ] || {
    echo "no actor shards at $CKPT/global_step_${step}/actor" >&2; exit 2; }
done

cd "$VERL_DIR" || exit 1
for step in $STEPS; do
  OUT="$ROOT/models/${NAME}-step${step}"
  if [ -e "$OUT/config.json" ]; then
    echo "$OUT is already merged; leaving it"
    continue
  fi
  echo "=== merging step $step -> $OUT"
  python3 -m verl.model_merger merge --backend fsdp \
    --local_dir "$CKPT/global_step_${step}/actor" --target_dir "$OUT" || {
    echo "merge of step $step failed; $OUT is incomplete" >&2; exit 1; }
done
echo "MERGE DONE"
