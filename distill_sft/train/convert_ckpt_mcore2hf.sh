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

# mcore -> HF for one specific iteration. convert_ckpt_v2 has no --iter flag, so the
# checkpoint's latest pointer is redirected and restored around the conversion.
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
CKPT="$ROOT/checkpoints/$CORPUS"
ITER=${ITER:?Set ITER to a saved training step}
POINTER="$CKPT/latest_checkpointed_iteration.txt"

ORIG=$(cat "$POINTER")
trap 'echo "$ORIG" > "$POINTER"' EXIT
echo "$ITER" > "$POINTER"

python3 convert_ckpt_v2.py \
    --load-model-type mg --save-model-type hf \
    --load-dir "$CKPT" \
    --save-dir "$ROOT/models/${CORPUS}-iter${ITER}" \
    --hf-cfg-dir "$ROOT/models/Qwen3-8B" \
    --model-type-hf qwen3
du -sh "$ROOT/models/${CORPUS}-iter${ITER}"
