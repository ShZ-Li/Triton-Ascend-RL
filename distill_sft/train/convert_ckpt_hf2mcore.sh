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

source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
# Shard count must match the training TP; the launcher passes it in.
python3 convert_ckpt_v2.py --load-model-type hf --save-model-type mg \
    --target-tensor-parallel-size "$TP" --target-pipeline-parallel-size 1 \
    --load-dir "$ROOT/models/Qwen3-8B" \
    --save-dir "$ROOT/models/Qwen3-8B-mcore-tp${TP}" --model-type-hf qwen3
