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

# Tokenize the distilled corpus into Megatron bin/idx for MindSpeed-LLM SFT.
# qwen3's template class is ReasoningTemplate, whose thought words are exactly the
# <think>\n ... \n</think>\n\n pair the dataset was built with, so --enable-thinking
# keeps the trace inside the loss.
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
# The launcher passes this; the default is the corpus it was written for.
mkdir -p "$ROOT/finetune_dataset"

python3 preprocess_data.py \
    --input "$ROOT/data/$CORPUS.jsonl" \
    --tokenizer-name-or-path "$ROOT/models/Qwen3-8B" \
    --output-prefix "$ROOT/finetune_dataset/$CORPUS" \
    --handler-name AlpacaStyleInstructionHandler \
    --tokenizer-type PretrainedFromHF \
    --prompt-type qwen3 \
    --enable-thinking true \
    --seq-length 16384 \
    --workers 16 \
    --log-interval 200
