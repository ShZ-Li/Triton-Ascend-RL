#!/bin/bash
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

# Full-parameter SFT of Qwen3-8B on the distilled Ascend Triton corpus, 2 nodes x 8.
#
# TP=4 rather than 2: the OOM on 8 cards was not average footprint (rank 0 sat at
# 35 GB, matching the estimate) but the spread across ranks - with
# --no-pad-to-seq-lengths each rank gets a different real sequence length, and the
# ranks that drew ~16K samples hit 55.6 GB. TP=4 halves both activations and the
# loss-head logits, and 16 cards halve the optimizer shard on top of that.
#
# PyTorchJob injects MASTER_ADDR / MASTER_PORT / WORLD_SIZE / RANK; torchrun needs
# node_rank, which is RANK at the pod level.
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
CKPT_LOAD_DIR="$ROOT/models/Qwen3-8B-mcore-tp${TP}"
CKPT_SAVE_DIR="$ROOT/checkpoints/$CORPUS"
DATA_PATH="$ROOT/finetune_dataset/$CORPUS"
TOKENIZER_PATH="$ROOT/models/Qwen3-8B"

NPUS_PER_NODE=8
NNODES=${WORLD_SIZE:-2}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}
PP=1
MBS=${MBS:-1}
GBS=${GBS:-32}
SEQ_LEN=${SEQ_LEN:-16384}

mkdir -p "$CKPT_SAVE_DIR" "$ROOT/logs"

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE
    --nnodes $NNODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
"

# Qwen3-8B: 36 layers, hidden 4096, 32 heads with 8 KV groups, ffn 12288.
# qk-layernorm plus the qwen3 layer spec build the per-head Q/K norms that the
# converted checkpoint carries; --qk-layernorm alone is inert under the default spec.
GPT_ARGS="
    --use-mcore-models
    --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec
    --tensor-model-parallel-size ${TP}
    --pipeline-model-parallel-size ${PP}
    --num-layers 36
    --hidden-size 4096
    --num-attention-heads 32
    --ffn-hidden-size 12288
    --group-query-attention
    --num-query-groups 8
    --kv-channels 128
    --qk-layernorm
    --untie-embeddings-and-output-weights
    --sequence-parallel
    --use-distributed-optimizer
    --use-flash-attn
    --use-rotary-position-embeddings
    --max-position-embeddings 40960
    --seq-length ${SEQ_LEN}
    --make-vocab-size-divisible-by 1
    --padded-vocab-size 151936
    --rotary-base 1000000
    --micro-batch-size ${MBS}
    --global-batch-size ${GBS}
    --disable-bias-linear
    --train-iters ${TRAIN_ITERS:-500}
    --swiglu
    --tokenizer-type PretrainedFromHF
    --tokenizer-name-or-path ${TOKENIZER_PATH}
    --normalization RMSNorm
    --position-embedding-type rope
    --norm-epsilon 1e-6
    --hidden-dropout 0
    --attention-dropout 0
    --no-gradient-accumulation-fusion
    --attention-softmax-in-fp32
    --exit-on-missing-checkpoint
    --no-masked-softmax-fusion
    --min-lr 1.0e-6
    --lr 1.0e-5
    --lr-decay-style cosine
    --lr-warmup-fraction 0.03
    --weight-decay 1e-1
    --clip-grad 1.0
    --adam-beta1 0.9
    --adam-beta2 0.95
    --initial-loss-scale 4096
    --no-load-optim
    --no-load-rng
    --seed 42
    --bf16
"

MEMORY_ARGS="
    --recompute-activation-function
    --recompute-norm
"

DATA_ARGS="
    --data-path $DATA_PATH
    --split 100,0,0
"

OUTPUT_ARGS="
    --log-interval 1
    --save-interval ${SAVE_INTERVAL:-100}
    --eval-interval 1000
    --eval-iters 0
"

TUNE_ARGS="
    --finetune
    --stage sft
    --is-instruction-dataset
    --prompt-type qwen3
    --no-pad-to-seq-lengths
"

echo "node_rank=$NODE_RANK nnodes=$NNODES master=$MASTER_ADDR:$MASTER_PORT tp=$TP"
torchrun $DISTRIBUTED_ARGS posttrain_gpt.py \
    $GPT_ARGS $MEMORY_ARGS $DATA_ARGS $OUTPUT_ARGS $TUNE_ARGS \
    --distributed-backend nccl \
    --load ${CKPT_LOAD_DIR} \
    --save ${CKPT_SAVE_DIR} \
    --transformer-impl local \
    2>&1 | tee "$ROOT/logs/tune_qwen3_8b_rank${NODE_RANK}.log"
