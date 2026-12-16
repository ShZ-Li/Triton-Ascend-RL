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

# Generate KernelBench candidates for one model.
#
# generate.py needs vLLM, which the sandbox image does not carry, so this runs in
# the same image as the RL trainer (see ../verl.Dockerfile).
#
#   MODEL=/path/to/hf_checkpoint OUT=results/candidates_step80.jsonl \
#     bash eval/run_generate.sh
#
# MODEL and OUT are required and OUT must not exist: a candidates file is the
# only record of what a model wrote, and defaulting or overwriting the name is
# how one model's benchmark run replaces another's.
set -uo pipefail
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Where candidates are written, so a deployment can keep results off the tree.
WORKDIR=${WORKDIR:-$HERE}
TP=${TP:-4}
# The prompt the corpora were built from. A benchmark that prompts differently
# from training measures a different model, so the job names the template it
# reads rather than leaving it to a default nobody sees.
PROMPT=${PROMPT:-$HERE/training_prompt.md}
DRY_RUN=${DRY_RUN:-0}

[ -n "${MODEL:-}" ] || { echo "MODEL is required: the HF directory to generate from" >&2; exit 2; }
[ -n "${OUT:-}" ]   || { echo "OUT is required: results/candidates_<tag>.jsonl" >&2; exit 2; }

cd "$WORKDIR" || exit 1
if [ -e "$OUT" ]; then
  echo "$OUT already exists; name this run something else rather than replacing it" >&2
  exit 3
fi

CMD=(python3 "$HERE/generate.py" --model "$MODEL" --out "$OUT" --prompt "$PROMPT" \
     --tensor-parallel "$TP" --samples 1)
echo "+ ${CMD[*]}"
[ "$DRY_RUN" = 1 ] && exit 0
"${CMD[@]}"
