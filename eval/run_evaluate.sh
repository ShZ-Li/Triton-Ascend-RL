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

# Judge one model's candidates and score them, wherever the sandbox is reachable.
#
# Generation is the stage that needs NPUs and vLLM; this one only talks to the
# sandbox, so it needs no cards of its own. The tag names one run end to end:
# results/candidates_<tag>.jsonl in, results/verdicts_kb_<tag>.json and
# results/score_kb_<tag>.json out.
#
#   bash eval/run_evaluate.sh step80
#   STRICT=1 bash eval/run_evaluate.sh step80
#
# STRICT re-runs every passing candidate with hack detection on. It is off by
# default: detect_hacks reads entry["instruction"] and entry["output"] and
# nothing else, so the second pass recompiles a few hundred kernels for a
# verdict already present in the answer. Archived runs carry both because they
# predate that finding.
set -uo pipefail
export PATH=/usr/local/python3.11.14/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh || exit 1
fi
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Where candidates and verdicts live, so a deployment can keep results off the tree.
WORKDIR=${WORKDIR:-$HERE}
# One task per card, which is what the sandbox scheduler hands out. See README:
# a run at 16 had every task on card 0 and failed the problems moving 6-8 GiB.
CONCURRENCY=${CONCURRENCY:-8}
STRICT=${STRICT:-0}
DRY_RUN=${DRY_RUN:-0}

TAG=${1:-}
[ -n "$TAG" ] || { echo "usage: $0 <tag>   judges results/candidates_<tag>.jsonl" >&2; exit 2; }

cd "$WORKDIR" || exit 1
CAND="results/candidates_${TAG}.jsonl"
[ -f "$CAND" ] || { echo "$CAND not found; nothing to judge under that tag" >&2; exit 3; }

run() { echo "+ $*"; [ "$DRY_RUN" = 1 ] || "$@"; }

run python3 "$HERE/evaluate.py" --skip-perf --candidates "$CAND" --concurrency "$CONCURRENCY" \
  --hack-detect off --out "results/verdicts_kb_${TAG}.json"

if [ "$STRICT" = 1 ]; then
  run python3 "$HERE/evaluate.py" --skip-perf --candidates "$CAND" --concurrency "$CONCURRENCY" \
    --only-passed-in "results/verdicts_kb_${TAG}.json" \
    --out "results/verdicts_strict_${TAG}.json"
fi

run python3 "$HERE/score.py" --baseline results/baseline.json \
  --verdicts "results/verdicts_kb_${TAG}.json" \
  --out "results/score_kb_${TAG}.json"
echo "DONE $TAG"
