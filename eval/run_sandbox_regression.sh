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

# Re-judge a fixed set of kernels against one sandbox revision, and report.
#
# The kernels (sftv2 lr1e-5's answers to the 198 screened problems), the
# problems and the policy stay still, so whatever moves between runs is the
# sandbox. The job starts its own sandbox from SRC and talks to it on its own
# address, so no other load is in the numbers. Every candidate is sent at once:
# throughput is measured with the queue as deep as the set, and the client waits
# TIMEOUT for an answer so that a slow tail is not recorded as failed kernels.
# Kernels are judged without timing: the run compares verdicts, and timing a
# correct kernel runs it six more times.
#
#   bash run_sandbox_regression.sh
#   REFERENCE=results/sandbox_regression/reference_sftv2_lr1e5.json \
#     bash run_sandbox_regression.sh
set -uo pipefail

export PATH=/usr/local/python3.11.14/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Where candidates and verdicts live, so a deployment can keep results off the tree.
WORKDIR=${WORKDIR:-$HERE}
EXAMPLE="$(cd "$HERE/.." && pwd)"
SRC=${SRC:-$EXAMPLE/sandbox/service}
SERVICE=${SERVICE:-$EXAMPLE/sandbox/run_sandbox_service.sh}
REWARD_SRC=${REWARD_SRC:-$EXAMPLE/reward}
PORT=${PORT:-20211}
# No default: a regression is only meaningful against a named, frozen kernel set.
CANDIDATES=${CANDIDATES:?CANDIDATES is required: the frozen candidates file to re-judge}
REFERENCE=${REFERENCE:-}
TIMEOUT=${TIMEOUT:-3600}
OUT=${OUT:-results/sandbox_regression/$(date -u +%Y%m%dT%H%M%SZ)}
DRY_RUN=${DRY_RUN:-0}

cd "$WORKDIR" || exit 1
[ -f "$CANDIDATES" ] || { echo "$CANDIDATES not found; nothing to judge" >&2; exit 3; }
N=$(grep -c . "$CANDIDATES")
mkdir -p "$OUT"
ADDR_FILE="$(cd "$OUT" && pwd)/sandbox_addr.txt"

run() { echo "+ $*"; [ "$DRY_RUN" = 1 ] || "$@" || exit $?; }

echo "+ SRC=$SRC PORT=$PORT ADDR_FILE=$ADDR_FILE LOCAL=/tmp/sandbox_regression bash $SERVICE &"
if [ "$DRY_RUN" != 1 ]; then
  SRC=$SRC PORT=$PORT ADDR_FILE=$ADDR_FILE LOCAL=/tmp/sandbox_regression \
    bash "$SERVICE" > "$OUT/sandbox.log" 2>&1 &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null' EXIT
  # The service publishes after binding.
  for _ in $(seq 1 90); do
    [ -s "$ADDR_FILE" ] && break
    kill -0 $SERVER 2>/dev/null || { echo "sandbox exited during startup; see $OUT/sandbox.log" >&2; exit 4; }
    sleep 10
  done
  [ -s "$ADDR_FILE" ] || { echo "sandbox startup timed out" >&2; exit 4; }
fi
ADDR=$( [ "$DRY_RUN" = 1 ] && echo "tcp://dry:$PORT" || cat "$ADDR_FILE")

run python3 "$HERE/evaluate.py" --candidates "$CANDIDATES" --addr "$ADDR" \
  --sandbox-src "$SRC" --reward-src "$REWARD_SRC" --hack-detect off \
  --skip-perf --concurrency "$N" --timeout "$TIMEOUT" --out "$OUT/verdicts.json"
run python3 "$HERE/score.py" --baseline results/baseline.json \
  --verdicts "$OUT/verdicts.json" --out "$OUT/score.json"
run python3 "$HERE/regress_sandbox.py" --verdicts "$OUT/verdicts.json" \
  ${REFERENCE:+--reference "$REFERENCE"} --out "$OUT/report.json"
echo "DONE $OUT"
