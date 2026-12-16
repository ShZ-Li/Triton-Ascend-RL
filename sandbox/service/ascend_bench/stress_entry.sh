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

# Measure the ceiling, then offer more than it and watch goodput.
#
# Two overload runs, not one. Run R15 offered 400/min at a service whose
# ceiling is a fraction of that: every client timed out long before the server
# reached its task, so `shed` read 0 and the run said nothing about whether
# shedding works. A service can only shed usefully while it is still able to
# answer inside the client's patience, so the interesting band is just above
# the ceiling - hence 1.3x as well as 2.5x.
#
# Previously this script lived only on the cluster, hand-copied, owned by root
# and unversioned; run R15 cannot be reproduced from anything in git. It is
# here now so a stress run names the revision it measured.
#
# Not `set -euo`: the CANN set_env.sh scripts read CMAKE_PREFIX_PATH and
# ZSH_VERSION without defining them, so -u kills the job before it starts.
# run_sandbox_service.sh already settled on this shape; follow it.
set -xo pipefail

export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export PYTHONPATH=${PYTHONPATH:-}
export PATH=/usr/local/python3.11.14/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
for f in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
  [ -f "$f" ] && source "$f"
done
python3 -c 'import zmq' 2>/dev/null || pip install --quiet pyzmq -i https://pypi.tuna.tsinghua.edu.cn/simple

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The sandbox source ships with this example, two directories up from here.
SRC=${SRC:-$(cd "$HERE/../.." && pwd)/service}
# Triton compilation is small-file IO bound and crawls on the shared filesystem, so the tree
# is run from local disk - the same reason run_sandbox_service.sh copies it.
LOCAL=${LOCAL:-/data/stress_sbx}
DURATION=${DURATION:-600}
DEADLINE=${DEADLINE:-300}

# Serving a tree with no server in it would start and stress nothing.
if [ ! -f "$SRC/run_server.py" ]; then
  echo "FATAL: $SRC holds no run_server.py, so there is no sandbox to stress." >&2
  exit 1
fi

# One directory per run. The previous entry wrote a fixed stress_report.json,
# so run R14's numbers were overwritten by R15's and only one of the two
# survives.
RESULTS=${RESULTS:-${ROOT:-/workspace/triton_rl}/rl/logs/stress_$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$RESULTS"

set -e
mkdir -p "$LOCAL"
LOCAL=$(mktemp -d "$LOCAL/stress.XXXXXXXX")
cp -a "$SRC/." "$LOCAL/"
cd "$LOCAL"

# 1. The ceiling: closed loop, queue never grows, nothing is ever dropped.
python3 ascend_bench/throughput.py \
  --tasks 64 --concurrency 16 --devices 8 \
  --kernel gemm --port 15991 --codespace "$(mktemp -d "$LOCAL/cases.XXXXXXXX")" \
  2>&1 | tee "$RESULTS/throughput.log"

CEILING_PER_MIN=$(python3 - "$RESULTS/throughput.log" <<'PY'
import json
import sys

text = open(sys.argv[1]).read()
marker = "===THROUGHPUT_JSON==="
if marker not in text:
    raise SystemExit("throughput run produced no report; refusing to guess a rate")
report = json.loads(text.split(marker)[-1])
print(round(report["throughput_task_per_s"] * 60.0, 1))
PY
)
[ -n "$CEILING_PER_MIN" ] || exit 1
echo "measured ceiling: ${CEILING_PER_MIN}/min"

# 2. Overload, at two multiples of that ceiling.
for FACTOR in 1.3 2.5; do
  RATE=$(python3 -c "print(round($CEILING_PER_MIN * $FACTOR, 1))")
  echo "=== overload ${FACTOR}x ceiling: ${RATE}/min for ${DURATION}s ==="
  python3 ascend_bench/overload.py \
    --rate "$RATE" --duration "$DURATION" --deadline "$DEADLINE" \
    --devices 8 --max-queue 200 --port 15990 \
    --kernel gemm --codespace "$(mktemp -d "$LOCAL/cases.XXXXXXXX")" \
    --out "$RESULTS/overload_${FACTOR}x.json" \
    2>&1 | tee "$RESULTS/overload_${FACTOR}x.log"
done

echo "=== results in $RESULTS ==="
ls -la "$RESULTS"
