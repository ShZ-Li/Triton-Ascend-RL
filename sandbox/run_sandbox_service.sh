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

# Run the Triton bench sandbox as a standalone service for RL reward scoring.
#
# The code is copied from the shared filesystem onto overlay before starting: Triton compilation is
# small-file IO bound and crawls on a network filesystem. Measured on this image,
# identical on an interactive node and in a batch job - 400 x 4 KiB create: overlay 0.03s,
# NFS 2.18s, a shared network filesystem 12.3s; one cold Triton compile: 26.6s on overlay against
# 54.7s on the shared filesystem. Nothing here is authored in place, so losing the copy when
# the pod dies costs nothing.
#
# The pod's address is written to a file on the shared filesystem so the RL job can find it without
# any service discovery: pods get dynamic IPs and there is no DNS name for a BATCH job.
set -xo pipefail

export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export PYTHONPATH=${PYTHONPATH:-}
export PATH=/usr/local/python3.11.14/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
for env_script in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
  [ -f "$env_script" ] && source "$env_script"
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ROOT=${ROOT:-/workspace/triton_rl}
# The sandbox source ships with this example. Point SRC elsewhere only to serve a
# tree that is not this clone.
SRC=${SRC:-$HERE/service}
# Overlay, not /data/<name>: on this image /data is overlay but /data/user is a
# shared-filesystem bind, so two paths one character apart have opposite lifetimes. That
# ambiguity is how four copies of the sandbox accumulated. /tmp is unambiguous
# and sits beside the codespace, which is already there.
LOCAL=${LOCAL:-/tmp}
PORT=${PORT:-20111}
ADDR_FILE=${ADDR_FILE:-$ROOT/rl/sandbox_addr.txt}
DRY_RUN=${DRY_RUN:-0}

# Serving a tree with no server in it would start, publish an address and then
# score every rollout as a transport failure. Fail here instead.
if [ ! -f "$SRC/run_server.py" ]; then
  echo "FATAL: $SRC holds no run_server.py, so there is no sandbox to serve." >&2
  echo "Set SRC to the sandbox source tree (this example ships one at $HERE/service)." >&2
  exit 1
fi
echo "sandbox source: $SRC"

# Which revision is serving is reported by the server itself, which owns that
# question (layers/server_args.py, logged by zmq_server). This script must not
# carry a second copy of the rule: the copy it used to carry demanded a marker
# written by a deployment script outside this example, so a clone could not
# start the sandbox at all.

if [ "$DRY_RUN" = 1 ]; then
  echo "+ exec python3 $SRC/run_server.py --backend ascend --devices 0 1 2 3 4 5 6 7" \
       "--port $PORT --codespace $LOCAL/sandbox.XXXXXXXX/codespace --max-queue 200" \
       "--addr-file $ADDR_FILE --advertise-host <this pod's IP>"
  exit 0
fi

set -e
mkdir -p "$(dirname "$ADDR_FILE")"
# Drop the previous pod's pointer before the slow setup below. run_grpo_triton.sh
# stops waiting the moment this file exists, so a stale address quietly sends a
# 14-hour run at a sandbox that is gone - and every rollout then scores the same
# transport-failure value. The address is republished once this pod is ready.
rm -f "$ADDR_FILE"

# The base image ships without pyzmq; a development node tends to have it only
# because someone installed it by hand. Install it before the server needs it.
python3 -c "import zmq" 2>/dev/null || \
  pip install --quiet pyzmq -i https://pypi.tuna.tsinghua.edu.cn/simple
python3 -c "import zmq; print('pyzmq', zmq.__version__)"

mkdir -p "$LOCAL"
LOCAL=$(mktemp -d "$LOCAL/sandbox.XXXXXXXX")
cp -a "$SRC/." "$LOCAL/"


# The address is published by the server, once it has bound - see
# publish_address in layers/zmq_server.py. Doing it here meant publishing it
# before the warm pool was up, and a trainer stops waiting the moment the file
# appears: it then dialled a port nothing was listening on and scored every
# rollout a transport failure. Only the server knows when the address is true.
IP=$(hostname -I 2>/dev/null | awk '{print $1}')

cd "$LOCAL"
# num_trials is dropped to 1 by the reward function per request; perf trials stay low
# because correctness is what the reward is built on.
# The warm pool sizes itself by the cards it serves. --warm-workers 8 was passed
# here for weeks and never reached the server, which logged a pool of size 0.
# exec, so the server is the process this script's caller signals. Run as a
# child of bash it never receives the pod's SIGTERM, keeps its worker pool and
# holds all eight cards; a second service started next to such a leftover makes
# every evaluation fail with a null CANN context seconds after it starts.
exec python3 run_server.py --backend ascend --devices 0 1 2 3 4 5 6 7 \
    --port "$PORT" --codespace "$LOCAL/codespace" --max-queue 200 \
    --addr-file "$ADDR_FILE" --advertise-host "$IP"
