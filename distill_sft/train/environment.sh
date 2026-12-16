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

# Shared by the four MindSpeed-LLM stages. Use the runtime mounted by the caller.
set -eo pipefail
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
set -u
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_CONNECT_TIMEOUT=1800
ROOT=${ROOT:?Set ROOT to the absolute shared working directory}
[[ "$ROOT" = /* ]] || { echo "ROOT must be absolute" >&2; exit 2; }
CORPUS=${CORPUS:-sft_ascend_triton_v2}
TP=${TP:-4}
cd "${CODE_DIR:-/workspace/MindSpeed-LLM}"
