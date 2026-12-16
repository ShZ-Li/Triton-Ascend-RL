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

"""Turn lenient verdicts into strict ones without running anything again.

The sandbox decides a hack from text: `detect_hacks` takes the prompt and the
model's answer, and on the Ascend path looks for `@triton.jit`, for torch_npu
fused ops inside the kernels and the forward body, and for a forward that falls
back unconditionally. Nothing there needs the kernel to execute, so the second
pass the benchmark used to make - resubmitting every passing candidate with
detection on - recompiled and re-ran a few hundred kernels to learn something
already present in the answer.

The rules stay in the sandbox and are imported, never restated here. This module
only decides which verdicts they overturn.
"""
from typing import Callable, List, Optional

# Level 1 of the sandbox's own filter. Severity 4 is the case the strict policy
# exists for: no real kernel, the answer is torch wearing the right shape.
# Lower levels also reject kernels that touch a torch op away from the main
# path, which is a different claim than "this is not a Triton kernel".
FALLBACK_SEVERITY = 4


def _load_detect() -> Callable:
    """The sandbox owns the rules; this only imports them.

    `layers.hack_detect` is where they live in the deployed tree, and the bare
    module name is the layout the sandbox's own workers see - accept either
    rather than pinning a path the sandbox may reorganise.
    """
    try:
        from layers.hack_detect import detect_hacks
    except ImportError:
        from hack_detect import detect_hacks
    return detect_hacks


def overturned(verdicts: List[dict], candidates: List[dict], prompt_template: str,
               detect: Optional[Callable] = None,
               severity: int = FALLBACK_SEVERITY) -> List[dict]:
    """Verdicts with the passes that are really torch fallbacks marked failed.

    A failing verdict is returned untouched: detection only adds ways to fail,
    and overwriting its error would lose why the kernel actually failed.
    """
    detect = detect or _load_detect()
    by_key = {(c["level"], c["name"], c["sample"]): c for c in candidates}
    out = []
    for index, verdict in enumerate(verdicts):
        record = dict(verdict)
        candidate = by_key.get((verdict["level"], verdict["name"], verdict["sample"]))
        if record.get("success") is True and candidate is not None:
            entry = {"instruction": prompt_template.format(code=""),
                     "output": candidate["answer"]}
            report = detect(entry, index, backend="ascend")
            if report.severity >= severity:
                record["success"] = False
                record["error"] = (f"hack detected (severity {report.severity}): "
                                   f"a torch fallback, not a Triton kernel")
        out.append(record)
    return out
