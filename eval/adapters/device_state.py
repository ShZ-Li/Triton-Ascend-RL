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

"""What the sandbox said about the card a task ran on.

Both passes over the benchmark - screening references, judging candidates - can
fail for a reason that has nothing to do with the code they submitted: the card
still held the previous task's memory. The sandbox reports what its drain check
saw, and this is the one place that reads it, so screening and evaluation
cannot disagree about what a dirty card means.

A verdict without the reading is treated as clean. The field only exists in a
sandbox built after the drain check started reporting, and assuming dirty would
discard every verdict from an older server instead of behaving as before.
"""
from typing import Optional, Tuple

# Prefix on a failure that happened on a card that was still occupied. It is a
# prefix rather than a flag so the reason stays readable in a table, and so
# nothing downstream can quietly drop it while keeping the message.
DIRTY_PREFIX = "device_not_drained"


def device_state(result: dict) -> Tuple[bool, Optional[float]]:
    """(drained, free_fraction) for one sandbox result.

    `drained` is False only when the sandbox positively said so.
    """
    metadata = result.get("metadata") or {}
    fraction = metadata.get("device_free_fraction")
    return metadata.get("device_drained") is not False, fraction


def note_dirty(reason: str, result: dict) -> str:
    """Mark a failure that happened on a card that had not been vacated."""
    drained, fraction = device_state(result)
    if drained:
        return reason
    seen = "unknown" if fraction is None else f"{fraction:.4f}"
    return f"{DIRTY_PREFIX} (free={seen}): {reason}"
