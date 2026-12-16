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

"""Client side of the sandbox's ZMQ protocol.

The submit_task envelope is currently written out again in every caller - the
bench scripts, the tests, the RL reward function. This module is the copy the
server's own repository owns, so a new caller has somewhere to import from
rather than transcribing the format a fifth time.

    result = await submit(addr, torch_code, triton_code,
                          config={"num_trials": 1, "hack_detect": False})

`result` is the sandbox's `result` object: `success`, `error`, and on success
`speedup` / `torch_time_ms` / `triton_time_ms` at the top level.
"""
import asyncio
import json
from typing import Any, Dict, Optional

import zmq
import zmq.asyncio

DEFAULT_PORT = 20111


def build_submit_request(torch_code: str,
                         triton_code: str,
                         *,
                         torch_class: str = "Model",
                         triton_class: str = "ModelNew",
                         config: Optional[Dict[str, Any]] = None,
                         deadline_s: Optional[float] = None) -> Dict[str, Any]:
    """The request the server expects. `config` reaches eval unchanged, so it
    carries both the trial counts and any per-task hack policy.

    `deadline_s` is how long the caller will still want the answer. The server
    hands a card back rather than spend it on work whose client has gone, which
    is the only thing that keeps goodput from collapsing when the queue is
    deeper than the service rate. Omitted means the old unbounded wait."""
    if not torch_code or not triton_code:
        raise ValueError("torch_code and triton_code are both required")
    task_data = {
        "torch_code": torch_code,
        "triton_code": triton_code,
        "torch_class": torch_class,
        "triton_class": triton_class,
        "config": dict(config or {}),
    }
    if deadline_s is not None:
        task_data["deadline_s"] = deadline_s
    return {"type": "submit_task", "task_data": task_data}


async def submit(addr: str,
                 torch_code: str,
                 triton_code: str,
                 *,
                 timeout: float = 900.0,
                 context: Optional[zmq.asyncio.Context] = None,
                 **kwargs: Any) -> Dict[str, Any]:
    """Send one submission and await the sandbox's verdict.

    A DEALER socket per request keeps replies from being mixed up; the context
    is shared because one per request measures the client's own IO threads.
    """
    ctx = context or zmq.asyncio.Context.instance()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(addr)
    try:
        # The wait this client makes is the wait it declares; one number.
        kwargs.setdefault("deadline_s", timeout)
        request = build_submit_request(torch_code, triton_code, **kwargs)
        await sock.send(json.dumps(request).encode())
        raw = await asyncio.wait_for(sock.recv(), timeout=timeout)
        return json.loads(raw.decode()).get("result", {})
    finally:
        sock.close()
