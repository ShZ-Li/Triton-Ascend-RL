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

"""The submit_task envelope, pinned in one place.

The wire format is currently spelled out again in every caller - the bench
scripts, the tests, and the RL reward function. This module is the one the
sandbox itself owns; new callers use it instead of writing a fifth copy.
"""
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Stub the transport only where pyzmq is absent. Installed unconditionally, the
# stub stayed in sys.modules for the rest of the session and every later test
# that uses a real socket failed on a module with no Context in it.
try:
    import zmq  # noqa: F401
    import zmq.asyncio  # noqa: F401
except ImportError:
    for name in ("zmq", "zmq.asyncio"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["zmq"].DEALER = 5
    sys.modules["zmq"].LINGER = 17
    sys.modules["zmq"].asyncio = sys.modules["zmq.asyncio"]
    sys.modules["zmq.asyncio"].Context = object

from client import build_submit_request  # noqa: E402


def test_envelope_shape():
    req = build_submit_request("class Model: pass", "class ModelNew: pass")
    assert req["type"] == "submit_task"
    td = req["task_data"]
    assert td["torch_code"] == "class Model: pass"
    assert td["triton_code"] == "class ModelNew: pass"
    assert td["torch_class"] == "Model"
    assert td["triton_class"] == "ModelNew"


def test_config_is_passed_through():
    """Screening sends hack_detect False; the server resolves it per task."""
    req = build_submit_request("a", "b", config={"hack_detect": False, "num_trials": 1})
    assert req["task_data"]["config"] == {"hack_detect": False, "num_trials": 1}


def test_config_defaults_to_empty_not_missing():
    """eval.py reads task_data['config']; a missing key is a KeyError waiting."""
    assert build_submit_request("a", "b")["task_data"]["config"] == {}


def test_class_names_are_overridable():
    req = build_submit_request("a", "b", torch_class="Ref", triton_class="Cand")
    assert req["task_data"]["torch_class"] == "Ref"
    assert req["task_data"]["triton_class"] == "Cand"


def test_empty_code_is_refused():
    """An empty submission is a caller bug, not something to send and wait 300s on."""
    for bad in ("", None):
        try:
            build_submit_request(bad, "b")
        except ValueError:
            continue
        raise AssertionError(f"torch_code={bad!r} was accepted")


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {name}\n      {e}")
        except Exception as e:
            failures += 1
            print(f"ERROR {name}\n      {type(e).__name__}: {e}")
    print(f"\n{failures} failing")
    sys.exit(1 if failures else 0)


def test_no_deadline_by_default():
    """Callers that never set one keep the server's unbounded wait."""
    req = build_submit_request("class Model: pass", "class ModelNew: pass")
    assert "deadline_s" not in req["task_data"]


def test_the_deadline_travels_with_the_task():
    """The server cannot know a client left unless the client says when."""
    req = build_submit_request("class Model: pass", "class ModelNew: pass",
                               deadline_s=300.0)
    assert req["task_data"]["deadline_s"] == 300.0


def test_submit_sends_its_own_timeout_as_the_deadline():
    """One number: the wait the client makes and the wait it declares."""
    import asyncio
    import json

    import client as client_mod

    sent = {}

    class _Sock:
        def setsockopt(self, *a): pass
        def connect(self, *a): pass
        def close(self): pass
        async def send(self, raw): sent["req"] = json.loads(raw.decode())
        async def recv(self): return json.dumps({"result": {"success": True}}).encode()

    class _Ctx:
        def socket(self, *a): return _Sock()

    asyncio.run(client_mod.submit("tcp://x:1", "class Model: pass",
                                  "class ModelNew: pass",
                                  timeout=42.0, context=_Ctx()))
    assert sent["req"]["task_data"]["deadline_s"] == 42.0
