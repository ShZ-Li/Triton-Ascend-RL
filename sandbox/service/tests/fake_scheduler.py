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

"""A TaskScheduler with the hardware stubbed out.

Scheduler bookkeeping - admission, handing out cards, taking them back, task
state - is the same whatever the card is, so a test of it must not need one.
"""
from layers.templates.device_backend import DeviceInfo, DeviceType


class _Backend:
    name = "fake"

    def validate_device(self, device_id):
        return DeviceInfo(device_id=device_id, device_type=DeviceType.NPU,
                          name="FakeNPU", memory_gb=60.96,
                          canonical_id=f"NPU_{device_id}")

    def extract_device_id(self, canonical_id):
        return canonical_id.split("_", 1)[1]

    def warmup_shared_artifacts(self):
        pass


class _Pool:
    max_workers = 1
    gpu_arch = "fake"

    def get_status(self):
        return {}


def make_scheduler(monkeypatch, device_ids=("0", "1")):
    """A real TaskScheduler over fake cards; the fakes last as long as the test."""
    import layers.sched as sched_module

    monkeypatch.setattr(sched_module, "get_backend", lambda *a, **k: _Backend())
    monkeypatch.setattr(sched_module, "CPUCCPool", lambda *a, **k: _Pool())
    return sched_module.TaskScheduler(device_ids=list(device_ids))
