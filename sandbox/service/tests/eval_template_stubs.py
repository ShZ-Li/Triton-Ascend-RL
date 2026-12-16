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

"""Import eval_template on a machine without torch, and leave no trace.

eval_template is copied into the codespace and imports torch, numpy, triton and
its sibling device_backend at module scope. Tests of its pure helpers stub those
for the import only: left in sys.modules, the stubs became the torch every later
test imported, whose attributes are empty classes - test_precompile failed
collection on torch.cuda.is_available, and pytest.importorskip("torch") returned
the stub instead of skipping.
"""
import sys
import types
from pathlib import Path

TEMPLATES = Path(__file__).parent.parent / "layers" / "templates"
_STUBBED = ("torch", "numpy", "triton", "triton.language", "device_backend")


class _Anything(types.ModuleType):
    def __getattr__(self, item):
        return type(item, (), {})


def import_eval_template():
    """The eval_template module, imported against stubs that are then removed."""
    before = {name: sys.modules.get(name) for name in _STUBBED + ("eval_template",)}
    for name in _STUBBED:
        sys.modules[name] = _Anything(name)
    sys.modules["triton"].language = sys.modules["triton.language"]
    sys.modules["device_backend"].get_backend = lambda *a, **k: object()
    sys.path.insert(0, str(TEMPLATES))
    try:
        import eval_template
        return eval_template
    finally:
        sys.path.remove(str(TEMPLATES))
        for name, module in before.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
