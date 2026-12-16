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

"""Load a KernelBench problem and shape it for the sandbox.

A problem is a module holding `Model(nn.Module)`, `get_inputs()` and
`get_init_inputs()` - the same shape the distillation corpus uses, which is why
the sandbox evaluates these without a second evaluation engine.

Screening submits the reference against a copy of itself to find out whether the
operators run on the NPU at all. The copy must be a complete module under the
name the sandbox looks for, so every reference to the old class name is renamed,
not just the class statement: `super(Model, self).__init__()` in a module with no
`Model` left raises NameError, which would be recorded as an unsupported
operator.
"""
import dataclasses
import re
from pathlib import Path
from typing import Union

REFERENCE_CLASS = "Model"
CANDIDATE_CLASS = "ModelNew"

# \b before and after: ModelNew already contains Model but has no word boundary
# after it, so converting an already-converted module is a no-op.
_REFERENCE_NAME = re.compile(rf"\b{REFERENCE_CLASS}\b")


@dataclasses.dataclass(frozen=True)
class Problem:
    level: str
    name: str
    path: Path
    reference_source: str
    candidate_source: str


def to_candidate_source(source: str) -> str:
    """Rewrite a problem module so its model class is named CANDIDATE_CLASS."""
    if not re.search(rf"class\s+{REFERENCE_CLASS}\b", source):
        if re.search(rf"class\s+{CANDIDATE_CLASS}\b", source):
            return source
        raise ValueError(f"no `class {REFERENCE_CLASS}` in the module")
    return _REFERENCE_NAME.sub(CANDIDATE_CLASS, source)


def load_problem(path: Union[str, Path]) -> Problem:
    """Read one problem file. Raises if it is not shaped like a KernelBench task."""
    path = Path(path)
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        # A sweep reads hundreds of files; the raw error names only a byte
        # offset, which leaves the caller grepping the directory by hand.
        raise ValueError(f"{path} is not valid UTF-8: {exc}") from exc
    for required in ("get_inputs", "get_init_inputs"):
        if f"def {required}" not in source:
            raise ValueError(f"{path.name} has no {required}()")
    return Problem(
        level=path.parent.name,
        name=path.stem,
        path=path,
        reference_source=source,
        candidate_source=to_candidate_source(source),
    )


def iter_problems(root: Union[str, Path], levels=("level1", "level2")):
    """Every problem in the given levels, in sorted order."""
    root = Path(root)
    for level in levels:
        for path in sorted((root / level).glob("*.py")):
            yield load_problem(path)
