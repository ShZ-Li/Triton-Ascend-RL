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

"""The prompt the model was trained against, read from the file that owns it.

`eval/training_prompt.md` is what the SFT and RL corpora were built from, and
what prepare_rl_data.py renders every training record with. A benchmark that
prompts differently from training measures something else, so both generation
paths - local weights through vLLM, and a chat-completions endpoint - resolve
the template here rather than keeping copies that can drift apart.
"""
from pathlib import Path

TRAINING_PROMPT = Path(__file__).resolve().parent.parent / "training_prompt.md"


def load_prompt(path) -> str:
    """Read the training prompt, refusing one that has nowhere to put the operator.

    `.format(code=...)` on a template without `{code}` silently yields a prompt
    that asks about nothing, and the benchmark then measures the model's response
    to an empty question rather than failing.
    """
    template = Path(path).read_text(encoding="utf-8")
    if "{code}" not in template:
        raise ValueError(f"{path} has no {{code}} placeholder; it is not the training prompt")
    return template
