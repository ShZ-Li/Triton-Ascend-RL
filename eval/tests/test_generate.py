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

"""Rendering the training prompt for a benchmark problem."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.training_prompt import load_prompt  # noqa: E402
from generate import DECODING, MAX_TOKENS, build_prompts  # noqa: E402


class _Problem:
    def __init__(self, source):
        self.reference_source = source


class _Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "<|user|>" + messages[0]["content"] + "<|assistant|>"


def _write(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False)
    f.write(text)
    f.close()
    return f.name


def test_the_operator_lands_in_the_prompt():
    template = load_prompt(_write("Port this:\n```python\n{code}\n```\n"))
    prompts = build_prompts([_Problem("class Model(nn.Module): pass")],
                            template, _Tokenizer())
    assert "class Model(nn.Module): pass" in prompts[0]


def test_the_chat_template_wraps_it():
    template = load_prompt(_write("{code}"))
    prompt = build_prompts([_Problem("x")], template, _Tokenizer())[0]
    assert prompt.startswith("<|user|>") and prompt.endswith("<|assistant|>")


def test_one_prompt_per_problem():
    template = load_prompt(_write("{code}"))
    prompts = build_prompts([_Problem("a"), _Problem("b"), _Problem("c")],
                            template, _Tokenizer())
    assert len(prompts) == 3
    assert [p for p in prompts if "b" in p]


def test_decoding_matches_what_the_distillation_settled_on():
    """Qwen3's recommended sampling, plus a 1.05 penalty.
    Anything else reopens the unterminated </think> that motivated it."""
    assert DECODING["temperature"] == 0.6
    assert DECODING["top_p"] == 0.95
    assert DECODING["top_k"] == 20
    assert DECODING["repetition_penalty"] == 1.05


def test_the_kv_cache_is_not_sized_for_a_training_job():
    """0.5 came from RL rollouts, where the trainer's weights share the card.

    Generation here owns the device, and the engine's throughput is bounded by
    how many sequences fit in the KV cache, not by compute: the same engine ran
    at 49 tok/s with 4 prompts in flight and 744 tok/s with 198. Leaving half
    the card unused costs concurrency for no reason.
    """
    import generate
    assert generate.GPU_MEMORY_UTILIZATION >= 0.8, (
        "sized for a card shared with a trainer, not for a generation run")


def test_the_token_budget_leaves_room_for_the_trace():
    """Below 4096 the reasoning trace is cut off and the model looks mute."""
    assert MAX_TOKENS >= 8192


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
