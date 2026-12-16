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

"""Every configuration mistake that has cost us a 16-card run, as a test case.

Each of these took 20-45 minutes of queue + model load to discover, because verl
asserts them deep inside a worker rather than at config time. preflight.py checks
them in milliseconds; this file proves it catches the real ones.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preflight import Config, check, from_script  # noqa: E402

BASE = dict(
    train_batch_size=16, rollout_n=5, ppo_mini_batch_size=16,
    max_prompt_length=4096, max_response_length=12288,
    ppo_max_token_len_per_gpu=16384, n_gpus_per_node=8, nnodes=2,
    ulysses_sequence_parallel_size=1, parameter_sync_step=1,
)


def cfg(**over):
    return Config(**{**BASE, **over})


def test_mini_batch_indivisible():
    """ppo_mini_batch_size=8 x rollout_n=5 = 40, not divisible by dp=16."""
    failures = check(cfg(ppo_mini_batch_size=8))
    assert any("mini_batch_size" in f for f in failures), failures


def test_token_budget_too_small_would_assert():
    """seqlen_balancing asserts max_token_len >= prompt + response."""
    failures = check(cfg(ppo_max_token_len_per_gpu=12288))
    assert any("max_token_len" in f for f in failures), failures


def test_mini_batch_larger_than_train_batch():
    failures = check(cfg(ppo_mini_batch_size=32))
    assert any("ppo_mini_batch_size" in f and "train_batch_size" in f for f in failures), failures


def test_train_batch_not_divisible_by_sync_step():
    failures = check(cfg(train_batch_size=15, ppo_mini_batch_size=15, parameter_sync_step=2))
    assert any("parameter_sync_step" in f for f in failures), failures


def test_sequence_parallel_shrinks_dp():
    """With SP=2 the DP group halves to 8, so 16x5=80 still divides but 8x5=40 does too."""
    assert check(cfg(ulysses_sequence_parallel_size=2)) == []
    failures = check(cfg(ppo_mini_batch_size=8, ulysses_sequence_parallel_size=4))
    assert failures == [], f"40 % (16/4) == 0 should pass, got {failures}"


def test_entropy_oom_without_chunking():
    """32768-token budget with unchunked entropy is what OOM'd compute_log_prob."""
    failures = check(cfg(ppo_max_token_len_per_gpu=32768, entropy_chunking=False,
                         gpu_memory_utilization=0.6))
    assert any("memory" in f for f in failures), failures


def test_chunking_alone_does_not_rescue_the_old_budget():
    """Measured: chunked @32768 still peaks at 27.8 GiB, which vLLM's 36 GiB blocks."""
    failures = check(cfg(ppo_max_token_len_per_gpu=32768, entropy_chunking=True,
                         gpu_memory_utilization=0.6))
    assert any("memory" in f for f in failures), failures


def test_entropy_peak_matches_measurements():
    """Formula calibrated against a 910B3: 3x logits chunked, 6x unchunked."""
    for tokens, expected in ((16384, 13.91), (12288, 10.43), (8192, 6.96)):
        got = cfg(ppo_max_token_len_per_gpu=tokens).entropy_peak_gib
        assert abs(got - expected) < 0.02, f"{tokens}: predicted {got:.2f}, measured {expected}"
    plain = cfg(ppo_max_token_len_per_gpu=16384, entropy_chunking=False).entropy_peak_gib
    assert abs(plain - 27.82) < 0.02, plain


def test_the_config_we_are_about_to_submit_is_clean():
    """Read the launch script itself, not a copy of it that can drift."""
    c = from_script({})
    assert check(c) == [], check(c)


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
    print(f"\n{failures} failing")
    sys.exit(1 if failures else 0)
