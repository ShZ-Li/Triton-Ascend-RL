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

import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_distill_from_operator_to_filtered_training_data(tmp_path, monkeypatch):
    from distill_sft import run_distill as d
    from distill_sft.build_sft_dataset import samples_from_run

    (tmp_path / "op.py").write_text("class Model: pass")
    rows = [{"id": str(i), "dataset": "toy", "path": "op.py"} for i in range(2)]
    (tmp_path / "sft.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def teacher(messages, model):
        assert "class Model" in messages[0]["content"] and model == "test"
        message = {"content": "```python\n@triton.jit\ndef op(): pass\nclass ModelNew: pass\n```",
                   "reasoning_content": "trace"}
        return {"choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"total_tokens": 500}}

    async def judge(addr, src, kernel, **kwargs):
        assert src == "class Model: pass" and "@triton.jit" in kernel
        return {"success": next(verdicts)}

    verdicts = iter([True, False])
    monkeypatch.setattr(d, "teacher", teacher)
    monkeypatch.setattr(d, "submit", judge)
    out = tmp_path / "run"
    asyncio.run(d.distill(tmp_path, tmp_path, "sft", out, "test", "local", 1))
    samples, stats = samples_from_run(out)
    assert stats["kept"] == 1 and samples[0]["id"] == "run:0"
    assert "trace" in samples[0]["output"]
    with pytest.raises(FileExistsError):
        asyncio.run(d.distill(tmp_path, tmp_path, "sft", out, "test", "local", 1))


@pytest.mark.parametrize("script", ["convert_ckpt_hf2mcore", "convert_ckpt_mcore2hf",
                                     "preprocess_sft", "tune_qwen3_8b_16card"])
def test_sft_preserves_framework_failure_and_checkpoint(tmp_path, script):
    pointer = tmp_path / "checkpoints/toy/latest_checkpointed_iteration.txt"
    pointer.parent.mkdir(parents=True)
    pointer.write_text("7\n")
    for name in ("python3", "torchrun"):
        stub = tmp_path / name
        stub.write_text("#!/bin/sh\nexit 15\n")
        stub.chmod(0o755)
    env = dict(os.environ, ROOT=str(tmp_path), CODE_DIR=str(tmp_path), CORPUS="toy",
               ITER="5", PATH=f"{tmp_path}:{os.environ['PATH']}")
    result = subprocess.run(["bash", ROOT / "distill_sft/train" / f"{script}.sh"], env=env)
    assert result.returncode == 15
    assert pointer.read_text() == "7\n"


def test_teacher_request_does_not_log_secrets(monkeypatch):
    import io
    from distill_sft import run_distill as d

    monkeypatch.setenv("LLM_API_URL", "https://example.invalid/teacher")
    monkeypatch.setenv("LLM_KEY", "test-only")
    def endpoint(request, timeout):
        assert request.full_url == "https://example.invalid/teacher"
        assert request.get_header("Authorization") == "Bearer test-only"
        assert b"test-only" not in request.data
        assert json.loads(request.data)["model"] == "toy"
        return io.BytesIO(b'{"choices": []}')
    monkeypatch.setattr(d.urllib.request, "urlopen", endpoint)
    assert d.teacher([], "toy") == {"choices": []}
