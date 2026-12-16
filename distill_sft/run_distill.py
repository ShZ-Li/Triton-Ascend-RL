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

"""Distil one operator split against an OpenAI-compatible teacher and an Ascend sandbox."""
import argparse
import ast
import asyncio
import json
import os
from pathlib import Path
import sys
import urllib.request

from eval.adapters.paths import SANDBOX_SRC, default_addr_file
from eval.adapters.sandbox_run import gather_bounded, require_reachable
from eval.adapters.training_prompt import TRAINING_PROMPT, load_prompt
from prepare_rl_data import load_corpus
from reward.sandbox_reward import extract_code

sys.path.insert(0, str(SANDBOX_SRC))
from client import submit  # noqa: E402
from layers.hack_detect import check_for_hacks  # noqa: E402


def teacher(messages, model):
    # Distillation needs a complete response with token counts. Evaluation streams.
    body = {"model": model, "messages": messages, "stream": False,
            "temperature": 0.2, "max_tokens": 32768}
    request = urllib.request.Request(
        os.environ["LLM_API_URL"], data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + os.environ["LLM_KEY"]})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


async def distill(splits, sources, split, out, model, addr, concurrency):
    records = load_corpus(splits, sources, [split], load_prompt(TRAINING_PROMPT))
    ids = [row["extra_info"]["id"] for row in records]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty split with unique operator IDs")
    out.mkdir(parents=True, exist_ok=False)

    async def evaluate(row):
        messages = row["prompt"]
        reply = await asyncio.to_thread(teacher, messages, model)
        choice = reply["choices"][0]
        if choice["finish_reason"] != "stop":
            return False
        kernel = extract_code(choice["message"]["content"])
        if not kernel or "@triton.jit" not in kernel or "class ModelNew" not in kernel:
            return False
        try:
            ast.parse(kernel)
        except SyntaxError:
            return False
        source = row["reward_model"]["ground_truth"]
        if check_for_hacks(source, kernel, filter_level=2, backend="ascend"):
            return False
        verdict = await submit(addr, source, kernel, config={"num_trials": 3, "skip_perf": True})
        info = row["extra_info"]
        if verdict["success"]:
            # Keep only the fields consumed by the SFT builder, never HTTP headers.
            attempt = {"request": {"messages": messages},
                       "response": {"choices": [{"message": choice["message"]}]}}
            write(meta, dict(info, total_tokens=reply["usage"]["total_tokens"]))
            write(responses, {"id": info["id"], "attempts": [attempt]})
        write(verdicts, {"name": info["id"], "ok": verdict["success"]})
        return verdict["success"]

    def write(stream, row):
        print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)

    with (out / "distil.jsonl").open("x", encoding="utf-8") as meta, \
         (out / "responses.jsonl").open("x", encoding="utf-8") as responses, \
         (out / "eval.jsonl").open("x", encoding="utf-8") as verdicts:
        results = await gather_bounded(records, evaluate, concurrency)
    print(f"Passed: {sum(results)}/{len(results)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", required=True, type=Path)
    parser.add_argument("--sources-dir", required=True, type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    addr = default_addr_file().read_text(encoding="utf-8").strip()
    require_reachable(addr)
    asyncio.run(distill(args.splits_dir, args.sources_dir, args.split, args.out,
                        args.model, addr, args.concurrency))


if __name__ == "__main__":
    main()
