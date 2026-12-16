#!/usr/bin/env python3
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

"""Turn distillation runs into an Alpaca-style SFT file for MindSpeed-LLM.

Only operators that passed the Ascend sandbox are kept. The reasoning trace goes
into the answer wrapped in the template's thought words, so `--enable-thinking`
computes loss over it:

    <think>
    ...reasoning...
    </think>

    ```python
    ...kernel...
    ```

`--run` may be repeated to merge several runs into one file. The rescaled corpus
grew its operators out of the original one and kept their ids - 2445 collide -
so a sample is identified by `<run>:<id>`, not by id alone. The two are not
duplicates: the same operator at 12288 elements and at 50 million need different
kernels, and only the large one teaches the grid limit.

    python3 build_sft_dataset.py --run runs/sft_full --run runs/rescaled_sft_full \
                                 --max-tokens 16384 --out data/sft_ascend_triton.jsonl
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
THOUGHT_OPEN, THOUGHT_CLOSE = "<think>\n", "\n</think>\n\n"
# The worked example scaffolds the teacher model; the student is being trained to
# internalize it, and repeating ~1000 tokens across every sample is dead weight.
EXAMPLE_MARKER = "\nWorked example - this port passed the harness:"


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def samples_from_run(run, max_tokens=0, keep_example=False):
    """The SFT samples one run contributes, and a tally of what it dropped."""
    run = str(run)
    label = os.path.basename(os.path.normpath(run))
    passed = {r["name"] for r in read_jsonl(os.path.join(run, "eval.jsonl")) if r["ok"]}
    meta = {d["id"]: d for d in read_jsonl(os.path.join(run, "distil.jsonl"))}
    rows, dropped_long, dropped_untraced = [], 0, 0
    for entry in read_jsonl(os.path.join(run, "responses.jsonl")):
        oid = entry["id"]
        if oid not in passed or not entry["attempts"]:
            continue
        if max_tokens and meta[oid]["total_tokens"] > max_tokens:
            dropped_long += 1
            continue
        attempt = entry["attempts"][-1]
        message = attempt["response"]["choices"][0]["message"]
        reasoning = (message.get("reasoning_content") or "").strip()
        answer = (message.get("content") or "").strip()
        if not reasoning:
            dropped_untraced += 1
            continue
        instruction = attempt["request"]["messages"][0]["content"]
        if not keep_example and EXAMPLE_MARKER in instruction:
            instruction = instruction[:instruction.index(EXAMPLE_MARKER)].rstrip() + "\n"
        rows.append({
            "instruction": instruction,
            "input": "",
            "output": f"{THOUGHT_OPEN}{reasoning}{THOUGHT_CLOSE}{answer}",
            "id": f"{label}:{oid}",
            "dataset": meta[oid]["dataset"],
        })
    return rows, {"passed": len(passed), "kept": len(rows),
                  "dropped_long": dropped_long, "dropped_untraced": dropped_untraced}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, action="append",
                    help="run directory under runs/; repeat to merge several")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="drop samples whose distilled total exceeded this")
    ap.add_argument("--keep-example", action="store_true",
                    help="keep the worked example in the instruction")
    args = ap.parse_args()

    rows = []
    for run in args.run:
        path = run if os.path.isabs(run) else os.path.join(HERE, run)
        got, stats = samples_from_run(path, args.max_tokens, args.keep_example)
        rows.extend(got)
        print(f"{run}: {stats}")

    if not rows:
        raise SystemExit("No eligible samples. Check sandbox verdicts, token limits and teacher reasoning fields.")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("Duplicate training ID within a run")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    size = os.path.getsize(args.out) / 1024 / 1024
    print(f"Wrote {len(rows)} rows -> {args.out} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
