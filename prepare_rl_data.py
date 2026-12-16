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

"""Turn the RL splits into verl's parquet format.

The reference PyTorch module travels in `reward_model.ground_truth`: the sandbox
needs it to build the reference model and compare outputs, and that is the only
field verl hands to the reward function alongside the generation.

Two inputs, neither of which ships with this example (see the README's dataset
section): a directory of `<split>.jsonl` index files, and the directory their
`path` fields resolve against. A split index is one JSON object per line with
`id`, `dataset` and `path`.

The corpus must include the rescaled splits. One run trained on `rl` alone,
which holds no large-shape operator at all, so RL never got a gradient on the
65536 grid ceiling that the rescaled operators were built to teach - and its
validation set, the head of the same file, could not see the violations grow.

    python3 prepare_rl_data.py --splits-dir <dir> --sources-dir <dir> \
        --out data/rl_triton
"""
import argparse
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROMPT = os.path.join(HERE, "eval", "training_prompt.md")
DEFAULT_SPLITS = ["rl", "rescaled_rl"]
# set1-0427 hardcodes device="cuda" in get_inputs(); the Ascend box has no CUDA and
# the harness moves inputs onto the device itself.
CUDA_ARG = re.compile(r",\s*device\s*=\s*[\"']cuda[^\"']*[\"']|\.cuda\(\)")


def parse_splits(value):
    return [s.strip() for s in value.split(",") if s.strip()]


def load_corpus(splits_dir, sources_dir, splits, template):
    """One verl record per operator, tagged with the split it came from."""
    records = []
    for split in splits:
        path = os.path.join(splits_dir, f"{split}.jsonl")
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            src = CUDA_ARG.sub("", open(os.path.join(sources_dir, row["path"]), encoding="utf-8").read())
            records.append({
                "data_source": "ascend_triton",
                "prompt": [{"role": "user", "content": template.format(code=src)}],
                "ability": "code",
                # The sandbox compares against this module, so it must be the
                # normalized source - the same text the model was asked to port.
                "reward_model": {"style": "rule", "ground_truth": src},
                "extra_info": {"id": row["id"], "dataset": row["dataset"], "split": split},
            })
    return records


def split_train_val(records, val_size, seed):
    """Hold out a validation set, split by operator rather than by record.

    Two things have to hold at once. Every source must contribute to val in the
    proportion it has in the corpus, or a regression on large shapes cannot show
    up there - taking the head of one file, what run R10 did, hides exactly
    that. And no operator may straddle the two sides: 736 of the 1962 rescaled
    operators are large-shape twins of an operator already in `rl`, so splitting
    by record would train on the small variant and validate on the big one.

    Operators are therefore grouped by id and stratified by the set of splits
    the group appears in. `val_size` is a floor - a group is never torn apart to
    hit it exactly.
    """
    groups = {}
    for record in records:
        groups.setdefault(record["extra_info"]["id"], []).append(record)

    by_kind = {}
    for group in groups.values():
        kind = tuple(sorted({r["extra_info"]["split"] for r in group}))
        by_kind.setdefault(kind, []).append(group)

    total = len(records)
    quotas, remainders = {}, []
    for kind, kind_groups in by_kind.items():
        exact = val_size * sum(len(g) for g in kind_groups) / total
        quotas[kind] = int(exact)
        remainders.append((exact - int(exact), kind))
    # Largest remainder, so the per-kind record quotas sum to val_size.
    for _, kind in sorted(remainders, reverse=True)[:val_size - sum(quotas.values())]:
        quotas[kind] += 1

    train, val = [], []
    for kind, kind_groups in by_kind.items():
        shuffled = sorted(kind_groups, key=lambda g: g[0]["extra_info"]["id"])
        random.Random(seed).shuffle(shuffled)
        taken = 0
        for group in shuffled:
            if taken < quotas[kind]:
                val.extend(group)
                taken += len(group)
            else:
                train.extend(group)
    for part in (train, val):
        for index, record in enumerate(part):
            record["extra_info"]["index"] = index
    return train, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", required=True,
                    help="directory holding <split>.jsonl index files")
    ap.add_argument("--sources-dir", required=True,
                    help="directory the index files' `path` fields resolve against")
    ap.add_argument("--split", type=parse_splits, default=DEFAULT_SPLITS,
                    help="comma-separated split names to read from --splits-dir")
    ap.add_argument("--out", default="data/rl_triton")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT,
                    help="the template the corpora were built from")
    # 64 was too coarse to select a checkpoint with: validating the same step-20
    # weights twice gave 0.6635 and 0.6448, a spread of 0.019.
    ap.add_argument("--val-size", type=int, default=256,
                    help="held out from the corpus, stratified by split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    records = load_corpus(args.splits_dir, args.sources_dir, args.split,
                          open(args.prompt, encoding="utf-8").read())
    train, val = split_train_val(records, args.val_size, args.seed)
    rescaled = sum(1 for r in records if r["extra_info"]["split"].startswith("rescaled"))
    print(f"{len(records)} operators, rescaled: {rescaled} rows "
          f"({rescaled / len(records):.1%})")

    import pandas as pd  # only the parquet write needs it

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    for name, part in (("train", train), ("test", val)):
        path = os.path.join(out_dir, f"{name}.parquet")
        pd.DataFrame(part).to_parquet(path)
        print(f"  {name}: {len(part)} rows -> {path} ({os.path.getsize(path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
