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

"""The RL corpus defects that cost two runs, as test cases.

One run trained on `rl.jsonl` alone. That file holds no rescaled
operator - `prepare_rl_data.py` could not even address `rescaled_rl.jsonl`,
because `--split` was an enum of {rl, sft, heldout}. So the 1962 large-shape
operators built for RL never entered it, and grid-limit violations on
KernelBench went 8 -> 26 between step 20 and step 40 while the model lost 23
solved problems.

The validation set had the same origin: `records[:64]`, the head of the same
file. Validating the step-20 checkpoint twice gave 0.6635 (R10) and 0.6448
(R11) - 0.019 apart on identical weights, which is too coarse to select a
checkpoint with.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_rl_data import (  # noqa: E402
    DEFAULT_SPLITS, load_corpus, parse_splits, split_train_val,
)

TEMPLATE = "port this:\n```python\n{code}\n```"


def make_corpus(tmp_path, sizes, shared=0):
    """A throwaway corpus: {split: n} operators, indexed and on disk.

    `shared` operators of every non-`rl` split reuse an id from `rl`, the way a
    rescaled twin shares its id with the small-shape original.
    """
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True)
    sources_dir = tmp_path / "sources"
    sources_dir.mkdir()
    for split, n in sizes.items():
        rows = []
        for i in range(n):
            path = f"{split}/op{i:04d}.py"
            src = sources_dir / path
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_text(f"# {split} {i}\nx = torch.randn(8, device='cuda')\n")
            reused = split != "rl" and i < shared
            rows.append({"id": f"rl-{i:04d}" if reused else f"{split}-{i:04d}",
                         "dataset": "1to3ops", "path": path})
        (splits_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))
    return str(splits_dir), str(sources_dir)


def test_default_corpus_includes_the_rescaled_operators():
    """The defect: rescaled_rl.jsonl was not addressable at all."""
    assert "rescaled_rl" in DEFAULT_SPLITS, DEFAULT_SPLITS
    assert "rl" in DEFAULT_SPLITS, DEFAULT_SPLITS


def test_parse_splits_accepts_a_comma_separated_list():
    assert parse_splits("rl,rescaled_rl") == ["rl", "rescaled_rl"]
    assert parse_splits(" rl , rescaled_rl ") == ["rl", "rescaled_rl"]


def test_every_record_carries_the_split_it_came_from(tmp_path):
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 6, "rescaled_rl": 4})
    records = load_corpus(splits_dir, sources_dir, ["rl", "rescaled_rl"], TEMPLATE)
    assert len(records) == 10
    seen = {r["extra_info"]["split"] for r in records}
    assert seen == {"rl", "rescaled_rl"}


def test_the_cuda_device_argument_is_stripped(tmp_path):
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 1})
    records = load_corpus(splits_dir, sources_dir, ["rl"], TEMPLATE)
    assert "cuda" not in records[0]["reward_model"]["ground_truth"]
    assert "cuda" not in records[0]["prompt"][0]["content"]


def test_validation_is_stratified_across_sources(tmp_path):
    """That run validated on the head of one file, so large shapes never
    appeared in val and the regression that grew there could not show up."""
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 200, "rescaled_rl": 100})
    records = load_corpus(splits_dir, sources_dir, ["rl", "rescaled_rl"], TEMPLATE)
    train, val = split_train_val(records, val_size=30, seed=0)
    by_source = {}
    for r in val:
        by_source[r["extra_info"]["split"]] = by_source.get(r["extra_info"]["split"], 0) + 1
    assert by_source == {"rl": 20, "rescaled_rl": 10}, by_source


def test_train_and_validation_are_disjoint(tmp_path):
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 60, "rescaled_rl": 40})
    records = load_corpus(splits_dir, sources_dir, ["rl", "rescaled_rl"], TEMPLATE)
    train, val = split_train_val(records, val_size=20, seed=0)
    assert len(train) == 80 and len(val) == 20
    assert not {r["extra_info"]["id"] for r in train} & {r["extra_info"]["id"] for r in val}


def test_the_same_seed_gives_the_same_split(tmp_path):
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 60, "rescaled_rl": 40})
    records = load_corpus(splits_dir, sources_dir, ["rl", "rescaled_rl"], TEMPLATE)
    first = [r["extra_info"]["id"] for r in split_train_val(records, 20, seed=0)[1]]
    second = [r["extra_info"]["id"] for r in split_train_val(records, 20, seed=0)[1]]
    assert first == second
    other = [r["extra_info"]["id"] for r in split_train_val(records, 20, seed=1)[1]]
    assert other != first


def test_index_is_assigned_after_the_split_so_train_is_contiguous(tmp_path):
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 30, "rescaled_rl": 20})
    records = load_corpus(splits_dir, sources_dir, ["rl", "rescaled_rl"], TEMPLATE)
    train, val = split_train_val(records, val_size=10, seed=0)
    assert [r["extra_info"]["index"] for r in train] == list(range(len(train)))
    assert [r["extra_info"]["index"] for r in val] == list(range(len(val)))


def test_a_rescaled_twin_never_straddles_train_and_val(tmp_path):
    """736 of the 1962 rescaled operators carry an id that `rl` also has. Split
    by record and the small variant trains while the big one validates."""
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 120, "rescaled_rl": 80}, shared=60)
    records = load_corpus(splits_dir, sources_dir, ["rl", "rescaled_rl"], TEMPLATE)
    train, val = split_train_val(records, val_size=40, seed=0)
    assert len(train) + len(val) == len(records)
    assert not ({r["extra_info"]["id"] for r in train}
                & {r["extra_info"]["id"] for r in val})


def test_val_size_is_a_floor_when_operators_group(tmp_path):
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 120, "rescaled_rl": 80}, shared=60)
    records = load_corpus(splits_dir, sources_dir, ["rl", "rescaled_rl"], TEMPLATE)
    _, val = split_train_val(records, val_size=40, seed=0)
    assert 40 <= len(val) <= 42, len(val)


def test_both_sources_reach_val_even_when_ids_are_shared(tmp_path):
    splits_dir, sources_dir = make_corpus(tmp_path, {"rl": 120, "rescaled_rl": 80}, shared=60)
    records = load_corpus(splits_dir, sources_dir, ["rl", "rescaled_rl"], TEMPLATE)
    _, val = split_train_val(records, val_size=40, seed=0)
    sources = {r["extra_info"]["split"] for r in val}
    assert sources == {"rl", "rescaled_rl"}, sources
