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

"""Re-judging the frozen kernel set against one sandbox revision.

The job starts its own sandbox and sends every candidate at once, so the
verdicts belong to that revision and the throughput is measured with the queue
as deep as the set. The client has to outwait the slowest tail, or a slow queue
is recorded as failed kernels.
"""
import os
import subprocess
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "run_sandbox_regression.sh"
CANDIDATES = "results/frozen/candidates.jsonl"


def run(with_candidates=True, **env):
    with tempfile.TemporaryDirectory() as tmp:
        cand = Path(tmp) / CANDIDATES
        cand.parent.mkdir(parents=True)
        if with_candidates:
            cand.write_text("{}\n{}\n{}\n")
        base = {"WORKDIR": tmp, "DRY_RUN": "1", "CANDIDATES": CANDIDATES,
                "OUT": "results/sandbox_regression/dry"}
        proc = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True,
                              env={**os.environ, **base, **env})
        return proc.stdout + proc.stderr, proc.returncode


def test_it_refuses_a_missing_candidates_file():
    out, code = run(with_candidates=False)
    assert code != 0 and "candidates.jsonl" in out, out


def test_it_starts_its_own_sandbox_through_the_service_script():
    """How a sandbox is started is the service script's to say, not a copy's."""
    out, code = run(SRC="/x/sandbox_src_stress")
    assert code == 0, out
    assert "SRC=/x/sandbox_src_stress" in out, out
    assert "sandbox/run_sandbox_service.sh" in out, out


def test_every_candidate_is_sent_at_once_and_the_tail_is_outwaited():
    out, code = run()
    assert code == 0, out
    assert "--concurrency 3" in out, out
    assert "--timeout 3600" in out, out


def test_it_judges_under_the_policy_the_archived_verdicts_used():
    out, _ = run()
    assert "--hack-detect off" in out, out


def test_a_reference_is_compared_only_when_given():
    out, _ = run()
    assert "--reference" not in out, out
    out, _ = run(REFERENCE="results/sandbox_regression/reference_sftv2_lr1e5.json")
    assert "--reference results/sandbox_regression/reference_sftv2_lr1e5.json" in out, out


def test_the_regression_judges_without_timing():
    """It compares verdicts, not speedups, and timing a correct kernel costs six
    more calls: run R20 spent 324s on a 45s kernel that needed one."""
    out, _ = run()
    assert "--skip-perf" in out, out


def test_the_address_file_remains_valid_when_the_server_changes_directory():
    out, code = run()
    assert code == 0 and "ADDR_FILE=/" in out
