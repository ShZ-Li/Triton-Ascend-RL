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

"""Report one sandbox regression run, and fail it if the sandbox regressed.

    python3 regress_sandbox.py --verdicts <run>/verdicts.json \\
        [--reference results/sandbox_regression/reference_sftv2_lr1e5.json] \\
        --out <run>/report.json

Without --reference the run is only reported: that is how a reference is made,
by running once, reading the verdicts and freezing the file. With one, the exit
code is nonzero when a kernel that passed stopped passing. Either way it is
nonzero when the sandbox failed on its own account.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from adapters.regression import summarize  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run = json.loads(Path(args.verdicts).read_text(encoding="utf-8"))
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8")) if args.reference else None
    report = summarize(run, reference)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
