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

"""A running sandbox has to be able to say which revision it is.

Two incidents came from not being able to. The RL sandbox spent a week on a
tree with the card-binding bug after the fix existed, because nothing connected
the running service to a commit; and before that the server ran at hack_level 2
while everyone described it as 4. Both are the same question - "what is actually
deployed?" - and neither the process list nor the log could answer it.

scripts/deploy.sh writes DEPLOYED_REV into the tree it places. A tree without
one was put there by something else, which is worth saying out loud but must not
stop a server from starting. A tree with an unreadable one is different: it
claims to be identified and is not, which is worse than silence.
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers.server_args import read_deployed_revision  # noqa: E402


def _write(tmp_path, text):
    (tmp_path / "DEPLOYED_REV").write_text(text)
    return tmp_path


def test_a_deployed_tree_names_its_revision(tmp_path):
    root = _write(tmp_path, "rev=e8a5de4c1b2a3f4d5e6f7a8b9c0d1e2f3a4b5c6d\n"
                            "dirty=false\n"
                            "deployed_at=2026-08-27T05:12:33Z\n"
                            "by=lsz\n")
    info = read_deployed_revision(root)
    assert info["rev"] == "e8a5de4c1b2a3f4d5e6f7a8b9c0d1e2f3a4b5c6d"
    assert info["dirty"] is False
    assert info["deployed_at"] == "2026-08-27T05:12:33Z"


def test_a_dirty_deploy_says_so(tmp_path):
    """Deploying uncommitted work is allowed - pretending it is the commit is not."""
    root = _write(tmp_path, "rev=e8a5de4\ndirty=true\ndeployed_at=x\n")
    assert read_deployed_revision(root)["dirty"] is True


def test_a_tree_nobody_deployed_is_not_an_error(tmp_path):
    """Someone rsynced it by hand. Say the version is unknown, keep serving."""
    assert read_deployed_revision(tmp_path) is None


def test_a_marker_without_a_revision_is_corrupt(tmp_path):
    """It claims to be identified and is not; that is worse than no marker."""
    root = _write(tmp_path, "dirty=false\ndeployed_at=x\n")
    with pytest.raises(ValueError, match="DEPLOYED_REV"):
        read_deployed_revision(root)


def test_an_empty_marker_is_corrupt(tmp_path):
    with pytest.raises(ValueError):
        read_deployed_revision(_write(tmp_path, ""))


def test_unknown_keys_are_kept_not_rejected(tmp_path):
    """The marker is a record, not a schema; a future field must not break a server."""
    root = _write(tmp_path, "rev=abc123\ndirty=false\ndeployed_at=x\nsource_host=mac\n")
    assert read_deployed_revision(root)["source_host"] == "mac"
