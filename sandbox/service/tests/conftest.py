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

"""
pytest fixtures for zmq_tbench tests
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
# 确保可以从任何位置运行 pytest
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
import tempfile
import shutil


# ============================================================================
# 临时目录 Fixtures
# ============================================================================


@pytest.fixture
def temp_codespace():
    """临时 codespace 目录"""
    temp_dir = tempfile.mkdtemp(prefix="test_codespace_")
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


# ============================================================================
# 组件 Fixtures
# ============================================================================


@pytest.fixture
def persist_layer(temp_codespace):
    """PersistLayer 实例"""
    from layers.persist import PersistLayer

    layer = PersistLayer(codespace_root=temp_codespace)
    yield layer

    # temp_codespace 会自动清理，无需额外操作
