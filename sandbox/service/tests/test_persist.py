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
Unit tests for persist layer
"""

import os
import json
import tempfile
import shutil
from pathlib import Path
import site
abs_base=Path(__file__).parent.parent
site.addsitedir(abs_base)

import pytest
from layers.persist import PersistLayer, TaskFiles


# Test data - same as in test_kernel.py
TORCH_CODE = """
import torch
import torch.nn as nn
from torch.nn import functional as F

class VectorAdd(torch.nn.Module):
        def forward(self, x, y):
            return x + y

def get_init_inputs():
    return [[], {}]

def get_inputs():
    return [torch.randn(1024), torch.randn(1024)]
"""

TRITON_CODE = """
import triton
import triton.language as tl
import torch
import torch.nn as nn

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, z_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    z = x + y
    tl.store(z_ptr + offsets, z, mask=mask)

class VectorAddTriton(torch.nn.Module):
    def forward(self, x, y):
        output = torch.empty_like(x)
        n_elements = output.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        vector_add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
        return output
"""


class TestPersistLayer:
    """Test cases for PersistLayer"""

    @pytest.fixture
    def temp_workspace(self):
        """Create temporary workspace directory"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        # # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def persist_layer(self, temp_workspace):
        """Create PersistLayer instance with temp workspace"""
        return PersistLayer(codespace_root=temp_workspace)

    def test_persist_then_run(self):
        persist = PersistLayer()
        persist.persist_task(
            task_id='test_001',
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )
        cmd_cd = f"cd {persist.codespace_root}"
        cmd_to_run  = "python eval_template.py --mode bench --task-id test_001 --torch-class VectorAdd --triton-class VectorAddTriton"
        print(f"To run:\n{cmd_cd} && {cmd_to_run}")


    def test_initialization(self, temp_workspace):
        """Test PersistLayer initialization"""
        persist = PersistLayer(codespace_root=temp_workspace)

        # Check directories created
        assert os.path.exists(temp_workspace)
        assert os.path.exists(os.path.join(temp_workspace, 'torch_'))
        assert os.path.exists(os.path.join(temp_workspace, 'triton_'))

        # Check __init__.py files created
        assert os.path.exists(os.path.join(temp_workspace, 'torch_', '__init__.py'))
        assert os.path.exists(os.path.join(temp_workspace, 'triton_', '__init__.py'))

        # Check eval_template.py copied
        eval_template_path = os.path.join(temp_workspace, 'eval_template.py')
        assert os.path.exists(eval_template_path)
        assert os.access(eval_template_path, os.X_OK)

    def test_default_workspace(self):
        """Test default workspace location"""
        persist = PersistLayer()
        assert 'zmq_tbench' in str(persist.codespace_root)
        assert str(persist.codespace_root).startswith(tempfile.gettempdir())

    def test_persist_task(self, persist_layer):
        """Test persisting a task"""
        task_id = 'test_001'

        task_files = persist_layer.persist_task(
            task_id=task_id,
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )

        # Check returned object
        assert isinstance(task_files, TaskFiles)
        assert task_files.task_id == task_id

        # Check files exist
        assert os.path.exists(task_files.torch_code_path)
        assert os.path.exists(task_files.triton_code_path)
        assert os.path.exists(task_files.eval_template_path)

        # Check file contents
        with open(task_files.torch_code_path) as f:
            assert TORCH_CODE == f.read()

        with open(task_files.triton_code_path) as f:
            assert TRITON_CODE == f.read()

        # Check eval_template.py is executable
        assert os.access(task_files.eval_template_path, os.X_OK)

    def test_task_files_cleanup(self, persist_layer):
        """Test TaskFiles.cleanup() method"""
        task_id = 'test_taskfiles_cleanup'

        task_files = persist_layer.persist_task(
            task_id=task_id,
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )

        # Use TaskFiles cleanup
        task_files.cleanup()

        # Verify code files removed
        assert not os.path.exists(task_files.torch_code_path)
        assert not os.path.exists(task_files.triton_code_path)

        # eval_template.py should still exist (it's shared)
        assert os.path.exists(task_files.eval_template_path)

    def test_cleanup_task(self, persist_layer):
        """Test cleaning up a specific task"""
        task_id = 'test_cleanup'

        # Create task
        task_files = persist_layer.persist_task(
            task_id=task_id,
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )

        # Verify files exist
        assert os.path.exists(task_files.torch_code_path)
        assert os.path.exists(task_files.triton_code_path)

        # Cleanup
        persist_layer.cleanup_task(task_id)

        # Verify code files removed
        assert not os.path.exists(task_files.torch_code_path)
        assert not os.path.exists(task_files.triton_code_path)

        # eval_template.py should still exist
        assert os.path.exists(task_files.eval_template_path)

    def test_list_tasks(self, persist_layer):
        """Test listing persisted tasks"""
        # Create multiple tasks
        task_ids = ['task_a', 'task_b', 'task_c']

        for task_id in task_ids:
            persist_layer.persist_task(
                task_id=task_id,
                torch_code=TORCH_CODE,
                triton_code=TRITON_CODE
            )

        # List tasks
        listed_tasks = persist_layer.list_tasks()

        assert set(listed_tasks) == set(task_ids)
        assert listed_tasks == sorted(task_ids)  # Should be sorted

    def test_task_exists(self, persist_layer):
        """Test task_exists method"""
        task_id = 'test_exists'

        # Initially doesn't exist
        assert not persist_layer.task_exists(task_id)

        # Create task
        persist_layer.persist_task(
            task_id=task_id,
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )

        # Now exists
        assert persist_layer.task_exists(task_id)

        # Cleanup
        persist_layer.cleanup_task(task_id)
        assert not persist_layer.task_exists(task_id)

    def test_get_task_files(self, persist_layer):
        """Test get_task_files method"""
        task_id = 'test_get_files'

        # Initially returns None
        assert persist_layer.get_task_files(task_id) is None

        # Create task
        created_files = persist_layer.persist_task(
            task_id=task_id,
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )

        # Get task files
        retrieved_files = persist_layer.get_task_files(task_id)
        assert retrieved_files is not None
        assert retrieved_files.task_id == task_id
        assert retrieved_files.torch_code_path == created_files.torch_code_path
        assert retrieved_files.triton_code_path == created_files.triton_code_path
        assert retrieved_files.eval_template_path == created_files.eval_template_path

    def test_multiple_tasks_no_conflict(self, persist_layer):
        """Test multiple tasks don't conflict"""
        # Create two tasks with same class names
        task1_files = persist_layer.persist_task(
            task_id='task_001',
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )

        task2_files = persist_layer.persist_task(
            task_id='task_002',
            torch_code=TORCH_CODE.replace('nn', 'nn2'),  # Slightly different
            triton_code=TRITON_CODE
        )

        # Both should exist
        assert os.path.exists(task1_files.torch_code_path)
        assert os.path.exists(task2_files.torch_code_path)

        # Files should be different
        assert task1_files.torch_code_path != task2_files.torch_code_path

        # Content should be different
        with open(task1_files.torch_code_path) as f:
            content1 = f.read()
        with open(task2_files.torch_code_path) as f:
            content2 = f.read()

        assert content1 != content2

        # Both should share same eval_template.py
        assert task1_files.eval_template_path == task2_files.eval_template_path

    def test_eval_template_shared(self, persist_layer):
        """Test that eval_template.py is shared across tasks"""
        task1_files = persist_layer.persist_task(
            task_id='task_001',
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )

        task2_files = persist_layer.persist_task(
            task_id='task_002',
            torch_code=TORCH_CODE,
            triton_code=TRITON_CODE
        )

        # Both tasks should reference the same eval_template.py
        assert task1_files.eval_template_path == task2_files.eval_template_path
        assert os.path.exists(task1_files.eval_template_path)

        # Should be executable
        assert os.access(task1_files.eval_template_path, os.X_OK)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
