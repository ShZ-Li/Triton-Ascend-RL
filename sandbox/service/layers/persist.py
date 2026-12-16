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
Persist Layer - responsible for persisting code strings to executable file structure.
Only handles file storage, using eval_template.py for execution.
"""

import os
import shutil
import tempfile
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class TaskFiles:
    """Paths to persisted task files"""
    task_id: str
    codespace_root: str
    torch_code_path: str
    triton_code_path: str
    eval_template_path: str

    def cleanup(self):
        """Remove all files for this task"""
        for path in [self.torch_code_path, self.triton_code_path]:
            if os.path.exists(path):
                os.unlink(path)

    def get_eval_script_path(self) -> str:
        """Get path to the eval template script"""
        return self.eval_template_path


class PersistLayer:
    """
    Manages persistence of code strings to executable files.

    Creates a unified directory structure:
    codespace_root/
    ├── torch_/
    │   └── task_xxx_code.py
    ├── triton_/
    │   └── task_xxx_code.py
    ├── nvcc_cache/
    │   └── <content-hash>/  (CUDA extension build cache)
    ├── triton_cache/  (shared Triton cache, keyed by content internally)
    ├── device_backend.py  (copied from templates)
    ├── warmup_kernel.py   (copied from templates)
    ├── precompile_task.py (copied from templates)
    └── eval_template.py  (copied from templates)
    """

    def __init__(self, codespace_root: Optional[str] = None):
        """
        Initialize persist layer.

        Args:
            codespace_root: Root directory for persisted files.
                          Defaults to /tmp/zmq_tbench
        """
        if codespace_root is None:
            codespace_root = os.path.join(tempfile.gettempdir(), 'zmq_tbench')

        self.codespace_root = Path(codespace_root)
        self._ensure_directories()
        self._setup_eval_template()

    def _ensure_directories(self):
        """Ensure codespace directories exist"""
        self.codespace_root.mkdir(parents=True, exist_ok=True)
        (self.codespace_root / 'torch_').mkdir(exist_ok=True)
        (self.codespace_root / 'triton_').mkdir(exist_ok=True)
        (self.codespace_root / 'nvcc_cache').mkdir(exist_ok=True)  # 编译缓存目录

        # Create __init__.py files to make directories Python packages
        (self.codespace_root / 'torch_' / '__init__.py').touch()
        (self.codespace_root / 'triton_' / '__init__.py').touch()

    def _setup_eval_template(self):
        """Copy the eval script and its backend module into the codespace.

        Both are copied on every start so code changes take effect on restart.
        device_backend.py must land next to eval_template.py: the eval
        subprocess runs with the codespace on sys.path and cannot import the
        `layers` package.
        """
        templates = Path(__file__).parent / 'templates'

        template_dest = self.codespace_root / 'eval_template.py'
        shutil.copy2(templates / 'eval_template.py', template_dest)
        os.chmod(template_dest, 0o755)

        for module in ('device_backend.py', 'warmup_kernel.py', 'precompile_task.py'):
            shutil.copy2(templates / module, self.codespace_root / module)

    def persist_task(self,
                    task_id: str,
                    torch_code: str,
                    triton_code: str) -> TaskFiles:
        """Persist task code to files.

        Environment injection (TORCH_EXTENSIONS_DIR, TORCH_CUDA_ARCH_LIST)
        is handled by the caller (eval.py) before passing code here.
        """
        torch_path = self.codespace_root / 'torch_' / f'task_{task_id}_code.py'
        triton_path = self.codespace_root / 'triton_' / f'task_{task_id}_code.py'
        eval_template_path = self.codespace_root / 'eval_template.py'

        # Write code files
        self._write_code_file(torch_path, torch_code)
        self._write_code_file(triton_path, triton_code)

        return TaskFiles(
            task_id=task_id,
            codespace_root=str(self.codespace_root),
            torch_code_path=str(torch_path),
            triton_code_path=str(triton_path),
            eval_template_path=str(eval_template_path)
        )

    def _write_code_file(self, path: Path, content: str):
        """Write code to file"""
        with open(path, 'w', encoding="utf-8") as f:
            f.write(content)

    def get_build_dir(self, task_id: str) -> str:
        """Legacy: per-task build dir (retained for compatibility)."""
        return str(self.codespace_root / 'nvcc_cache' / task_id)

    def get_eval_script_path(self) -> str:
        """Path to the copied eval script, used to spawn pooled workers."""
        return str(self.codespace_root / 'eval_template.py')

    def get_shared_cache_dir(self) -> str:
        """One Triton cache shared by every task.

        Triton already keys its cache by content hash internally, so isolating
        it per task buys nothing and actively hurts: kernel-independent
        artifacts (launcher .so, precompiled header, ~24.5s to build) live in
        that same tree and can only be reused when the directory is shared.
        """
        cache_dir = self.codespace_root / 'triton_cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        return str(cache_dir)

    def get_build_dir_by_content(self, torch_code: str) -> str:
        """Deterministic build dir derived from code content.

        Same ``torch_code`` always maps to the same directory, enabling
        cross-request cache reuse.
        """
        import hashlib
        content_hash = hashlib.sha256(torch_code.encode()).hexdigest()[:16]
        return str(self.codespace_root / 'nvcc_cache' / content_hash)

    def cleanup_task(self, task_id: str):
        """Remove all files for a specific task"""
        import shutil

        patterns = [
            f'torch_/task_{task_id}_code.py',
            f'triton_/task_{task_id}_code.py'
        ]

        for pattern in patterns:
            path = self.codespace_root / pattern
            if path.exists():
                path.unlink()

        # 清理编译缓存目录
        cache_dir = self.codespace_root / 'nvcc_cache' / task_id
        if cache_dir.exists():
            shutil.rmtree(cache_dir)

    def cleanup_old_tasks(self, older_than_hours: int = 24):
        """Remove task files older than specified hours"""
        import time
        current_time = time.time()
        cutoff_time = current_time - (older_than_hours * 3600)

        for code_file in self.codespace_root.glob('*/task_*_code.py'):
            if code_file.stat().st_mtime < cutoff_time:
                code_file.unlink()

    def cleanup_old_cache(self, older_than_hours: int = 48):
        """Evict nvcc_cache entries not accessed within *older_than_hours*.

        Each content-hash directory under ``nvcc_cache/`` is checked by
        its most recent modification time.
        """
        import time
        cache_root = self.codespace_root / 'nvcc_cache'
        if not cache_root.exists():
            return
        cutoff = time.time() - (older_than_hours * 3600)
        removed = 0
        for entry in cache_root.iterdir():
            if not entry.is_dir():
                continue
            try:
                if entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry)
                    removed += 1
            except OSError:
                pass
        return removed

    def list_tasks(self) -> list[str]:
        """List all persisted task IDs"""
        task_ids = set()

        # Check both torch_ and triton_ directories
        for code_file in self.codespace_root.glob('*/task_*_code.py'):
            # Extract task_id from filename: task_XXX_code.py
            filename = code_file.stem  # Remove .py extension
            # Remove 'task_' prefix and '_code' suffix
            if filename.startswith('task_') and filename.endswith('_code'):
                task_id = filename[5:-5]  # Extract the middle part
                task_ids.add(task_id)

        return sorted(list(task_ids))

    def task_exists(self, task_id: str) -> bool:
        """Check if a task exists"""
        torch_path = self.codespace_root / 'torch_' / f'task_{task_id}_code.py'
        triton_path = self.codespace_root / 'triton_' / f'task_{task_id}_code.py'
        return torch_path.exists() and triton_path.exists()

    def get_task_files(self, task_id: str) -> Optional[TaskFiles]:
        """Get TaskFiles for existing task"""
        if not self.task_exists(task_id):
            return None

        torch_path = self.codespace_root / 'torch_' / f'task_{task_id}_code.py'
        triton_path = self.codespace_root / 'triton_' / f'task_{task_id}_code.py'
        eval_template_path = self.codespace_root / 'eval_template.py'

        return TaskFiles(
            task_id=task_id,
            codespace_root=str(self.codespace_root),
            torch_code_path=str(torch_path),
            triton_code_path=str(triton_path),
            eval_template_path=str(eval_template_path)
        )
