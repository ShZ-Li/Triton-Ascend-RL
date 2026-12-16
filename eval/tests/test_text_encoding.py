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

"""Reading project files must not depend on the environment's locale.

Every file this example reads - benchmark problems, the training prompt, the
corpus, candidate and verdict files - is UTF-8. Python, asked to read text
without being told an encoding, uses the locale's instead, which is UTF-8 on a
developer's machine and ASCII inside a container that was started without one.

A KernelBench problem carrying one accented character was enough: `screen_npu.py`
died with UnicodeDecodeError on a 910B node while the identical call succeeded
locally. The traceback did not even name the file it was reading.

These tests run the real call under a C locale, and with EncodingWarning raised
as an error so that an implicit locale encoding fails here rather than on a
node.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
NON_ASCII = "Tanh with a café in the docstring — and an em dash"


def run_isolated(body: str, **extra_env):
    """Run `body` under a C locale with implicit-encoding reads made fatal."""
    env = {
        **os.environ,
        "LC_ALL": "C", "LANG": "C",
        "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0",
        "PYTHONWARNDEFAULTENCODING": "1",
        **extra_env,
    }
    proc = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding",
         "-W", "error::EncodingWarning", "-c", textwrap.dedent(body)],
        capture_output=True, text=True, env=env, cwd=str(EVAL))
    return proc.stdout + proc.stderr, proc.returncode


def test_a_problem_file_with_non_ascii_text_loads_under_a_c_locale(tmp_path):
    problem = tmp_path / "level1" / "22_Tanh.py"
    problem.parent.mkdir()
    problem.write_text(textwrap.dedent(f'''
        """{NON_ASCII}"""
        import torch
        import torch.nn as nn

        class Model(nn.Module):
            def forward(self, x):
                return torch.tanh(x)

        def get_inputs():
            return [torch.randn(16)]

        def get_init_inputs():
            return []
        '''), encoding="utf-8")

    out, code = run_isolated(f'''
        import sys
        sys.path.insert(0, {str(EVAL)!r})
        from adapters.problem import load_problem
        p = load_problem({str(problem)!r})
        assert "caf\\u00e9" in p.reference_source, "the text came back mangled"
        print("OK", p.level, p.name)
        ''')
    assert code == 0, out
    assert "OK level1 22_Tanh" in out, out


def test_the_training_prompt_loads_under_a_c_locale(tmp_path):
    prompt = tmp_path / "training_prompt.md"
    prompt.write_text(f"# {NON_ASCII}\n\nWrite a Triton kernel.\n\n{{code}}\n",
                      encoding="utf-8")
    out, code = run_isolated(f'''
        import sys
        sys.path.insert(0, {str(EVAL)!r})
        from adapters.training_prompt import load_prompt
        text = load_prompt({str(prompt)!r})
        assert "caf\\u00e9" in text, "the text came back mangled"
        print("OK")
        ''')
    assert code == 0, out
    assert "OK" in out, out


def test_the_prompt_that_ships_with_the_example_loads_under_a_c_locale():
    out, code = run_isolated(f'''
        import sys
        sys.path.insert(0, {str(EVAL)!r})
        from adapters.training_prompt import load_prompt
        print("OK", len(load_prompt({str(EVAL / "training_prompt.md")!r})))
        ''')
    assert code == 0, out
    assert "OK" in out, out
