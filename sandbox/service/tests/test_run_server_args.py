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

"""Every server setting reaches the server by one route.

run_server once took its settings as separate keyword arguments with defaults
of its own, and run_server.py never passed --warm-workers at all: the RL
sandbox was started with `--warm-workers 8` and served with no pool, every task
paying the torch import on its card. Its own defaults had drifted too - a
max_queue of 1000 against 50, hack_level 2 against 4.
"""
import argparse
import dataclasses
import inspect
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layers import zmq_server  # noqa: E402
from layers.server_args import ServerArgs  # noqa: E402


def test_every_setting_is_a_server_parameter():
    params = inspect.signature(zmq_server.ZMQTritonBenchServer.__init__).parameters
    missing = [f.name for f in dataclasses.fields(ServerArgs) if f.name not in params]
    assert not missing, f"settings the server never receives: {missing}"


def test_the_server_is_built_from_the_parsed_settings(monkeypatch):
    seen = {}
    monkeypatch.setattr(zmq_server, "ZMQTritonBenchServer",
                        lambda **kw: seen.update(kw) or object())
    zmq_server.server_from_args(
        ServerArgs(warm_workers=5, hack_level=3, max_queue_size=7))
    assert (seen["warm_workers"], seen["hack_level"], seen["max_queue_size"]) == (5, 3, 7)


def test_the_entry_point_hands_over_the_parsed_settings_whole():
    source = (PROJECT_ROOT / "run_server.py").read_text()
    assert "run_server(args)" in source, "run_server.py must pass the parsed ServerArgs"


def test_the_cli_leaves_the_pool_size_to_the_cards():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert ServerArgs.from_cli_args(parser.parse_args([])).warm_workers is None
    assert ServerArgs.from_cli_args(
        parser.parse_args(["--warm-workers", "4"])).warm_workers == 4
