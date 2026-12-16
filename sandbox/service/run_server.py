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

"""
Run the ZMQ Triton Bench Server
"""

import asyncio
from pathlib import Path
import site
site.addsitedir(str(Path(__file__).parent.parent))

from layers.zmq_server import run_server
from layers.server_args import parse_server_args


if __name__ == "__main__":
    # Parse command line arguments
    args = parse_server_args()
    import logging
    logging.basicConfig(level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
    )

    asyncio.run(run_server(args))
