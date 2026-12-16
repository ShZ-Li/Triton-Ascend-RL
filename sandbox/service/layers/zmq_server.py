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
ZMQ Server - simple task execution server.
"""
import sys
import asyncio
import dataclasses
import os
import json
import logging
import signal
from pathlib import Path
from typing import Dict, Any, List, Optional
import zmq
import zmq.asyncio

from .sched import TaskScheduler, TaskStatus
from .eval import execute_task
from .persist import PersistLayer
from .server_args import ServerArgs, read_deployed_revision, resolve_hack_policy
from .worker_pool import EvalWorkerPool, warm_pool_size
logger = logging.getLogger(__name__)


def publish_address(addr_file, advertise_host, port) -> Optional[str]:
    """Write the address a client should dial, and return it.

    Call this only once the socket is bound. A trainer waiting on another pod
    stops waiting the moment this file appears, so publishing it early points a
    whole run at a port nothing is listening on yet.

    Returns None when there is nothing to publish; a file with no host, or a
    host with no file, would each be a half-known address, and a half-known
    address gets dialled.
    """
    if not addr_file or not advertise_host:
        return None
    addr = f"tcp://{advertise_host}:{port}"
    target = Path(addr_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{addr}\n", encoding="utf-8")
    return addr

class ZMQTritonBenchServer:
    """
    Simple asynchronous ZMQ server for Triton benchmarking service.
    Only supports task submission and execution.
    """

    def __init__(self,
                 port: int = ServerArgs.port,
                 device_ids: Optional[List[str]] = ServerArgs.device_ids,
                 codespace_root: Optional[str] = ServerArgs.codespace_root,
                 max_queue_size: int = ServerArgs.max_queue_size,
                 gpu_arch: str = ServerArgs.gpu_arch,
                 backend: str = ServerArgs.backend,
                 warm_workers: Optional[int] = ServerArgs.warm_workers,
                 hack_detect: bool = ServerArgs.hack_detect,
                 hack_level: int = ServerArgs.hack_level,
                 addr_file: Optional[str] = ServerArgs.addr_file,
                 advertise_host: Optional[str] = ServerArgs.advertise_host):
        self.port = port
        self.running = False
        self.addr_file = addr_file
        self.advertise_host = advertise_host
        self.hack_detect = hack_detect
        self.hack_level = hack_level

        # Persist layer first: it owns the shared Triton cache path, which the
        # scheduler's start-up warmup must build into, and which eval
        # subprocesses inherit through the environment.
        self.persist_layer = PersistLayer(codespace_root=codespace_root)
        os.environ.setdefault("TRITON_CACHE_DIR", self.persist_layer.get_shared_cache_dir())

        self.scheduler = TaskScheduler(
            device_ids=device_ids,
            max_queue_size=max_queue_size,
            gpu_arch=gpu_arch,
            backend=backend,
        )

        # Workers pre-pay the torch import (~7.5s on Ascend) before they are
        # handed a card, keeping it out of the device occupancy window.
        self.worker_pool = EvalWorkerPool(
            size=warm_pool_size(warm_workers, len(self.scheduler.devices)),
            spawn_command=[sys.executable,
                           self.persist_layer.get_eval_script_path(),
                           "--mode", "serve"],
            workdir=os.path.dirname(self.persist_layer.get_eval_script_path()),
        )

        # ZMQ setup
        self.context = zmq.asyncio.Context()
        self.socket = self.context.socket(zmq.ROUTER)
        self.state = "init"

        # Setup logging
        self.logger = logging.getLogger(f"{__name__}.ZMQTritonBenchServer")
        self.logger.info(f"ZMQTritonBenchServer initialized")

    async def start(self):
        await self.worker_pool.start()
        asyncio.create_task(self.scheduler.prewarm_compile_pool())
        """Start the server (non-blocking)"""
        try:
            # Bind socket
            bind_address = f"tcp://*:{self.port}"
            self.socket.bind(bind_address)
            self.state = "listening"

            # List available devices
            devices = self.scheduler.get_all_devices()
            self.logger.info(f"Available devices: {len(devices)}")
            for device in devices:
                self.logger.info(f"  - {device.canonical_id}: {device.name}")

            self.running = True
            self.logger.info(f"Server listening on {bind_address}")
            self._log_deployed_revision()
            published = publish_address(self.addr_file, self.advertise_host,
                                        self.port)
            if published:
                self.logger.info(f"Published address {published} to "
                                 f"{self.addr_file}")
            # Start main loop in background task (non-blocking)
            return asyncio.create_task(self._run())

        except Exception as e:
            self.logger.error(f"Failed to start server: {e}")
            raise

    async def stop(self):
        """Stop the server gracefully"""
        self.logger.info("Stopping server...")
        self.running = False

        # Close ZMQ resources
        self.socket.close()
        self.context.term()

        await self.worker_pool.shutdown()

        self.logger.info("Server stopped")

    async def _run(self):
        """Main server loop"""
        last_status_report = 0
        status_report_interval = 300  # Report status every 5 minutes

        while self.running:
            try:
                current_time = asyncio.get_event_loop().time()

                # Periodic status reporting
                if current_time - last_status_report >= status_report_interval:
                    await self._periodic_status_report()
                    last_status_report = current_time

                # Receive message with timeout
                if await self.socket.poll(timeout=100):
                    message = await self.socket.recv_multipart()

                    # Process message asynchronously
                    asyncio.create_task(self._handle_message(message))

            except Exception as e:
                if self.running:
                    self.logger.error(f"Error in server loop: {e}")

    async def _periodic_status_report(self):
        """Generate and log periodic status report"""
        try:
            status_report = self.scheduler.get_status_report()

            # Log key metrics
            queue_status = status_report["queue_status"]
            gpu_status = status_report["gpu_status"]

            self.logger.info(
                f"Status Report - Queue: {queue_status['current_running_tasks']}/{queue_status['max_concurrent_tasks']} "
                f"({queue_status['concurrent_utilization']:.1%}), "
                f"GPU: {gpu_status['busy_devices']}/{gpu_status['total_devices']} "
                f"({gpu_status['device_utilization']:.1%})"
            )

            # Log detailed status if there are issues
            if queue_status['concurrent_utilization'] > 0.8:
                self.logger.warning(f"High queue utilization: {queue_status['concurrent_utilization']:.1%}")

            if gpu_status['device_utilization'] > 0.9:
                self.logger.warning(f"High GPU utilization: {gpu_status['device_utilization']:.1%}")

        except Exception as e:
            self.logger.error(f"Error generating periodic status report: {e}")

    async def _handle_message(self, message: List[bytes]):
        """Handle incoming ZMQ message"""
        if len(message) < 2:
            self.logger.warning("Invalid message format")
            return

        client_id = message[0]

        try:
            # Parse request
            request_data = message[1]
            request = json.loads(request_data.decode())

            # Check request type
            request_type = request.get("type", "submit_task")

            if request_type == "submit_task":
                # Process task submission
                response = await self._handle_submit_task(request)
            elif request_type == "get_status":
                # Process status request
                response = await self._handle_status_request(request)
            else:
                response = {
                    "status": "error",
                    "error": f"Unknown request type: {request_type}"
                }

            # Send response
            response_data = json.dumps(response).encode()
            await self.socket.send_multipart([client_id, response_data])
        except Exception as e:
            self.logger.error(f"Error handling request: {e}")
            error_response = {
                "status": "error",
                "error": str(e)
            }
            await self.socket.send_multipart([
                client_id,
                json.dumps(error_response).encode()
            ])

    def _log_deployed_revision(self):
        """Say which revision is serving, so a result can be traced to a commit.

        The RL sandbox ran a week on a tree with the card-binding bug after the
        fix existed, and nothing in its log said which code it was. One line
        here is the difference between a reproducible result and a guess.
        """
        root = Path(__file__).resolve().parent.parent
        info = read_deployed_revision(root)
        if info is None:
            self.logger.warning(
                f"{root} carries no DEPLOYED_REV: this tree was not placed by "
                f"scripts/deploy.sh, so the running revision cannot be named")
            return
        dirty = " DIRTY (uncommitted changes were deployed)" if info["dirty"] else ""
        self.logger.info(f"Serving revision {info['rev']}{dirty}, "
                         f"deployed {info.get('deployed_at', 'at an unknown time')}")

    async def _handle_submit_task(self, request: dict) -> dict:
        """Handle task submission - the only supported operation"""
        try:
            # Extract task data (support both old and new format)
            task_data = request.get("task_data", request)

            # Validate required fields
            if "torch_code" not in task_data or "triton_code" not in task_data:
                return {
                    "status": "error",
                    "error": "Missing required fields: torch_code, triton_code"
                }

            # Extract optional fields
            user_task_id = task_data.get("task_id")
            priority = task_data.get("priority", 0)

            # A task may pick its own policy; screening a benchmark has to switch
            # detection off, since the reference model it checks is torch operators
            # all the way down. An invalid level raises and is returned as an error
            # by the handler below rather than reaching a worker.
            hack_detect, hack_level = resolve_hack_policy(
                task_data.get("config"), self.hack_detect, self.hack_level)

            task_coro = execute_task(
                scheduler=self.scheduler,
                persist_layer=self.persist_layer,
                task_data=task_data,
                user_task_id=user_task_id,
                priority=priority,
                worker_pool=self.worker_pool,
                hack_detect=hack_detect,
                hack_level=hack_level,
            )

            # Execute task and wait for completion
            task_id, result = await task_coro

            # Get task info from scheduler
            task_info = self.scheduler.task_registry.get(task_id)

            # Prepare response
            response = {
                "status": "success",
                "task_id": task_id,
                "user_task_id": user_task_id,
                "result": result
            }

            # Add execution details if available
            if task_info:
                if task_info.started_at and task_info.completed_at:
                    execution_time = (
                        task_info.completed_at - task_info.started_at
                    ).total_seconds()
                    response["execution_time"] = execution_time

                if task_info.device_id:
                    response["gpu_id"] = task_info.device_id

            return response

        except Exception as e:
            self.logger.error(f"Error submitting task: {e}")
            return {
                "status": "error",
                "error": str(e)
            }

    async def _handle_status_request(self, request: dict) -> dict:
        """Handle status request - synchronous operation"""
        try:
            # Get status report from scheduler
            status_report = self.scheduler.get_status_report()

            return {
                "status": "success",
                "type": "status_report",
                "data": status_report
            }

        except Exception as e:
            self.logger.error(f"Error getting status: {e}")
            return {
                "status": "error",
                "error": str(e)
            }


def server_from_args(args: ServerArgs) -> "ZMQTritonBenchServer":
    """The server a parsed ServerArgs describes: every field, no defaults of its own.

    Settings used to be re-listed here as keyword arguments with their own
    defaults, and --warm-workers was never among them - the RL sandbox asked for
    a pool and served without one.
    """
    return ZMQTritonBenchServer(**dataclasses.asdict(args))


async def run_server(args: ServerArgs):
    """Run the ZMQ Triton Bench server until SIGTERM or SIGINT."""
    server = server_from_args(args)

    # Setup signal handlers (only in main thread)
    loop = asyncio.get_event_loop()

    # Create stop event
    stop_event = asyncio.Event()

    def signal_handler():
        logger.info("Received shutdown signal")
        stop_event.set()

    # Only set signal handlers in main thread
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_handler)

    try:
        await server.start()
        # Wait for stop signal instead of running loop.run_forever()
        await stop_event.wait()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    finally:
        await server.stop()


if __name__ == "__main__":
    from .server_args import parse_server_args

    asyncio.run(run_server(parse_server_args()))
