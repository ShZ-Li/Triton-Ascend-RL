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
Multi-threaded benchmark tool for zmq_server.py
"""

import zmq
import json
import time
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path


@dataclass
class BenchResult:
    """Benchmark result"""
    task_id: str
    torch_class: str
    triton_class: str
    torch_time: Optional[float] = None
    triton_time: Optional[float] = None
    speedup: Optional[float] = None
    status: str = "pending"
    error: Optional[str] = None
    timestamp: Optional[datetime] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class ZMQClient:
    """Simple ZMQ Client"""

    def __init__(self, port: int = 5555):
        self.port = port
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)

    def connect(self):
        self.socket.connect(f"tcp://127.0.0.1:{self.port}")

    def close(self):
        self.socket.close()
        self.context.term()

    def send_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        request_data = json.dumps(request).encode()
        self.socket.send(request_data)
        response_data = self.socket.recv()
        return json.loads(response_data.decode())


class BenchServer:
    """Multi-threaded benchmark server"""

    def __init__(self, port: int = 5555, max_workers: int = 4):
        self.port = port
        self.max_workers = max_workers
        self.results: List[BenchResult] = []

    def load_test_data(self, json_file: str) -> List[Dict[str, Any]]:
        """Load test data from JSON file"""
        with open(json_file, 'r', encoding="utf-8") as f:
            return json.load(f)

    def submit_single_test(self, test_case: Dict[str, Any], test_index: int) -> BenchResult:
        """Submit a single test case"""
        task_id = str(uuid.uuid4())
        torch_class = test_case.get("torch_class_name", "Model")
        triton_class = test_case.get("triton_class_name", "ModelNew")

        result = BenchResult(
            task_id=task_id,
            torch_class=torch_class,
            triton_class=triton_class
        )

        try:
            client = ZMQClient(port=self.port)
            client.connect()

            request = {
                "torch_code": test_case["torch_code"],
                "triton_code": test_case["triton_code"],
            }

            response = client.send_request(request)
            client.close()

            result.status = response.get("status", "pending")
            if result.status != "success":
                result.error = response.get("error", None)
            else:
                if response["result"]["success"]:#real true success
                    result.torch_time = response["result"]["torch_stats"]["mean"]
                    result.triton_time = response["result"]["triton_stats"]["mean"]
                    result.speedup = response["result"]["speedup"]
                else:
                    result.status = "error"
                    result.error = response["result"]["error"]
        except Exception as e:
            result.status = "error"
            result.error = str(e)

        self.results[test_index] = result

        return result

    def run_benchmark(self, test_cases: List[Dict[str, Any]],
                     max_workers: Optional[int] = None) -> List[BenchResult]:
        """Run benchmark with multiple threads"""
        if max_workers is None:
            max_workers = self.max_workers

        print(f"Starting benchmark with {max_workers} workers")
        print(f"Total test cases: {len(test_cases)}")

        self.results = [None] * len(test_cases)

        start_time = time.time()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks with index
            future_to_test = {
                executor.submit(self.submit_single_test, test_case, i): (test_case, i)
                for i, test_case in enumerate(test_cases)
            }

            # Process completed tasks
            completed = 0
            for future in as_completed(future_to_test):
                test_case, test_index = future_to_test[future]
                try:
                    result = future.result()
                    completed += 1
                    print(f"Completed {completed}/{len(test_cases)}: {result.torch_class} -> {result.status} {result.error}")
                except Exception as e:
                    print(f"Task failed: {e}")
                    completed += 1

        end_time = time.time()
        print(f"Benchmark completed in {end_time - start_time:.2f} seconds")

        return self.results

    def print_summary(self):
        """Print benchmark summary"""
        if not self.results:
            print("No results to display")
            return

        completed = [r for r in self.results if r.status == "success"]
        failed = [r for r in self.results if r.status == "error"]

        print(f"\n=== Benchmark Summary ===")
        print(f"Total tests: {len(self.results)}")
        print(f"Completed: {len(completed)}")
        print(f"Failed: {len(failed)}")

        if completed:
            speedups = [r.speedup for r in completed if r.speedup is not None]
            if speedups:
                avg_speedup = sum(speedups) / len(speedups)
                max_speedup = max(speedups)
                min_speedup = min(speedups)
                print(f"Average speedup: {avg_speedup:.2f}x")
                print(f"Max speedup: {max_speedup:.2f}x")
                print(f"Min speedup: {min_speedup:.2f}x")

        if failed:
            print(f"\nFailed tests:")
            for result in failed:
                print(f"  {result.torch_class}: {result.error}")


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description="Multi-threaded ZMQ server benchmark")
    parser.add_argument("--port", type=int, default=5555, help="Server port")
    parser.add_argument("--workers", type=int, default=4, help="Number of worker threads")
    parser.add_argument("--data", type=str, default="refer/teval/trainset_torch_triton_pair_new.json",
                       help="Test data JSON file")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test cases")

    args = parser.parse_args()

    # Create benchmark server
    bench = BenchServer(port=args.port, max_workers=args.workers)

    # Load test data
    try:
        test_cases = bench.load_test_data(args.data)
        if args.limit:
            test_cases = test_cases[:args.limit]
        print(f"Loaded {len(test_cases)} test cases")
    except FileNotFoundError:
        print(f"Error: Test data file '{args.data}' not found")
        return
    except Exception as e:
        print(f"Error loading test data: {e}")
        return

    # Run benchmark
    results = bench.run_benchmark(test_cases, max_workers=args.workers)

    # Print summary
    bench.print_summary()


if __name__ == "__main__":
    main()
