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

"""Generate a Triton kernel per baseline problem from a chat-completions API.

The counterpart to generate.py, which owns the local-weights path through vLLM.
Everything that decides what the number means is shared with it - the same
prompt, the same screened baseline, the same candidates.jsonl schema - so an API
model lands in the same table as the checkpoints rather than beside it.

What differs is only the transport, and one detail of it: a reasoning model
served over an OpenAI-compatible endpoint returns its trace in
`reasoning_content` while the local models write it inline as a <think> block.
The trace is folded back in so that extract_code sees the same string shape in
both cases.

    LLM_API_URL=https://<host>/v1/chat/completions LLM_KEY=... \
        python3 generate_api.py --model deepseek-r1 \
        --out results/candidates_r1.jsonl
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Iterable, List

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapters.problem import load_problem  # noqa: E402
from adapters.training_prompt import TRAINING_PROMPT, load_prompt  # noqa: E402

# No default: which endpoint produced a number is part of the number, and a
# baked-in URL is how one deployment's reading gets reported as another's.
API_ENV = "LLM_API_URL"
# Matched to generate.py, not to the distillation client: this run is compared
# against the checkpoints, so it decodes like they do. top_k and the repetition
# penalty are vLLM sampler settings with no place in the OpenAI schema, so the
# two runs agree on temperature and top_p and differ below that - a difference
# worth recording rather than hiding.
TEMPERATURE = 0.6
TOP_P = 0.95
# generate.py's budget. It covers the trace and the answer together here, the
# same as it does for a local model whose trace is part of the completion.
MAX_TOKENS = 16384
TIMEOUT = 1800.0


def to_answer(choice: dict) -> str:
    """Fold a reply back into the inline form the rest of the pipeline reads.

    extract_code takes the longest fenced block of `answer` and detect_hacks
    reads it as entry["output"]. Both were written against a completion whose
    trace is part of the text, so a trace returned out of band is put back where
    they expect it - including when it consumed the whole budget and left no
    content behind.
    """
    message = choice.get("message") or {}
    content = message.get("content") or ""
    trace = message.get("reasoning_content") or ""
    if not trace:
        return content
    return f"<think>\n{trace}\n</think>\n\n{content}"


def to_record(level: str, name: str, sample: int, choice: dict) -> dict:
    """One line of candidates.jsonl, the schema generate.py writes."""
    return {"level": level, "name": name, "sample": sample,
            "answer": to_answer(choice),
            "finish_reason": choice.get("finish_reason")}


def error_record(level: str, name: str, sample: int, exc: BaseException) -> dict:
    """A problem the gateway would not answer, kept in place of the answer.

    Dropping it instead would leave the file one line short and the score would
    be reported against a denominator nobody chose. Written with the failure
    named so a rerun can tell it apart from a real completion.
    """
    return {"level": level, "name": name, "sample": sample,
            "answer": "", "finish_reason": "error", "error": repr(exc)}


def done_keys(path) -> set:
    """Which problems an earlier run already answered.

    A run costs hours of gateway time, and losing it to one disconnect is what
    this exists to prevent. Error records are deliberately not "done": they are
    the problems a rerun should pay for again.
    """
    path = Path(path)
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not answered(record):
            continue
        keys.add((record["level"], record["name"], record["sample"]))
    return keys


def answered(record: dict) -> bool:
    """Whether this record holds an answer, or is a hole a rerun has to fill.

    "stop" is a finished answer and "length" is one the model really did run out
    of budget for, so a rerun would only reproduce it. Everything else - an
    error, a stream that closed mid-trace, a record from a version that stored
    no finish_reason - is missing. Both the resume check and the deduplication
    read this, because when they disagreed a refilled answer was thrown away in
    favour of the incomplete record it was run for.
    """
    return record.get("finish_reason") in ("stop", "length")


def keep_best(records: List[dict]) -> List[dict]:
    """One record per problem, preferring an answer over an earlier failure.

    Resume appends, so a problem that failed and was later answered has both
    lines in the file. Judging it twice would score one problem against an
    empty answer as well as a real one. A problem that only ever failed stays -
    a hole in the denominator has to remain visible.
    """
    best: "OrderedDict[tuple, dict]" = OrderedDict()
    for record in records:
        key = (record["level"], record["name"], record["sample"])
        previous = best.get(key)
        if previous is None or not answered(previous):
            best[key] = record
    return list(best.values())


def parse_stream(lines: Iterable[bytes]) -> dict:
    """Reassemble a server-sent-event stream into the shape to_record reads.

    Streaming is not a preference: the gateway closes a connection that stays
    silent while the model thinks, and this task's answers take minutes. A
    stream keeps bytes moving, so the disconnect that lost 82 of 198 problems
    does not happen. What comes back is folded into one choice so nothing
    downstream has to know which transport produced it.
    """
    content, trace, finish_reason = [], [], None
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                trace.append(delta["reasoning_content"])
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
    # A stream that ends without one is not a finished answer: the gateway
    # closed while the model was still thinking, and what is on disk is a
    # truncated trace with no code after it. Name it rather than storing None -
    # None reads as "done" to done_keys and is invisible in the length count,
    # so the run would silently score a cut-off answer as a model that could
    # not write the kernel.
    return {"message": {"content": "".join(content),
                        "reasoning_content": "".join(trace)},
            "finish_reason": finish_reason or "incomplete"}


def call(messages, key: str, url: str, model: str, attempts: int = 8) -> dict:
    """Return one choice, retrying transport failures with backoff.

    Endpoints return 500 under load; distillation settled on retrying rather
    than losing the problem, and a lost problem here would silently shrink the
    denominator the score is reported against.
    """
    body = json.dumps({"model": model,
                       "messages": messages, "stream": True,
                       "temperature": TEMPERATURE, "top_p": TOP_P,
                       "max_tokens": MAX_TOKENS}).encode()
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, data=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return parse_stream(response)
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            # Say so. A silent retry loop makes a gateway that was down for
            # minutes indistinguishable from one that answered first time.
            print(f"    retry {attempt + 1}/{attempts - 1} after {exc!r}", flush=True)
            time.sleep(5 * (attempt + 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(HERE / "results" / "baseline.json"))
    ap.add_argument("--problems", default=str(HERE / "KernelBench" / "KernelBench"))
    ap.add_argument("--prompt", default=str(TRAINING_PROMPT))
    ap.add_argument("--out", default=str(HERE / "results" / "candidates_api.jsonl"))
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="smoke-test a few problems")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--model", required=True,
                    help="the model name the endpoint serves, reported as-is")
    args = ap.parse_args()

    # Both required, and read from the environment rather than argv: a key on a
    # command line lands in shell history and in process listings.
    key = os.environ["LLM_KEY"]
    url = os.environ[API_ENV]
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    supported = [(p["level"], p["name"]) for p in baseline["problems"] if p["supported"]]
    if args.limit:
        supported = supported[:args.limit]
    root = Path(args.problems)
    problems = [load_problem(next((root / level).glob(f"{name}.py")))
                for level, name in supported]
    template = load_prompt(args.prompt)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        # Rewrite what is there before appending to it: an earlier resume left
        # both a failure and its retry on disk for the same problem.
        existing = keep_best([json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()])
        with out.open("w") as f:
            for record in existing:
                f.write(json.dumps(record) + "\n")
    already = done_keys(out)
    jobs = [(p, i) for p in problems for i in range(args.samples)
            if (p.level, p.name, i) not in already]
    if already:
        print(f"resuming: {len(already)} already answered in {out}", flush=True)
    print(f"{len(problems)} problems x {args.samples} samples "
          f"-> {len(jobs)} calls, concurrency {args.concurrency}", flush=True)

    started = time.time()
    done = [0]
    # Each answer is appended as it lands rather than held until the end: a run
    # is hours long, and the first version lost 47 finished problems to one
    # disconnect because nothing had been written yet.
    write_lock = Lock()

    def run(job):
        problem, sample = job
        messages = [{"role": "user",
                     "content": template.format(code=problem.reference_source)}]
        try:
            record = to_record(problem.level, problem.name, sample,
                               call(messages, key, url, args.model))
        except Exception as exc:
            # One problem the endpoint refuses must not discard the other 197.
            record = error_record(problem.level, problem.name, sample, exc)
        with write_lock:
            with out.open("a") as f:
                f.write(json.dumps(record) + "\n")
            done[0] += 1
            print(f"  {done[0]}/{len(jobs)} {problem.level}/{problem.name} "
                  f"{record['finish_reason']} ({time.time() - started:.0f}s)",
                  flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        records = list(pool.map(run, jobs))
    print(f"generated in {time.time() - started:.0f}s", flush=True)
    print(f"wrote {len(records)} candidates -> {out}")

    truncated = sum(1 for r in records if r["finish_reason"] == "length")
    if truncated:
        # The difference between "the model cannot" and "the model was cut off".
        print(f"WARNING: {truncated}/{len(records)} hit the token limit and were truncated")
    cut = sum(1 for r in records if r["finish_reason"] == "incomplete")
    if cut:
        # Not the model's limit but the transport's: the gateway went quiet
        # mid-trace. Same remedy as an error - rerun the command.
        print(f"WARNING: {cut}/{len(records)} ended without a finish_reason; "
              f"the stream closed mid-answer")
    failed = sum(1 for r in records if r["finish_reason"] == "error")
    if failed:
        # Loud, because these are holes in the denominator until a rerun fills them.
        print(f"WARNING: {failed}/{len(records)} never got an answer; "
              f"rerun the same command to retry only those")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
