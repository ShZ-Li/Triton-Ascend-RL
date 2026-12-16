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

"""Turning a chat-completions reply into the candidate record the pipeline reads.

An API reasoning model returns its trace in a separate `reasoning_content`
field, while the local models write it inline as a <think> block and the whole
string becomes `answer`. Everything downstream - extract_code taking the longest
fenced block, detect_hacks reading entry["output"] - was written against that
inline form, so the reply has to be folded back into it rather than have the
trace dropped. Dropping it would change which block extract_code picks and
would hide truncation inside the trace.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generate_api import (done_keys, error_record, keep_best, parse_stream,  # noqa: E402
                          to_answer, to_record)


def _choice(content, reasoning=None, finish_reason="stop"):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {"message": message, "finish_reason": finish_reason}


def test_the_trace_is_folded_back_into_a_think_block():
    answer = to_answer(_choice("```python\nx\n```", reasoning="weighing it up"))
    assert answer.startswith("<think>\nweighing it up\n</think>")
    assert answer.endswith("```python\nx\n```")


def test_an_answer_with_no_trace_carries_no_empty_think_block():
    answer = to_answer(_choice("```python\nx\n```"))
    assert "<think>" not in answer
    assert answer == "```python\nx\n```"


def test_an_empty_trace_field_is_treated_as_no_trace():
    answer = to_answer(_choice("done", reasoning=""))
    assert "<think>" not in answer


def test_a_reply_with_no_content_still_yields_a_string():
    """A trace that used the whole budget leaves content None, not absent."""
    message = {"role": "assistant", "content": None, "reasoning_content": "thinking"}
    answer = to_answer({"message": message, "finish_reason": "length"})
    assert answer.startswith("<think>\nthinking\n</think>")
    assert isinstance(answer, str)


def test_the_record_matches_the_candidates_schema():
    record = to_record("level1", "100_HingeLoss", 0, _choice("x", reasoning="y"))
    assert set(record) == {"level", "name", "sample", "answer", "finish_reason"}
    assert record["level"] == "level1"
    assert record["name"] == "100_HingeLoss"
    assert record["sample"] == 0


def test_truncation_is_carried_through_verbatim():
    """score.py separates "the model cannot" from "the model was cut off"."""
    record = to_record("level2", "1_Conv", 0, _choice("x", finish_reason="length"))
    assert record["finish_reason"] == "length"


def test_a_partial_file_reports_what_is_already_done(tmp_path):
    """A crashed run leaves usable work; the next run must not pay for it twice."""
    out = tmp_path / "candidates.jsonl"
    out.write_text(
        json.dumps({"level": "level1", "name": "a", "sample": 0,
                    "answer": "x", "finish_reason": "stop"}) + "\n"
        + json.dumps({"level": "level2", "name": "b", "sample": 0,
                      "answer": "y", "finish_reason": "length"}) + "\n")
    assert done_keys(out) == {("level1", "a", 0), ("level2", "b", 0)}


def test_an_error_record_is_not_done_so_a_rerun_retries_it(tmp_path):
    """A gateway failure is not an answer; leaving it 'done' would shrink
    the denominator the score is reported against."""
    out = tmp_path / "candidates.jsonl"
    out.write_text(json.dumps({"level": "level1", "name": "a", "sample": 0,
                               "answer": "", "finish_reason": "error"}) + "\n")
    assert done_keys(out) == set()


def test_no_file_yet_means_nothing_is_done(tmp_path):
    assert done_keys(tmp_path / "absent.jsonl") == set()


def test_a_failed_call_becomes_a_record_rather_than_killing_the_run():
    """One unreachable problem must not discard the other 197."""
    record = error_record("level1", "a", 0, RuntimeError("gateway said no"))
    assert record["finish_reason"] == "error"
    assert record["answer"] == ""
    assert "gateway said no" in record["error"]


def test_a_retried_problem_keeps_only_its_answer_not_the_stale_error():
    """Resume appends, so the failed attempt and its retry both sit in the file.
    Leaving both would judge one problem twice, once against an empty answer."""
    records = [
        {"level": "level1", "name": "a", "sample": 0, "answer": "", "finish_reason": "error"},
        {"level": "level1", "name": "a", "sample": 0, "answer": "real", "finish_reason": "stop"},
    ]
    kept = keep_best(records)
    assert len(kept) == 1
    assert kept[0]["answer"] == "real"


def test_a_problem_that_only_ever_failed_is_still_kept():
    """A hole in the denominator must stay visible, not vanish."""
    records = [{"level": "level1", "name": "a", "sample": 0,
                "answer": "", "finish_reason": "error"}]
    assert keep_best(records) == records


def test_distinct_problems_are_all_kept_in_order():
    records = [
        {"level": "level1", "name": "a", "sample": 0, "answer": "x", "finish_reason": "stop"},
        {"level": "level2", "name": "b", "sample": 0, "answer": "y", "finish_reason": "stop"},
    ]
    assert keep_best(records) == records


def _sse(*chunks):
    return [f"data: {json.dumps(c)}".encode() for c in chunks] + [b"data: [DONE]"]


def test_a_streamed_reply_is_reassembled_into_a_choice():
    """Streaming exists to survive the gateway's connection limit; the shape it
    produces has to be the one to_record already understands."""
    choice = parse_stream(_sse(
        {"choices": [{"delta": {"reasoning_content": "thin"}}]},
        {"choices": [{"delta": {"reasoning_content": "king"}}]},
        {"choices": [{"delta": {"content": "```py"}}]},
        {"choices": [{"delta": {"content": "thon\nx\n```"}, "finish_reason": "stop"}]},
    ))
    assert choice["message"]["reasoning_content"] == "thinking"
    assert choice["message"]["content"] == "```python\nx\n```"
    assert choice["finish_reason"] == "stop"


def test_a_stream_cut_off_by_the_budget_reports_length():
    choice = parse_stream(_sse(
        {"choices": [{"delta": {"content": "half"}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ))
    assert choice["finish_reason"] == "length"
    assert choice["message"]["content"] == "half"


def test_keepalives_and_blank_lines_do_not_break_the_stream():
    choice = parse_stream([b"", b": keepalive",
                          b'data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}',
                          b"", b"data: [DONE]"])
    assert choice["message"]["content"] == "x"

def test_a_stream_that_never_says_why_it_stopped_is_not_finished():
    """The gateway closed while the model was still thinking.

    Two of 198 came back this way on the naive-prompt run: 45k and 60k chars of
    <think> with nothing after it. A None finish_reason is not "stop" - it is an
    answer that never arrived, and it has to be told apart from a model that
    could not write the kernel.
    """
    choice = parse_stream([b'data: {"choices":[{"delta":{"content":"half an ans"}}]}',
                           b"data: [DONE]"])
    assert choice["finish_reason"] == "incomplete"


def test_an_incomplete_answer_is_not_done_so_a_rerun_retries_it(tmp_path):
    """Same rule as an error record: a rerun has to pay for it again."""
    out = tmp_path / "candidates.jsonl"
    out.write_text(
        '{"level":"level2","name":"a","sample":0,"finish_reason":"stop"}\n'
        '{"level":"level2","name":"b","sample":0,"finish_reason":"incomplete"}\n'
        '{"level":"level2","name":"c","sample":0,"finish_reason":"length"}\n'
        '{"level":"level2","name":"d","sample":0,"finish_reason":null}\n')
    # "length" is the model's own budget and a rerun reproduces it; a null was
    # written by the version that stored None, and is the same hole.
    assert done_keys(out) == {("level2", "a", 0), ("level2", "c", 0)}

def test_a_retry_replaces_the_incomplete_record_it_was_run_for():
    """keep_best and done_keys have to agree on what "answered" means.

    They did not: done_keys skipped an incomplete record so a rerun paid for it
    again, and keep_best then threw the new answer away because the old record
    was not literally "error". The three refilled problems were lost exactly
    that way.
    """
    old = {"level": "level2", "name": "a", "sample": 0,
           "finish_reason": "incomplete", "answer": "half a trace"}
    new = {"level": "level2", "name": "a", "sample": 0,
           "finish_reason": "stop", "answer": "the kernel"}
    assert keep_best([old, new]) == [new]


def test_a_finished_answer_is_not_replaced_by_a_later_one():
    first = {"level": "level1", "name": "b", "sample": 0,
             "finish_reason": "stop", "answer": "first"}
    second = {"level": "level1", "name": "b", "sample": 0,
              "finish_reason": "stop", "answer": "second"}
    assert keep_best([first, second]) == [first]
