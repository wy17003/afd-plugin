# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise the queue shared by the EngineCore input and inference threads."""

import sys
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from threading import Barrier
from types import SimpleNamespace

import pytest

from afd_plugin.v1.fault_tolerance.output_gate import OutputGate


@pytest.fixture
def gate(monkeypatch):
    # Stand in only for the wire records. STOP is zero in vLLM.
    engine = SimpleNamespace(
        EngineCoreOutputs=SimpleNamespace,
        EngineCoreOutput=SimpleNamespace,
        FinishReason=SimpleNamespace(ABORT="abort"),
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.engine", engine)
    return OutputGate()


def batch(request_id, *, finish=None):
    item = SimpleNamespace(
        request_id=request_id, finish_reason=finish, new_token_ids=[7]
    )
    return SimpleNamespace(outputs=[item], finished_requests=None)


def test_cutover_preserves_queued_output_and_aborts_only_unfinished_requests(gate):
    for rid in ("done", "stream", "waiting", "client-aborted", "dp-finished"):
        assert gate.track(rid, 0)
    gate.discard(["client-aborted"])
    final = batch("done", finish=0)
    partial = batch("stream")
    partial.finished_requests = {"dp-finished"}
    gate.put_nowait((0, final))
    gate.put_nowait((0, partial))

    gate.close()
    gate.put_nowait((0, batch("stream", finish=0)))
    gate.close()

    assert gate.get_nowait() == (0, final)
    assert gate.get_nowait() == (0, partial)
    client, marker = gate.get_nowait()
    assert client == 0
    assert marker.finished_requests == {"stream", "waiting"}
    assert {output.request_id for output in marker.outputs} == marker.finished_requests
    assert len(marker.outputs) == 2
    for output in marker.outputs:
        assert output.finish_reason == "abort"
        assert output.new_token_ids == []
    with pytest.raises(Empty):
        gate.get_nowait()


def test_paused_engine_rejects_late_add_but_delivers_control_messages(gate):
    gate.close()
    assert not gate.track("late", 1)
    client, marker = gate.get_nowait()
    assert client == 1 and marker.finished_requests == {"late"}
    control = SimpleNamespace(
        outputs=[], finished_requests=None, utility_output="ready"
    )
    gate.put_nowait((1, control))
    assert gate.get_nowait() == (1, control)
    gate.resume()
    assert gate.track("fresh", 1)
    result = batch("fresh", finish=0)
    gate.put_nowait((1, result))
    assert gate.get_nowait() == (1, result)
    gate.close()
    gate.put_nowait(b"ENGINE_CORE_DEAD")
    assert gate.get_nowait() == b"ENGINE_CORE_DEAD"


def test_final_result_racing_cutover_has_exactly_one_terminal_output(gate):
    start = Barrier(2)
    assert gate.track("request", 0)

    def publish():
        start.wait()
        gate.put_nowait((0, batch("request", finish=0)))

    with ThreadPoolExecutor(max_workers=1) as pool:
        final = pool.submit(publish)
        start.wait()
        gate.close()
        final.result()

    client, result = gate.get_nowait()
    assert client == 0
    (output,) = result.outputs
    assert output.request_id == "request"
    assert output.finish_reason in (0, "abort")
    with pytest.raises(Empty):
        gate.get_nowait()
