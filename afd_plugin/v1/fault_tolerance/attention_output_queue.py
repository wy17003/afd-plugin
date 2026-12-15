# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Keep Attention results and recovery aborts in EngineCore output order."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from queue import Queue
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs


class AFDAttentionOutputQueue(Queue["tuple[int, EngineCoreOutputs] | bytes"]):
    """EngineCore's unbounded output queue for a recoverable Attention engine.

    The input thread tracks ADDs before the scheduler can see them. The main
    thread retires them only when it publishes their final results. Closing
    under the same lock makes native ABORT batches the ordered cutover marker.
    The output thread consumes the queue normally, outside the admission lock.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = Lock()
        self._closed = False
        self._clients: dict[str, int] = {}

    def track(self, request_id: str, client_idx: int) -> bool:
        """Reject an ADD racing with the frontend's admission stop."""
        with self._lock:
            if self._closed:
                self._abort(client_idx, [request_id])
                return False
            self._clients[request_id] = client_idx
            return True

    def discard(self, request_ids: Iterable[str]) -> None:
        """Forget client aborts, which may produce no scheduler output."""
        with self._lock:
            for request_id in request_ids:
                self._clients.pop(request_id, None)

    def put(
        self,
        item: tuple[int, EngineCoreOutputs] | bytes,
        block: bool = True,
        timeout: float | None = None,
    ) -> None:
        # Keep death notifications, utility replies and coordinator traffic
        # flowing even while no inference output may be published.
        if isinstance(item, bytes) or not (
            item[1].outputs or item[1].finished_requests
        ):
            super().put(item, block, timeout)
            return
        _, batch = item
        with self._lock:
            if self._closed:
                return
            for request_id in batch.finished_requests or ():
                self._clients.pop(request_id, None)
            for output in batch.outputs:
                if output.finish_reason is not None:
                    self._clients.pop(output.request_id, None)
            super().put(item, block, timeout)

    def _abort(self, client_idx: int, request_ids: list[str]) -> None:
        # Only the EngineCore process needs the vLLM wire types.
        from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason

        batch = EngineCoreOutputs(
            outputs=[
                EngineCoreOutput(
                    request_id=rid, new_token_ids=[], finish_reason=FinishReason.ABORT
                )
                for rid in request_ids
            ],
            finished_requests=set(request_ids),
        )
        super().put((client_idx, batch))

    def close(self) -> None:
        """Publish one abort per unfinished request before device cancellation."""
        with self._lock:
            self._closed = True
            by_client: dict[int, list[str]] = defaultdict(list)
            for request_id, client_idx in self._clients.items():
                by_client[client_idx].append(request_id)
            for client_idx, request_ids in by_client.items():
                self._abort(client_idx, request_ids)
            self._clients.clear()

    def resume(self) -> None:
        """Reopen only after the main loop has drained all old work."""
        with self._lock:
            self._closed = False
