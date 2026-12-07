"""Where a request waits when every worker for its model is busy.

Without this, a full cluster answers 503 and the client has to decide when to
try again - which every client in a burst decides the same way, at the same
moment. Holding the request here instead means a slot is handed on the instant
one frees, to the request that has waited longest for it.

One FIFO line per model, because a slot on a worker serving one model is of no
use to a request for another: a single shared line would have requests for a
busy model blocking requests for an idle one.

The line is drained from the registry's change hook rather than polled. A
slot only ever appears because something happened to the registry - a request
finished, a worker joined, a worker came back - and each of those calls
`drain` synchronously, before anything else runs. That gives the invariant the
rest of this file leans on: whenever nobody is inside `drain`, no waiting
request could have been served by the cluster as it stands.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from common.logging import get_logger
from common.schemas import QueueView, WorkerRecord
from master.registry import WorkerRegistry
from master.scheduler import ALL_WORKERS_AT_CAPACITY, NO_WORKER_FOR_MODEL

log = get_logger("master.queue")

# The two refusals the queue adds to the scheduler's two. Both mean the cluster
# had no room; they differ in whether the request was ever let in to wait.
QUEUE_FULL = "queue_full"
QUEUE_TIMEOUT = "queue_timeout"

# What a request hands the queue to pick its worker: the scheduler's answer,
# with whatever exclusions that request carries already applied. Runs under the
# registry lock, so the same rules as `WorkerRegistry.reserve` hold.
Choose = Callable[[list[WorkerRecord]], tuple[WorkerRecord | None, str | None]]


@dataclass
class Admission:
    """How a request got its worker, or why it did not.

    `position` is where it joined the line, counting from 1, and None for a
    request that never waited. Kept so the trace line can say "waited behind
    four others" rather than only "waited 800ms".
    """

    worker: WorkerRecord | None
    reason: str | None = None
    position: int | None = None
    waited_s: float = 0.0


# Compared by identity, so removing one waiter from a deque can never remove a
# different one that happens to hold equal fields.
@dataclass(eq=False)
class _Waiter:
    choose: Choose
    future: asyncio.Future
    enqueued_at: float


class RequestQueue:
    def __init__(
        self,
        registry: WorkerRegistry,
        max_depth: int,
        timeout_s: float,
    ) -> None:
        self._registry = registry
        self._max_depth = max_depth
        self._timeout_s = timeout_s
        self._waiting: dict[str, deque[_Waiter]] = {}
        registry.on_change = self.drain

        # Whether a model with no workers right now is expected to get some.
        # The autoscaler answers yes for the models it manages, so a request
        # for one that has been scaled to zero waits for a worker to start
        # rather than being refused; for every other model, nobody serving it
        # stays an immediate 503.
        self.expects_workers: Callable[[str], bool] = lambda model: False

    async def acquire(self, model: str, choose: Choose, front: bool = False) -> Admission:
        """A reserved worker for this request, waiting for one if need be.

        Tries the cluster first, whether or not anybody is waiting. That is not
        queue-jumping: by the invariant in the module docstring, a slot that is
        free right now is one no waiter could use - typically a retry that is
        excluding the very worker that has room.

        Only a cluster that is *full* is waited on. A model nobody serves is
        refused at once, as before: waiting would only delay the same answer by
        the length of the timeout. The exception is a model that is expected to
        get workers, which is waited on exactly like a full one.

        `front` is for a retry. Its first attempt already waited its turn, so it
        goes back in ahead of everyone, and is let in even past the depth limit
        because it was counted the first time.
        """
        worker, reason = self._try(choose)
        if worker is not None:
            return Admission(worker)
        if not self._worth_waiting(model, reason):
            return Admission(None, reason)

        waiting = self._waiting.setdefault(model, deque())
        if not front and len(waiting) >= self._max_depth:
            return Admission(None, QUEUE_FULL)

        loop = asyncio.get_running_loop()
        waiter = _Waiter(choose, loop.create_future(), loop.time())
        if front:
            waiting.appendleft(waiter)
            position = 1
        else:
            waiting.append(waiter)
            position = len(waiting)
        log.info("queued for %s at position %d", model, position)

        try:
            async with asyncio.timeout(self._timeout_s):
                worker, reason = await waiter.future
        except TimeoutError:
            self._abandon(model, waiter)
            return Admission(None, QUEUE_TIMEOUT, position, loop.time() - waiter.enqueued_at)
        except asyncio.CancelledError:
            # The client went away, or the master is shutting down. Either way
            # nobody is left to use a worker this waiter may just have been given.
            self._abandon(model, waiter)
            raise
        return Admission(worker, reason, position, loop.time() - waiter.enqueued_at)

    def drain(self, model: str) -> None:
        """Hand out whatever the cluster can now serve, oldest waiter first.

        Every waiter is offered a slot, not only the one at the head. A waiter
        that cannot use the slot that freed - a retry excluding that worker -
        would otherwise hold up everyone behind it until it timed out.

        A waiter whose model has lost its last worker is told so rather than
        left to time out: that is the same answer a new request would get at
        the door, and there is no point making the ones already inside wait
        longer for it. Unless the model is expected to get workers back, in
        which case it waits on, like a new request would.
        """
        waiting = self._waiting.get(model)
        if not waiting:
            return

        for waiter in list(waiting):
            if waiter.future.done():
                # Cancelled from outside; its owner is already on its way out.
                waiting.remove(waiter)
                continue
            worker, reason = self._try(waiter.choose)
            if worker is not None or not self._worth_waiting(model, reason):
                waiting.remove(waiter)
                waiter.future.set_result((worker, reason))

        if not waiting:
            del self._waiting[model]

    def depth(self, model: str) -> int:
        return len(self._waiting.get(model, ()))

    def _worth_waiting(self, model: str, reason: str | None) -> bool:
        return reason == ALL_WORKERS_AT_CAPACITY or (
            reason == NO_WORKER_FOR_MODEL and self.expects_workers(model)
        )

    def snapshot(self) -> list[QueueView]:
        """How deep each model's line is and how long its head has waited.

        The oldest wait rather than an average: it is the number that reaches
        the timeout first, and the one that says the cluster is falling behind.
        """
        now = asyncio.get_running_loop().time()
        return [
            QueueView(
                model=model,
                depth=len(waiting),
                oldest_wait_s=round(now - min(w.enqueued_at for w in waiting), 3),
            )
            for model, waiting in sorted(self._waiting.items())
            if waiting
        ]

    def _try(self, choose: Choose) -> tuple[WorkerRecord | None, str | None]:
        """One attempt to reserve: the worker, or the reason there was none."""
        reason: str | None = None

        def pick(workers: list[WorkerRecord]) -> WorkerRecord | None:
            nonlocal reason
            chosen, reason = choose(workers)
            return chosen

        chosen = self._registry.reserve(pick)
        return chosen, (None if chosen is not None else reason)

    def _abandon(self, model: str, waiter: _Waiter) -> None:
        """Take a waiter out of line, and give back a slot it was handed too late.

        The race this exists for: `drain` resolves the future, and before the
        waiting task resumes to collect it, the timeout fires or the task is
        cancelled. The worker has been reserved for a request that will now
        never be sent, and without this that slot would stay taken for good.
        """
        waiting = self._waiting.get(model)
        if waiting is not None and waiter in waiting:
            waiting.remove(waiter)
            if not waiting:
                del self._waiting[model]

        if waiter.future.done() and not waiter.future.cancelled():
            worker, _ = waiter.future.result()
            if worker is not None:
                # Released through the registry, so the slot goes straight on
                # to whoever is next in line.
                self._registry.release(worker.worker_id)
        else:
            waiter.future.cancel()
