"""In-memory worker registry: the master's source of truth for membership.

Every read and write of worker state goes through this class. Handlers never
touch the underlying dict: the reaper mutates status on a timer while request
handlers are writing heartbeats into the same records, and request dispatch
will add another writer on top of that.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from time import time

from common.logging import get_logger
from common.schemas import HeartbeatRequest, RegisterRequest, WorkerRecord, WorkerStatus

log = get_logger("master.registry")


@dataclass(frozen=True)
class Transition:
    """A worker changing health state.

    Returned rather than only logged so the reaper can count transitions and,
    later, emit them as metrics. Not a pydantic model and not in schemas.py:
    this never crosses a process boundary.
    """

    worker_id: str
    from_status: WorkerStatus
    to_status: WorkerStatus
    reason: str


def _log_transition(transition: Transition) -> None:
    """Every health change is logged in one format, from one place.

    These lines are the deliverable for the failure and recovery demos, not a
    side effect of them, so they are worth keeping uniform.
    """
    log.info(
        "worker %s %s -> %s (%s)",
        transition.worker_id,
        transition.from_status.value,
        transition.to_status.value,
        transition.reason,
    )


class WorkerRegistry:
    """Maps worker_id -> WorkerRecord.

    Guarded by a plain threading.Lock rather than an asyncio.Lock: no critical
    section here awaits, so there is nothing for an async lock to buy, and this
    stays correct if a caller ever runs outside the event loop.
    """

    def __init__(self) -> None:
        self._workers: dict[str, WorkerRecord] = {}
        self._lock = threading.Lock()

        # Called with a model's name whenever something happened that may have
        # changed what the cluster can serve for it: a slot freed, a worker
        # joined, came back or died. The request queue hangs off this to hand
        # out slots the moment they appear rather than polling for them.
        #
        # Always called outside the lock, because the listener reserves through
        # this same registry and the lock is not reentrant.
        self.on_change: Callable[[str], None] | None = None

    def _notify(self, *models: str) -> None:
        if self.on_change is None:
            return
        for model in dict.fromkeys(models):
            self.on_change(model)

    def register(self, req: RegisterRequest, now: float | None = None) -> WorkerRecord:
        """Add a worker, or replace the record of one already registered.

        Re-registration builds a *fresh* record rather than patching the old one.
        A worker only re-registers because its process restarted, so the previous
        incarnation's load counters describe requests that no longer exist;
        carrying them over would leave the scheduler permanently mis-reading how
        busy this worker is. The address and model are re-read for the same
        reason - a restarted worker may come back on a different port.
        """
        now = time() if now is None else now

        with self._lock:
            previous = self._workers.get(req.worker_id)
            generation = 1 if previous is None else previous.generation + 1
            record = WorkerRecord.from_registration(req, now=now, generation=generation)
            self._workers[req.worker_id] = record
            snapshot = record.model_copy()

        if previous is None:
            log.info(
                "worker %s joined at %s serving %s (max_concurrency=%d)",
                record.worker_id,
                record.address,
                record.model,
                record.max_concurrency,
            )
        else:
            log.info(
                "worker %s re-registered as generation %d (previously %s at %s, %d active)",
                record.worker_id,
                record.generation,
                previous.status.value,
                previous.address,
                previous.active_requests,
            )

        # The old model too: a worker that came back serving something else has
        # left the requests waiting for its old model with one worker fewer.
        self._notify(record.model, *([previous.model] if previous else []))
        return snapshot

    def heartbeat(self, req: HeartbeatRequest, now: float | None = None) -> bool:
        """Refresh a worker's liveness and reported load.

        Returns False when the worker_id is unknown, which the caller turns into
        a 404 so the worker knows to re-register. That happens when a worker
        process outlives its registry entry - it was evicted after a long outage
        and then came back - so the heartbeat cannot simply create the record:
        HeartbeatRequest carries no address or model to create it from.

        The load it reports is recorded but is not the count scheduling uses;
        that one belongs to the master, which knows what it has dispatched.

        A worker's own opinion of its health wins over the timeout. The reaper
        can only infer death from silence, whereas a worker that is still
        talking can say directly that its model server is broken. So a heartbeat
        carrying UNHEALTHY marks the worker unhealthy even though it has just
        proved it is alive, and it stays that way: refreshing last_heartbeat
        keeps the reaper off its back, but only a HEALTHY heartbeat revives it.
        """
        now = time() if now is None else now
        transition: Transition | None = None

        with self._lock:
            record = self._workers.get(req.worker_id)
            if record is None:
                return False

            record.last_heartbeat = now
            record.reported_active_requests = req.active_requests
            record.gpu_utilization = req.gpu_utilization
            record.free_vram_mb = req.free_vram_mb

            if record.status is not req.status:
                transition = Transition(
                    worker_id=record.worker_id,
                    from_status=record.status,
                    to_status=req.status,
                    reason=(
                        "heartbeat resumed"
                        if req.status is WorkerStatus.HEALTHY
                        else "worker reported itself unhealthy"
                    ),
                )
                record.status = req.status

        # Logged outside the lock; nothing below here touches registry state.
        if transition is not None:
            _log_transition(transition)

        # Every healthy heartbeat, not only a recovery: a worker whose heartbeat
        # had gone stale was ineligible without ever being marked UNHEALTHY, and
        # a fresh one makes it eligible again without any transition to see.
        if req.status is WorkerStatus.HEALTHY or transition is not None:
            self._notify(record.model)
        return True

    def reserve(
        self, choose: Callable[[list[WorkerRecord]], WorkerRecord | None]
    ) -> WorkerRecord | None:
        """Pick a worker for a request and count the request against it.

        Choosing and counting happen under one lock because they are one
        decision. As two calls, every request in a burst would read the same
        idle worker before any of them had incremented it, and they would all
        pile onto it - the load spreading this exists to do, failing quietly.

        `choose` runs with the lock held, so it must not block or await, and the
        records it is handed are live: it may read them but not change them.
        """
        with self._lock:
            chosen = choose(list(self._workers.values()))
            if chosen is None:
                return None
            chosen.active_requests += 1
            return chosen.model_copy()

    def release(self, worker_id: str) -> None:
        """Give back what reserve took, whether the request succeeded or not."""
        with self._lock:
            record = self._workers.get(worker_id)
            if record is None:
                return
            if record.active_requests == 0:
                # The worker re-registered mid-request, so the slot was taken
                # against a record that no longer exists. Stopping at zero
                # matters: a negative count would leave this worker looking like
                # the emptiest in the cluster for as long as it stays up.
                log.warning("nothing in flight for %s to release", worker_id)
                return
            record.active_requests -= 1
            model = record.model
            drained = record.draining and record.active_requests == 0

        if drained:
            log.info("worker %s drained", worker_id)
        self._notify(model)

    def drain(self, worker_id: str, draining: bool = True) -> WorkerRecord | None:
        """Stop giving a worker new requests, or start again.

        Requests it already holds are left alone to finish; `active_requests`
        reaching zero is how a caller knows it is safe to stop the process.
        Returns None for an unknown worker.

        Undone by re-registration, like everything else on the record: a
        process that restarted is not the one somebody decided to drain.
        """
        with self._lock:
            record = self._workers.get(worker_id)
            if record is None:
                return None
            changed = record.draining is not draining
            record.draining = draining
            snapshot = record.model_copy()

        if changed and draining:
            log.info("worker %s draining (%d in flight)", worker_id, snapshot.active_requests)
            if snapshot.active_requests == 0:
                log.info("worker %s drained", worker_id)
        elif changed:
            log.info("worker %s no longer draining", worker_id)
        # Either way the model's capacity changed: down, which may leave queued
        # requests with nobody to wait for, or back up, which may serve them.
        self._notify(snapshot.model)
        return snapshot

    def remove(self, worker_id: str) -> WorkerRecord | None:
        """Forget a worker that was shut down on purpose.

        Unlike eviction, which waits out the grace period of a worker that died,
        this is for one whose end was planned: there is nothing to wait for and
        no reason to show it as UNHEALTHY in the meantime. If the process is in
        fact still running, its next heartbeat gets a 404 and it re-registers,
        so a mistaken removal corrects itself.
        """
        with self._lock:
            record = self._workers.pop(worker_id, None)

        if record is None:
            return None
        log.info("worker %s removed (%d in flight)", worker_id, record.active_requests)
        self._notify(record.model)
        return record

    def sweep(self, timeout_s: float, now: float | None = None) -> list[Transition]:
        """Mark every worker whose heartbeats have stopped.

        The only path from HEALTHY to UNHEALTHY by silence. Idempotent by
        construction - an already-unhealthy worker is skipped - so a worker that
        stays dead for an hour produces exactly one transition, not one per
        tick. Nothing is removed here; see evict.
        """
        now = time() if now is None else now
        transitions: list[Transition] = []

        with self._lock:
            for record in self._workers.values():
                if record.status is not WorkerStatus.HEALTHY:
                    continue
                age = record.heartbeat_age(now)
                if age <= timeout_s:
                    continue
                transitions.append(
                    Transition(
                        worker_id=record.worker_id,
                        from_status=record.status,
                        to_status=WorkerStatus.UNHEALTHY,
                        reason=f"no heartbeat for {age:.1f}s",
                    )
                )
                record.status = WorkerStatus.UNHEALTHY
            models = {t.worker_id: self._workers[t.worker_id].model for t in transitions}

        for transition in transitions:
            _log_transition(transition)
        self._notify(*(models[t.worker_id] for t in transitions))
        return transitions

    def evict(self, evict_after_s: float, now: float | None = None) -> list[str]:
        """Forget workers that have been unreachable long enough to write off.

        Gated on being UNHEALTHY rather than on age alone, so eviction can never
        overtake failure detection however the two timeouts are configured: a
        worker has to be marked dead before it can be forgotten.
        """
        now = time() if now is None else now

        with self._lock:
            evicted = [
                worker_id
                for worker_id, record in self._workers.items()
                if record.status is WorkerStatus.UNHEALTHY
                and record.heartbeat_age(now) > evict_after_s
            ]
            for worker_id in evicted:
                del self._workers[worker_id]

        for worker_id in evicted:
            log.info("worker %s evicted after %.0fs unreachable", worker_id, evict_after_s)
        return evicted

    def snapshot(self) -> list[WorkerRecord]:
        """Copies of every record, ordered by worker_id.

        Copies, so a caller cannot mutate live registry state from outside the
        lock. Ordered, so the operator view and the demo output do not reshuffle
        between reads for no reason.
        """
        with self._lock:
            records = [record.model_copy() for record in self._workers.values()]
        return sorted(records, key=lambda record: record.worker_id)
