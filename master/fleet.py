"""The workers this master started itself, kept at the number asked for.

Split from the launcher the way a Kubernetes ReplicaSet is split from the
kubelet: the launcher knows how to start and stop one process, and this knows
how many there ought to be. It does not decide that number either - a person
does, through POST /models/{model}/scale, or the autoscaler does - so the
policy can change without touching any of the bookkeeping here.

Reconciled on a timer rather than acted on when a target changes, for the same
reason the reaper is: half of what this reacts to is something *not*
happening. A worker that never registers, or a process that quietly exits,
sends nothing to react to, so something has to go and look.

Workers started by hand are never touched. They are not counted against a
target, never drained, and never stopped: this master did not start them, so
it has no business ending them.
"""

from __future__ import annotations

import asyncio
import itertools
import re
from dataclasses import dataclass
from enum import Enum
from time import time

from common.logging import get_logger
from common.schemas import FleetView, ManagedWorkerView
from master.launcher import WorkerLauncher
from master.registry import WorkerRegistry

log = get_logger("master.fleet")

# How long a model is left alone after a worker for it failed to come up.
# Without a pause, a worker that crashes on startup - a model Ollama has not
# pulled, a port that will not bind - is relaunched every tick forever.
LAUNCH_BACKOFF_S = 10.0


class State(str, Enum):
    STARTING = "STARTING"  # launched, not yet registered
    RUNNING = "RUNNING"  # registered and taking requests
    DRAINING = "DRAINING"  # finishing what it holds, then stopped


@dataclass
class Managed:
    worker_id: str
    model: str
    handle: object
    state: State
    since: float


class Fleet:
    def __init__(
        self,
        registry: WorkerRegistry,
        launcher: WorkerLauncher,
        startup_timeout_s: float,
    ) -> None:
        self._registry = registry
        self._launcher = launcher
        self._startup_timeout_s = startup_timeout_s
        self._targets: dict[str, int] = {}
        self._workers: dict[str, Managed] = {}
        self._held_until: dict[str, float] = {}
        self._ids = itertools.count(1)

    def set_target(self, model: str, count: int) -> None:
        if self._targets.get(model, 0) != count:
            log.info("target for %s is now %d launched workers", model, count)
        self._targets[model] = count

    def target(self, model: str) -> int:
        return self._targets.get(model, 0)

    def managed(self, model: str) -> list[Managed]:
        return [w for w in self._workers.values() if w.model == model]

    def is_managed(self, worker_id: str) -> bool:
        return worker_id in self._workers

    def snapshot(self) -> FleetView:
        # A model scaled back to zero is left out once its last worker is gone.
        targets = {model: n for model, n in self._targets.items() if n or self.managed(model)}
        return FleetView(
            targets=dict(sorted(targets.items())),
            workers=[
                ManagedWorkerView(
                    worker_id=w.worker_id, model=w.model, state=w.state.value, since=w.since
                )
                for w in sorted(self._workers.values(), key=lambda w: w.worker_id)
            ],
        )

    async def reconcile_once(self, now: float | None = None) -> None:
        """Look at what is running, then move it one step toward the targets.

        Observing comes first, so every decision below is made on states that
        are current: a worker that registered since the last tick counts as
        running, and a drained one is already gone.
        """
        now = time() if now is None else now
        await self._observe(now)
        for model in sorted(set(self._targets) | {w.model for w in self._workers.values()}):
            await self._converge(model, now)

    async def shutdown(self) -> None:
        """Stop every worker this master started. Called on the way out, so a
        master that exits does not leave its children running and heartbeating
        at nobody."""
        for worker in list(self._workers.values()):
            await self._retire(worker, "master shutting down")

    async def _observe(self, now: float) -> None:
        records = {r.worker_id: r for r in self._registry.snapshot()}

        for worker in list(self._workers.values()):
            record = records.get(worker.worker_id)

            if self._launcher.exited(worker.handle):
                if worker.state is State.STARTING:
                    self._hold(worker.model, now)
                await self._retire(worker, f"exited on its own while {worker.state.value}")
            elif worker.state is State.STARTING:
                if record is not None:
                    log.info(
                        "%s registered after %.1fs", worker.worker_id, now - worker.since
                    )
                    worker.state, worker.since = State.RUNNING, now
                elif now - worker.since > self._startup_timeout_s:
                    self._hold(worker.model, now)
                    await self._retire(
                        worker, f"never registered within {self._startup_timeout_s:.0f}s"
                    )
            elif worker.state is State.DRAINING:
                if record is None or record.active_requests == 0:
                    await self._retire(worker, "drained")

    async def _converge(self, model: str, now: float) -> None:
        target = self.target(model)
        live = [w for w in self.managed(model) if w.state is not State.DRAINING]
        draining = [w for w in self.managed(model) if w.state is State.DRAINING]

        # Short: take back a worker that is on its way out before starting a
        # new one. It is already up and has the model loaded.
        while len(live) < target and draining:
            worker = draining.pop()
            self._registry.drain(worker.worker_id, draining=False)
            worker.state, worker.since = State.RUNNING, now
            live.append(worker)

        if len(live) < target and now >= self._held_until.get(model, 0.0):
            for _ in range(target - len(live)):
                try:
                    await self._launch(model, now)
                except Exception:
                    log.exception("could not launch a worker for %s", model)
                    self._hold(model, now)
                    break

        # Over: the cheapest to lose go first. A worker still starting serves
        # nothing yet; after that, the idlest, which has the least to finish.
        excess = len(live) - target
        if excess > 0:
            active = {r.worker_id: r.active_requests for r in self._registry.snapshot()}
            for worker in sorted(
                live,
                key=lambda w: (w.state is State.RUNNING, active.get(w.worker_id, 0)),
            )[:excess]:
                if worker.state is State.STARTING:
                    await self._retire(worker, "no longer needed")
                else:
                    self._registry.drain(worker.worker_id)
                    worker.state, worker.since = State.DRAINING, now

    async def _launch(self, model: str, now: float) -> None:
        worker_id = f"auto-{_slug(model)}-{next(self._ids)}"
        handle = await self._launcher.start(worker_id, model)
        self._workers[worker_id] = Managed(worker_id, model, handle, State.STARTING, now)

    async def _retire(self, worker: Managed, why: str) -> None:
        await self._launcher.stop(worker.handle)
        self._registry.remove(worker.worker_id)
        del self._workers[worker.worker_id]
        log.info("%s stopped (%s)", worker.worker_id, why)

    def _hold(self, model: str, now: float) -> None:
        self._held_until[model] = now + LAUNCH_BACKOFF_S
        log.warning("not launching for %s for %.0fs", model, LAUNCH_BACKOFF_S)


async def fleet_loop(fleet: Fleet, interval_s: float) -> None:
    """Reconcile forever, until cancelled at shutdown. A failed tick is logged
    and the next one tried, for the reason the reaper's loop gives."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            await fleet.reconcile_once()
        except Exception:
            log.exception("fleet tick failed; continuing")


def _slug(model: str) -> str:
    """A model name made safe for a worker id: "qwen2.5:0.5b" -> "qwen2-5-0-5b"."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", model).strip("-").lower()
