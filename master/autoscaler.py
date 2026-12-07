"""Deciding how many workers each model should have, from how busy it is.

The policy half of horizontal scaling. The fleet already knows how to keep a
model at N launched workers; this only chooses N, once a tick, and hands it
over. That split is the one Kubernetes makes between a HorizontalPodAutoscaler
and the ReplicaSet it resizes.

Demand is what the cluster is being asked to do right now: requests in flight
plus requests queued. The queue is what makes this work - without it a
cluster at capacity turned extra requests away, so they never showed up as
demand, and a full cluster looked exactly as busy as a merely busy one.

The number of workers wanted is whatever would keep them busy about
`target_utilization` of the time. Below 1.0 on purpose: a cluster sized to run
at exactly 100% has nowhere to put the next burst except the queue.

It does not act on the number straight away. Demand is noisy - a burst of ten
requests says little about the next minute - so, as the HPA does, every
recommendation is kept for a window and:

  - scaling up uses the *lowest* recommendation of the last `up_after_s`, so
    it only happens once demand has been high for that whole time;
  - scaling down uses the *highest* of the last `down_after_s`, so a quiet
    few seconds in a busy period does not throw away a worker that will be
    wanted again moments later.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from time import time

from common.logging import get_logger
from common.schemas import ScalingBounds, WorkerStatus
from master.fleet import Fleet
from master.queue import RequestQueue
from master.registry import WorkerRegistry

log = get_logger("master.autoscaler")


class Autoscaler:
    def __init__(
        self,
        registry: WorkerRegistry,
        queue: RequestQueue,
        fleet: Fleet,
        bounds: dict[str, ScalingBounds],
        worker_slots: int,
        target_utilization: float,
        up_after_s: float,
        down_after_s: float,
    ) -> None:
        self._registry = registry
        self._queue = queue
        self._fleet = fleet
        self._bounds = bounds
        # How many requests one launched worker takes at once. Every launched
        # worker is started from the master's own environment, so they all
        # have the same number; workers started by hand bring their own.
        self._worker_slots = worker_slots
        self._target_utilization = target_utilization
        self._up_after_s = up_after_s
        self._down_after_s = down_after_s
        self._history: dict[str, deque[tuple[float, int]]] = {model: deque() for model in bounds}

        # Start at the floor rather than waiting a window to get there: the
        # minimum is a promise, not a recommendation.
        for model, model_bounds in bounds.items():
            fleet.set_target(model, model_bounds.min)
        queue.expects_workers = self.manages

    def manages(self, model: str) -> bool:
        return model in self._bounds

    @property
    def bounds(self) -> dict[str, ScalingBounds]:
        return dict(self._bounds)

    def recommend(self, model: str) -> tuple[int, dict]:
        """How many launched workers `model` needs right now, and the numbers
        that decision was made from."""
        serving = [
            w
            for w in self._registry.snapshot()
            if w.model == model and w.status is WorkerStatus.HEALTHY and not w.draining
        ]
        in_flight = sum(w.active_requests for w in serving)
        queued = self._queue.depth(model)

        # Slots needed to hold today's demand at the target utilization, less
        # what workers started by hand already provide. Those are capacity
        # like any other, just not capacity this can add or take away.
        # The small epsilon keeps float division from rounding 7/0.7 up to 11.
        wanted_slots = math.ceil((in_flight + queued) / self._target_utilization - 1e-9)
        by_hand = sum(
            w.max_concurrency for w in serving if not self._fleet.is_managed(w.worker_id)
        )
        needed = math.ceil(max(0, wanted_slots - by_hand) / self._worker_slots)

        bounds = self._bounds[model]
        return min(max(needed, bounds.min), bounds.max), {
            "in_flight": in_flight,
            "queued": queued,
            "wanted_slots": wanted_slots,
            "by_hand_slots": by_hand,
        }

    def evaluate_once(self, now: float | None = None) -> dict[str, int]:
        """Take one recommendation per model and act on the ones that have held.

        Returns the models whose target changed, and what to. Split out of the
        loop so it can be driven with an injected clock.
        """
        now = time() if now is None else now
        changed: dict[str, int] = {}

        for model in self._bounds:
            needed, fields = self.recommend(model)
            history = self._history[model]
            history.append((now, needed))
            # One sample from before the longest window is kept, not dropped:
            # see _settled for why it still counts.
            horizon = now - max(self._up_after_s, self._down_after_s)
            while len(history) > 1 and history[1][0] <= horizon:
                history.popleft()

            current = self._fleet.target(model)
            up = self._settled(history, now, self._up_after_s, min)
            down = self._settled(history, now, self._down_after_s, max)
            if up is not None and up > current:
                target = up
            elif down is not None and down < current:
                target = down
            else:
                continue

            log.info(
                "scaling %s from %d to %d launched workers",
                model,
                current,
                target,
                extra={
                    "fields": {
                        "event": "scale",
                        "model": model,
                        "from": current,
                        "to": target,
                        **fields,
                    }
                },
            )
            self._fleet.set_target(model, target)
            changed[model] = target
        return changed

    @staticmethod
    def _settled(history, now: float, window_s: float, pick) -> int | None:
        """The recommendation that has held for the whole window, or None if
        there has not been a whole window of them yet.

        Not acting until the window is full is what makes a master that has
        just started wait before scaling anything down: it has not yet seen
        enough to know the cluster is quiet.
        """
        start = now - window_s
        if not history or history[0][0] > start:
            return None
        in_force = [needed for t, needed in history if t >= start]
        # The last recommendation made before the window opened was still the
        # one in force when it did. Without it, ticks that do not land exactly
        # on the window's edge would leave its first second unaccounted for.
        before = [needed for t, needed in history if t < start]
        if before:
            in_force.append(before[-1])
        return pick(in_force)


async def autoscaler_loop(autoscaler: Autoscaler, interval_s: float) -> None:
    """Evaluate forever, until cancelled at shutdown. A failed tick is logged
    and the next one tried, for the reason the reaper's loop gives."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            autoscaler.evaluate_once()
        except Exception:
            log.exception("autoscaler tick failed; continuing")
