"""The autoscaler's arithmetic and its patience, on an injected clock.

The fleet is real but never reconciled, so a target the autoscaler sets is
only recorded, which is all these tests look at. Queue depth comes from a
stand-in, so a test can say "five are waiting" without five real requests.
"""

import pytest

from common.schemas import RegisterRequest, ScalingBounds
from master.autoscaler import Autoscaler
from master.fleet import Fleet
from master.registry import WorkerRegistry
from tests.test_fleet import FakeLauncher

UP_AFTER_S = 3.0
DOWN_AFTER_S = 30.0


class FakeQueue:
    def __init__(self):
        self.depths = {}
        self.expects_workers = None

    def depth(self, model):
        return self.depths.get(model, 0)


@pytest.fixture
def registry():
    return WorkerRegistry()


@pytest.fixture
def queue():
    return FakeQueue()


@pytest.fixture
def fleet(registry):
    return Fleet(registry, FakeLauncher(), startup_timeout_s=30.0)


def autoscaler(registry, queue, fleet, min=0, max=4, worker_slots=2, utilization=1.0):
    return Autoscaler(
        registry,
        queue,
        fleet,
        {"mock-model": ScalingBounds(min=min, max=max)},
        worker_slots=worker_slots,
        target_utilization=utilization,
        up_after_s=UP_AFTER_S,
        down_after_s=DOWN_AFTER_S,
    )


def tick_through(scaler, start, seconds):
    """One evaluation a second, the way the loop runs it."""
    for t in range(int(seconds) + 1):
        scaler.evaluate_once(now=start + t)


def join(registry, worker_id, max_concurrency=2, busy=0):
    registry.register(
        RegisterRequest(
            worker_id=worker_id,
            address="127.0.0.1:8001",
            model="mock-model",
            max_concurrency=max_concurrency,
        )
    )
    for _ in range(busy):
        registry.reserve(lambda records: next(r for r in records if r.worker_id == worker_id))


# --- how many -------------------------------------------------------------------


def test_it_starts_every_model_at_its_floor(registry, queue, fleet):
    autoscaler(registry, queue, fleet, min=2)

    assert fleet.target("mock-model") == 2


def test_queued_requests_count_as_demand(registry, queue, fleet):
    """The whole reason the queue came first: a refused request was never seen."""
    scaler = autoscaler(registry, queue, fleet, worker_slots=2)
    queue.depths["mock-model"] = 5

    assert scaler.recommend("mock-model")[0] == 3, "five requests, two per worker"


def test_headroom_is_left_below_full_utilization(registry, queue, fleet):
    """At 0.7, seven requests want ten slots, not seven."""
    scaler = autoscaler(registry, queue, fleet, worker_slots=2, utilization=0.7, max=8)
    queue.depths["mock-model"] = 7

    needed, fields = scaler.recommend("mock-model")

    assert fields["wanted_slots"] == 10
    assert needed == 5


def test_workers_started_by_hand_are_counted_as_capacity(registry, queue, fleet):
    scaler = autoscaler(registry, queue, fleet, worker_slots=2)
    join(registry, "worker-a", max_concurrency=4, busy=4)
    queue.depths["mock-model"] = 2

    needed, fields = scaler.recommend("mock-model")

    assert fields == {"in_flight": 4, "queued": 2, "wanted_slots": 6, "by_hand_slots": 4}
    assert needed == 1, "six wanted, four already there"


def test_the_recommendation_stays_within_bounds(registry, queue, fleet):
    scaler = autoscaler(registry, queue, fleet, min=1, max=3, worker_slots=1)

    assert scaler.recommend("mock-model")[0] == 1
    queue.depths["mock-model"] = 50
    assert scaler.recommend("mock-model")[0] == 3


def test_a_model_it_manages_is_expected_to_get_workers(registry, queue, fleet):
    """What lets the queue hold a request for a model scaled to zero."""
    autoscaler(registry, queue, fleet)

    assert queue.expects_workers("mock-model") is True
    assert queue.expects_workers("some-other-model") is False


# --- when -----------------------------------------------------------------------


def test_a_moment_of_demand_is_not_enough_to_scale_up(registry, queue, fleet):
    scaler = autoscaler(registry, queue, fleet)
    queue.depths["mock-model"] = 4

    tick_through(scaler, start=100.0, seconds=UP_AFTER_S - 1)

    assert fleet.target("mock-model") == 0


def test_demand_that_holds_for_the_whole_window_scales_up(registry, queue, fleet):
    scaler = autoscaler(registry, queue, fleet)
    queue.depths["mock-model"] = 4

    tick_through(scaler, start=100.0, seconds=UP_AFTER_S)

    assert fleet.target("mock-model") == 2


def test_scaling_up_goes_only_as_far_as_demand_held(registry, queue, fleet):
    """A spike to eight on the last tick of a window spent at four is four's
    worth of workers, not eight's."""
    scaler = autoscaler(registry, queue, fleet, max=8)
    queue.depths["mock-model"] = 4
    tick_through(scaler, start=100.0, seconds=UP_AFTER_S - 1)

    queue.depths["mock-model"] = 8
    scaler.evaluate_once(now=100.0 + UP_AFTER_S)

    assert fleet.target("mock-model") == 2


def test_a_quiet_spell_shorter_than_the_window_does_not_scale_down(registry, queue, fleet):
    scaler = autoscaler(registry, queue, fleet)
    queue.depths["mock-model"] = 4
    tick_through(scaler, start=100.0, seconds=DOWN_AFTER_S)
    assert fleet.target("mock-model") == 2

    queue.depths["mock-model"] = 0
    tick_through(scaler, start=100.0 + DOWN_AFTER_S + 1, seconds=DOWN_AFTER_S - 2)

    assert fleet.target("mock-model") == 2


def test_a_quiet_spell_that_lasts_the_window_scales_down(registry, queue, fleet):
    scaler = autoscaler(registry, queue, fleet, min=1)
    queue.depths["mock-model"] = 4
    tick_through(scaler, start=100.0, seconds=DOWN_AFTER_S)

    queue.depths["mock-model"] = 0
    tick_through(scaler, start=100.0 + DOWN_AFTER_S + 1, seconds=DOWN_AFTER_S + 1)

    assert fleet.target("mock-model") == 1, "down to the floor, not below it"


def test_a_master_that_just_started_does_not_scale_down_straight_away(registry, queue, fleet):
    """It has not yet watched long enough to know the cluster is quiet."""
    scaler = autoscaler(registry, queue, fleet)
    fleet.set_target("mock-model", 3)

    tick_through(scaler, start=100.0, seconds=DOWN_AFTER_S - 1)

    assert fleet.target("mock-model") == 3


def test_ticks_that_miss_the_window_edge_still_scale_down(registry, queue, fleet):
    """The loop's ticks drift. A window that only counts samples landing on its
    exact start would never see itself as full."""
    scaler = autoscaler(registry, queue, fleet)
    fleet.set_target("mock-model", 2)

    for t in range(int(DOWN_AFTER_S) + 3):
        scaler.evaluate_once(now=100.0 + t * 1.013)

    assert fleet.target("mock-model") == 0


def test_each_decision_is_one_log_line_with_its_numbers(registry, queue, fleet, monkeypatch):
    lines = []
    monkeypatch.setattr(
        "master.autoscaler.log.info", lambda msg, *args, extra=None: lines.append(extra["fields"])
    )
    scaler = autoscaler(registry, queue, fleet)
    queue.depths["mock-model"] = 3

    tick_through(scaler, start=100.0, seconds=UP_AFTER_S)

    assert lines == [
        {
            "event": "scale",
            "model": "mock-model",
            "from": 0,
            "to": 2,
            "in_flight": 0,
            "queued": 3,
            "wanted_slots": 3,
            "by_hand_slots": 0,
        }
    ]
