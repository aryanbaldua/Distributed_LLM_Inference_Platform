"""The fleet, reconciled against a real registry with a launcher that only
pretends. Registration is done by hand, which is what lets each test decide
whether a launched worker ever came up.

One test at the end starts a real worker process, because the launcher is the
one part of this that a fake cannot vouch for.
"""

import asyncio

import httpx
import pytest

from common.schemas import RegisterRequest, WorkerStatus
from master.fleet import LAUNCH_BACKOFF_S, Fleet, State
from master.launcher import LocalProcessLauncher
from master.registry import WorkerRegistry

STARTUP_TIMEOUT_S = 30.0


class FakeProcess:
    def __init__(self, worker_id):
        self.worker_id = worker_id
        self.exited = False
        self.stopped = False


class FakeLauncher:
    def __init__(self):
        self.started = []
        self.fail_next = False

    async def start(self, worker_id, model):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("no free port")
        process = FakeProcess(worker_id)
        self.started.append(process)
        return process

    async def stop(self, process):
        process.stopped = True

    def exited(self, process):
        return process.exited


@pytest.fixture
def registry():
    return WorkerRegistry()


@pytest.fixture
def launcher():
    return FakeLauncher()


@pytest.fixture
def fleet(registry, launcher):
    return Fleet(registry, launcher, STARTUP_TIMEOUT_S)


def come_up(registry, worker_id, model="mock-model"):
    """What a launched worker does once its process is up: register."""
    registry.register(
        RegisterRequest(
            worker_id=worker_id, address="127.0.0.1:8200", model=model, max_concurrency=1
        )
    )


def states(fleet, model="mock-model"):
    return sorted(w.state for w in fleet.managed(model))


# --- scaling up -----------------------------------------------------------------


async def test_a_target_is_met_by_launching_the_difference(fleet, launcher):
    fleet.set_target("mock-model", 2)

    await fleet.reconcile_once(now=100.0)

    assert len(launcher.started) == 2
    assert states(fleet) == [State.STARTING, State.STARTING]


async def test_workers_still_starting_count_toward_the_target(fleet, launcher):
    """Otherwise every tick before the first registration launches again."""
    fleet.set_target("mock-model", 2)

    await fleet.reconcile_once(now=100.0)
    await fleet.reconcile_once(now=101.0)

    assert len(launcher.started) == 2


async def test_a_worker_that_registers_is_running(fleet, launcher, registry):
    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=100.0)

    come_up(registry, launcher.started[0].worker_id)
    await fleet.reconcile_once(now=103.0)

    assert states(fleet) == [State.RUNNING]


async def test_launched_worker_ids_say_what_they_are(fleet, launcher):
    fleet.set_target("qwen2.5:0.5b", 1)

    await fleet.reconcile_once(now=100.0)

    assert launcher.started[0].worker_id == "auto-qwen2-5-0-5b-1"


# --- scaling down ---------------------------------------------------------------


async def test_scaling_down_drains_before_it_stops(fleet, launcher, registry):
    """Stopping first would turn every request the worker holds into a 502."""
    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=100.0)
    (process,) = launcher.started
    come_up(registry, process.worker_id)
    await fleet.reconcile_once(now=101.0)
    registry.reserve(lambda records: records[0])

    fleet.set_target("mock-model", 0)
    await fleet.reconcile_once(now=102.0)

    assert states(fleet) == [State.DRAINING]
    assert registry.snapshot()[0].draining is True
    assert not process.stopped, "it still has a request to finish"

    registry.release(process.worker_id)
    await fleet.reconcile_once(now=103.0)

    assert process.stopped
    assert fleet.managed("mock-model") == []
    assert registry.snapshot() == [], "removed, not left to go UNHEALTHY"


async def test_the_idlest_worker_is_the_one_drained(fleet, launcher, registry):
    fleet.set_target("mock-model", 2)
    await fleet.reconcile_once(now=100.0)
    busy, idle = launcher.started
    come_up(registry, busy.worker_id)
    come_up(registry, idle.worker_id)
    await fleet.reconcile_once(now=101.0)
    registry.reserve(lambda records: next(r for r in records if r.worker_id == busy.worker_id))

    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=102.0)

    draining = [w.worker_id for w in fleet.managed("mock-model") if w.state is State.DRAINING]
    assert draining == [idle.worker_id]


async def test_a_worker_still_starting_is_given_up_before_a_running_one(
    fleet, launcher, registry
):
    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=100.0)
    come_up(registry, launcher.started[0].worker_id)
    await fleet.reconcile_once(now=101.0)
    fleet.set_target("mock-model", 2)
    await fleet.reconcile_once(now=102.0)

    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=103.0)

    assert launcher.started[1].stopped
    assert states(fleet) == [State.RUNNING]


async def test_a_draining_worker_is_taken_back_before_a_new_one_is_started(
    fleet, launcher, registry
):
    """It is already up with the model loaded; a new one would start from cold."""
    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=100.0)
    come_up(registry, launcher.started[0].worker_id)
    await fleet.reconcile_once(now=101.0)
    registry.reserve(lambda records: records[0])
    fleet.set_target("mock-model", 0)
    await fleet.reconcile_once(now=102.0)

    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=103.0)

    assert len(launcher.started) == 1
    assert states(fleet) == [State.RUNNING]
    assert registry.snapshot()[0].draining is False


# --- workers that do not behave -------------------------------------------------


async def test_a_worker_that_never_registers_is_stopped_and_not_retried_at_once(
    fleet, launcher
):
    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=100.0)

    await fleet.reconcile_once(now=100.0 + STARTUP_TIMEOUT_S + 1)

    assert launcher.started[0].stopped
    assert len(launcher.started) == 1, "held off, so a broken model is not a crash loop"

    await fleet.reconcile_once(now=100.0 + STARTUP_TIMEOUT_S + 2 + LAUNCH_BACKOFF_S)

    assert len(launcher.started) == 2


async def test_a_worker_that_crashes_is_replaced(fleet, launcher, registry):
    fleet.set_target("mock-model", 1)
    await fleet.reconcile_once(now=100.0)
    come_up(registry, launcher.started[0].worker_id)
    await fleet.reconcile_once(now=101.0)

    launcher.started[0].exited = True
    await fleet.reconcile_once(now=102.0)

    assert registry.snapshot() == []
    assert len(launcher.started) == 2, "a running worker dying is not a reason to back off"


async def test_a_failed_launch_is_held_off_rather_than_retried_every_tick(fleet, launcher):
    launcher.fail_next = True
    fleet.set_target("mock-model", 1)

    await fleet.reconcile_once(now=100.0)
    await fleet.reconcile_once(now=101.0)

    assert launcher.started == []


# --- leaving other workers alone ------------------------------------------------


async def test_workers_started_by_hand_are_not_counted_or_touched(fleet, launcher, registry):
    come_up(registry, "worker-a")
    fleet.set_target("mock-model", 1)

    await fleet.reconcile_once(now=100.0)
    fleet.set_target("mock-model", 0)
    await fleet.reconcile_once(now=101.0)

    assert len(launcher.started) == 1, "launched on top of worker-a, not instead of it"
    (record,) = [r for r in registry.snapshot() if r.worker_id == "worker-a"]
    assert record.draining is False
    assert record.status is WorkerStatus.HEALTHY


async def test_shutdown_stops_everything_the_master_started(fleet, launcher):
    fleet.set_target("mock-model", 2)
    await fleet.reconcile_once(now=100.0)

    await fleet.shutdown()

    assert all(process.stopped for process in launcher.started)


# --- a real process -------------------------------------------------------------


async def test_the_local_launcher_starts_a_worker_that_answers_and_stops_it():
    port = 8299
    launcher = LocalProcessLauncher(
        master_url="http://127.0.0.1:1", ports=range(port, port + 1), backend="mock"
    )
    process = await launcher.start("launcher-test", "mock-model")
    try:
        async with httpx.AsyncClient() as http:
            for _ in range(100):
                try:
                    r = await http.get(f"http://127.0.0.1:{port}/healthz", timeout=0.2)
                    break
                except httpx.HTTPError:
                    await asyncio.sleep(0.1)
            else:
                pytest.fail("the launched worker never answered")
        assert r.json()["worker_id"] == "launcher-test"
    finally:
        await launcher.stop(process)

    assert launcher.exited(process)
