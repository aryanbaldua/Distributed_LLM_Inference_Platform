"""The request queue, driven against a real registry with no HTTP in between.

Slots are taken and given back by hand, so each test decides exactly when
capacity appears and can check who it went to.
"""

import asyncio

import pytest

from common.schemas import RegisterRequest
from master.queue import QUEUE_FULL, QUEUE_TIMEOUT, RequestQueue
from master.registry import WorkerRegistry
from master.scheduler import NO_WORKER_FOR_MODEL, select
from tests.helpers import until


def join(registry, worker_id, model="mock-model", max_concurrency=1):
    registry.register(
        RegisterRequest(
            worker_id=worker_id,
            address=f"127.0.0.1:{8000 + len(registry.snapshot()) + 1}",
            model=model,
            max_concurrency=max_concurrency,
        )
    )


def choose(model="mock-model", exclude=()):
    def pick(workers):
        return select([w for w in workers if w.worker_id not in exclude], model, timeout_s=60.0)

    return pick


def active(registry):
    return {record.worker_id: record.active_requests for record in registry.snapshot()}


def fill(registry, worker_id):
    registry.reserve(lambda records: next(r for r in records if r.worker_id == worker_id))


@pytest.fixture
def registry():
    registry = WorkerRegistry()
    join(registry, "worker-a")
    return registry


def queue_for(registry, max_depth=8, timeout_s=2.0):
    return RequestQueue(registry, max_depth=max_depth, timeout_s=timeout_s)


def waiting(queue, model="mock-model"):
    return len(queue._waiting.get(model, ()))


# --- not waiting at all -----------------------------------------------------------


async def test_a_free_slot_is_taken_without_waiting(registry):
    queue = queue_for(registry)

    admission = await queue.acquire("mock-model", choose())

    assert admission.worker.worker_id == "worker-a"
    assert admission.position is None
    assert active(registry) == {"worker-a": 1}


async def test_a_model_nobody_serves_is_refused_rather_than_queued(registry):
    """Waiting would only deliver the same answer a timeout later."""
    queue = queue_for(registry)

    admission = await queue.acquire("nobody-serves-this", choose("nobody-serves-this"))

    assert admission.worker is None
    assert admission.reason == NO_WORKER_FOR_MODEL
    assert waiting(queue, "nobody-serves-this") == 0


# --- waiting for a slot -----------------------------------------------------------


async def test_a_request_waits_for_a_full_cluster_and_gets_the_slot_that_frees(registry):
    queue = queue_for(registry)
    fill(registry, "worker-a")

    task = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    registry.release("worker-a")
    admission = await task

    assert admission.worker.worker_id == "worker-a"
    assert admission.position == 1
    assert active(registry) == {"worker-a": 1}, "handed over, not given back and retaken"


async def test_waiters_are_served_in_the_order_they_arrived(registry):
    queue = queue_for(registry)
    fill(registry, "worker-a")

    served = []

    async def wait(name):
        await queue.acquire("mock-model", choose())
        served.append(name)

    tasks = []
    for name in ("first", "second", "third"):
        tasks.append(asyncio.create_task(wait(name)))
        await until(lambda: waiting(queue) == len(tasks))

    for _ in tasks:
        registry.release("worker-a")
        await asyncio.sleep(0)
    await asyncio.gather(*tasks)

    assert served == ["first", "second", "third"]


async def test_a_new_worker_takes_from_the_queue_the_moment_it_joins(registry):
    queue = queue_for(registry)
    fill(registry, "worker-a")

    task = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    join(registry, "worker-b")

    assert (await task).worker.worker_id == "worker-b"


async def test_a_slot_for_one_model_is_not_given_to_a_request_for_another(registry):
    queue = queue_for(registry)
    join(registry, "worker-x", model="other-model")
    fill(registry, "worker-a")
    fill(registry, "worker-x")

    task = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    registry.release("worker-x")
    await asyncio.sleep(0)

    assert not task.done()
    assert active(registry) == {"worker-a": 1, "worker-x": 0}
    task.cancel()


# --- the limits -------------------------------------------------------------------


async def test_a_full_queue_turns_requests_away(registry):
    """Unbounded, a queue only turns a fast 503 into a slow one."""
    queue = queue_for(registry, max_depth=1)
    fill(registry, "worker-a")

    first = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    second = await queue.acquire("mock-model", choose())

    assert second.worker is None
    assert second.reason == QUEUE_FULL
    first.cancel()


async def test_a_request_that_waits_too_long_gives_up(registry):
    queue = queue_for(registry, timeout_s=0.05)
    fill(registry, "worker-a")

    admission = await queue.acquire("mock-model", choose())

    assert admission.worker is None
    assert admission.reason == QUEUE_TIMEOUT
    assert admission.waited_s >= 0.05
    assert waiting(queue) == 0, "a waiter that gave up must not be handed a slot later"


# --- leaving the line -------------------------------------------------------------


async def test_a_cancelled_waiter_does_not_hold_up_the_next(registry):
    queue = queue_for(registry)
    fill(registry, "worker-a")

    gone = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    staying = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 2)

    gone.cancel()
    await asyncio.sleep(0)
    registry.release("worker-a")

    assert (await staying).worker.worker_id == "worker-a"


async def test_a_slot_handed_to_a_waiter_that_has_just_been_cancelled_is_not_lost(registry):
    """The race the abandon path exists for: the slot is reserved for a waiter,
    and before that waiter resumes to collect it, it is cancelled. The slot must
    come back, or the worker looks busy for as long as it stays up."""
    queue = queue_for(registry)
    fill(registry, "worker-a")

    task = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    registry.release("worker-a")  # hands the slot to the waiter...
    task.cancel()  # ...which is cancelled before it ever runs again

    with pytest.raises(asyncio.CancelledError):
        await task
    assert active(registry) == {"worker-a": 0}


async def test_a_slot_handed_back_late_goes_on_to_the_next_waiter(registry):
    queue = queue_for(registry)
    fill(registry, "worker-a")

    first = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    second = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 2)

    registry.release("worker-a")
    first.cancel()

    assert (await second).worker.worker_id == "worker-a"
    assert active(registry) == {"worker-a": 1}


# --- retries ----------------------------------------------------------------------


async def test_a_retry_goes_in_ahead_of_everyone_and_past_the_limit(registry):
    """It already waited its turn once, and was counted against the limit then."""
    queue = queue_for(registry, max_depth=1)
    fill(registry, "worker-a")

    newcomer = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    retry = asyncio.create_task(queue.acquire("mock-model", choose(), front=True))
    await until(lambda: waiting(queue) == 2)

    registry.release("worker-a")

    assert (await retry).worker.worker_id == "worker-a"
    assert not newcomer.done()
    newcomer.cancel()


async def test_a_waiter_that_cannot_use_a_slot_does_not_block_one_that_can(registry):
    """A retry excluding worker-a cannot take worker-a's slot, and the request
    behind it should not have to wait for the retry to time out to get it."""
    queue = queue_for(registry)
    join(registry, "worker-b")
    fill(registry, "worker-a")
    fill(registry, "worker-b")

    retry = asyncio.create_task(queue.acquire("mock-model", choose(exclude={"worker-a"})))
    await until(lambda: waiting(queue) == 1)
    behind = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 2)

    registry.release("worker-a")

    assert (await behind).worker.worker_id == "worker-a"
    assert not retry.done()
    retry.cancel()


# --- the cluster going away -------------------------------------------------------


async def test_waiters_are_told_when_the_last_worker_for_their_model_dies(registry):
    """The answer a new request would get at the door, given now rather than at
    the end of the timeout."""
    queue = queue_for(registry)
    fill(registry, "worker-a")

    task = asyncio.create_task(queue.acquire("mock-model", choose()))
    await until(lambda: waiting(queue) == 1)
    registry.sweep(timeout_s=0.0, now=registry.snapshot()[0].last_heartbeat + 1)

    admission = await task
    assert admission.worker is None
    assert admission.reason == NO_WORKER_FOR_MODEL
