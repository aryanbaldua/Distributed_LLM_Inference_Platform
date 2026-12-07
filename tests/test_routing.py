"""Request routing, driven through the master app with fake workers behind it.

The master's own outbound client is swapped for one that answers in process,
so what a test asserts on is the address the master actually chose to dial.
"""

import asyncio
from collections import Counter

import httpx
import pytest

from common.schemas import HeartbeatRequest, RegisterRequest
from common.schemas import ScalingBounds
from master.autoscaler import Autoscaler
from master.fleet import Fleet
from master.main import app as master_app
from master.queue import RequestQueue
from master.registry import WorkerRegistry
from tests.helpers import until

WORKER_A = "127.0.0.1:8001"
WORKER_B = "127.0.0.1:8002"

# Short, so the tests that wait for a request to give up do not take long.
QUEUE_TIMEOUT_S = 0.2
QUEUE_MAX_DEPTH = 4


def completion(address):
    return {
        "id": "chatcmpl-test",
        "model": "mock-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": f"from {address}"}}],
    }


class FakeWorkers:
    """Every worker the master might dial, answering as itself.

    Records the address it was reached on, which is what makes the spread of
    requests across the cluster something a test can see.
    """

    def __init__(self):
        self.delay_s = 0.0
        self.served = []
        self.headers = []
        self.unreachable = set()
        self.nonsense = set()
        self.in_flight = 0
        self.most_in_flight = 0

    async def handle(self, request):
        address = request.url.netloc.decode()
        self.served.append(address)
        self.headers.append(request.headers)
        if address in self.unreachable:
            raise httpx.ConnectError("connection refused")
        if address in self.nonsense:
            return httpx.Response(200, json={"not": "a completion"})

        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay_s)
        finally:
            self.in_flight -= 1
        return httpx.Response(200, json=completion(address))


@pytest.fixture
async def cluster():
    registry = WorkerRegistry()
    workers = FakeWorkers()
    master_app.state.registry = registry
    master_app.state.queue = RequestQueue(registry, QUEUE_MAX_DEPTH, QUEUE_TIMEOUT_S)
    # Never reconciled here, so it never launches anything: it is only for the
    # cluster view to read.
    master_app.state.fleet = Fleet(registry, launcher=None, startup_timeout_s=30.0)
    master_app.state.autoscaler = autoscaler_for(registry, {})
    master_app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(workers.handle))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=master_app), base_url="http://master"
    ) as client:
        yield registry, workers, client
    await master_app.state.http.aclose()


def autoscaler_for(registry, bounds):
    """Never evaluated here: only for the endpoints and the queue to consult."""
    return Autoscaler(
        registry,
        master_app.state.queue,
        master_app.state.fleet,
        bounds,
        worker_slots=1,
        target_utilization=1.0,
        up_after_s=1.0,
        down_after_s=1.0,
    )


def join(registry, worker_id, address, model="mock-model", max_concurrency=4):
    registry.register(
        RegisterRequest(
            worker_id=worker_id, address=address, model=model, max_concurrency=max_concurrency
        )
    )


async def ask(client, model="mock-model", **extra):
    return await client.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "hello"}], **extra},
    )


def active(registry, worker_id):
    return {record.worker_id: record.active_requests for record in registry.snapshot()}[worker_id]


# --- nothing to route to --------------------------------------------------------


async def test_an_empty_cluster_is_a_503(cluster):
    _, workers, client = cluster

    response = await ask(client)

    assert response.status_code == 503
    assert "mock-model" in response.json()["detail"]
    assert workers.served == [], "no worker should have been dialled"


async def test_a_cluster_with_nobody_serving_the_model_is_a_503(cluster):
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A, model="Qwen/Qwen2.5-1.5B-Instruct")

    assert (await ask(client)).status_code == 503


async def test_an_unhealthy_worker_is_not_routed_to(cluster):
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A)
    registry.sweep(timeout_s=0.0, now=registry.snapshot()[0].last_heartbeat + 1)

    assert (await ask(client)).status_code == 503


# --- the happy path -------------------------------------------------------------


async def test_a_request_reaches_the_one_worker_that_can_serve_it(cluster):
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B, model="some-other-model")

    response = await ask(client)

    assert response.status_code == 200
    assert workers.served == [WORKER_A]
    assert response.headers["x-worker-id"] == "worker-a"
    assert response.json()["choices"][0]["message"]["content"] == f"from {WORKER_A}"


async def test_streaming_is_refused_rather_than_silently_ignored(cluster):
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A)

    response = await ask(client, stream=True)

    assert response.status_code == 400
    assert workers.served == []


# --- spreading load -------------------------------------------------------------


async def test_concurrent_requests_are_spread_across_the_cluster(cluster):
    """The whole point of counting in flight requests: four at once against two
    workers is two each, not four against whichever was idle when they arrived.
    """
    registry, workers, client = cluster
    workers.delay_s = 0.05
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B)

    responses = await asyncio.gather(*(ask(client) for _ in range(4)))

    assert [r.status_code for r in responses] == [200] * 4
    assert Counter(workers.served) == {WORKER_A: 2, WORKER_B: 2}
    assert workers.most_in_flight > 1, "the requests have to overlap for this to mean anything"


async def test_sequential_requests_leave_nothing_in_flight(cluster):
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A)

    for _ in range(3):
        assert (await ask(client)).status_code == 200

    assert active(registry, "worker-a") == 0


async def test_a_heartbeat_does_not_disturb_a_request_in_flight(cluster):
    registry, workers, client = cluster
    workers.delay_s = 0.1
    join(registry, "worker-a", WORKER_A)

    in_flight = asyncio.create_task(ask(client))
    await until(lambda: active(registry, "worker-a") == 1)
    registry.heartbeat(HeartbeatRequest(worker_id="worker-a", active_requests=0))

    assert active(registry, "worker-a") == 1, "the worker's own count must not stand in"
    assert (await in_flight).status_code == 200
    assert active(registry, "worker-a") == 0


# --- failure --------------------------------------------------------------------


async def test_a_worker_that_cannot_be_reached_is_a_502(cluster):
    registry, workers, client = cluster
    workers.unreachable = {WORKER_A}
    join(registry, "worker-a", WORKER_A)

    response = await ask(client)

    assert response.status_code == 502
    assert "worker-a" in response.json()["detail"]


async def test_a_failed_request_still_gives_its_slot_back(cluster):
    """A slot leaked on the failure path makes the worker look permanently busy,
    so the scheduler quietly stops choosing it even once it recovers."""
    registry, workers, client = cluster
    workers.unreachable = {WORKER_A}
    join(registry, "worker-a", WORKER_A)

    await ask(client)

    assert active(registry, "worker-a") == 0


async def test_a_worker_answering_with_something_other_than_a_completion_is_a_502(cluster):
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A)

    async def nonsense(request):
        return httpx.Response(200, json={"not": "a completion"})

    master_app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(nonsense))

    assert (await ask(client)).status_code == 502
    assert active(registry, "worker-a") == 0


async def test_load_moves_away_from_a_worker_that_is_already_busy(cluster):
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B)
    registry.reserve(lambda records: next(r for r in records if r.worker_id == "worker-a"))

    response = await ask(client)

    assert response.headers["x-worker-id"] == "worker-b"


# --- tracing --------------------------------------------------------------------


async def test_a_client_is_told_the_id_its_request_was_traced_under(cluster):
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A)

    response = await ask(client)

    assert response.headers["x-request-id"]


async def test_the_worker_is_dialled_with_the_id_the_client_was_given(cluster):
    """The one assertion that proves the two logs can be read together."""
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A)

    response = await ask(client)

    assert workers.headers[0]["x-request-id"] == response.headers["x-request-id"]


async def test_an_id_the_caller_brought_is_kept_rather_than_replaced(cluster):
    """So a trace that starts outside this service stays one trace."""
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A)

    response = await client.post(
        "/v1/chat/completions",
        json={"model": "mock-model", "messages": [{"role": "user", "content": "hello"}]},
        headers={"X-Request-Id": "from-upstream"},
    )

    assert response.headers["x-request-id"] == "from-upstream"
    assert workers.headers[0]["x-request-id"] == "from-upstream"


async def test_a_refused_request_is_still_given_an_id(cluster):
    """A 503 is the case where the id matters most: nothing downstream logged
    anything, so the master's own line is the only record that it happened.
    """
    _, _, client = cluster

    response = await ask(client)

    assert response.status_code == 503
    assert response.headers["x-request-id"]


# --- capacity -------------------------------------------------------------------


async def test_a_worker_with_no_free_slot_is_not_dialled(cluster):
    """The cap has to be enforced before the request is sent, not apologised for
    after: a worker handed more than it advertised is the thing being avoided.
    The request waits instead, and here the slot never frees, so it gives up."""
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A, max_concurrency=1)
    registry.reserve(lambda records: records[0])

    response = await ask(client)

    assert response.status_code == 503
    assert "stayed at capacity" in response.json()["detail"]
    assert workers.served == []


async def test_the_two_refusals_do_not_read_the_same(cluster):
    """Both are 503s and they mean opposite things, so the message has to say
    which: one is a deployment mistake, the other is a reason to add workers."""
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A, max_concurrency=1)

    unknown_model = await ask(client, model="nobody-serves-this")
    registry.reserve(lambda records: records[0])
    at_capacity = await ask(client)

    assert unknown_model.status_code == at_capacity.status_code == 503
    assert "no healthy worker" in unknown_model.json()["detail"]
    assert "at capacity" in at_capacity.json()["detail"]


async def test_a_slot_given_back_makes_the_worker_usable_again(cluster):
    """The cap tracks current load, so it must not outlive the load that caused it."""
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A, max_concurrency=1)
    registry.reserve(lambda records: records[0])

    assert (await ask(client)).status_code == 503

    registry.release("worker-a")

    assert (await ask(client)).status_code == 200


async def test_a_burst_bigger_than_the_cluster_waits_its_turn(cluster):
    """Four at once against two slots is two served now and two served as soon
    as those finish - not two refused, and not four dispatched with two workers
    quietly oversubscribed.
    """
    registry, workers, client = cluster
    workers.delay_s = 0.05
    join(registry, "worker-a", WORKER_A, max_concurrency=1)
    join(registry, "worker-b", WORKER_B, max_concurrency=1)

    responses = await asyncio.gather(*(ask(client) for _ in range(4)))

    assert [r.status_code for r in responses] == [200] * 4
    assert workers.most_in_flight <= 2, "no worker may be given more than it advertised"
    assert active(registry, "worker-a") == active(registry, "worker-b") == 0


# --- queueing -------------------------------------------------------------------


async def test_a_queued_request_is_served_by_the_slot_that_frees(cluster):
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A, max_concurrency=1)
    registry.reserve(lambda records: records[0])

    waiting = asyncio.create_task(ask(client))
    await until(lambda: master_app.state.queue.snapshot() != [])
    registry.release("worker-a")

    response = await waiting
    assert response.status_code == 200
    assert workers.served == [WORKER_A]


async def test_a_full_queue_is_refused_at_once_and_told_when_to_come_back(cluster):
    registry, workers, client = cluster
    join(registry, "worker-a", WORKER_A, max_concurrency=1)
    registry.reserve(lambda records: records[0])

    waiting = [asyncio.create_task(ask(client)) for _ in range(QUEUE_MAX_DEPTH)]
    await until(lambda: [q.depth for q in master_app.state.queue.snapshot()] == [QUEUE_MAX_DEPTH])
    refused = await ask(client)

    assert refused.status_code == 503
    assert "queue is full" in refused.json()["detail"]
    assert refused.headers["retry-after"] == "1"
    await asyncio.gather(*waiting)


async def test_the_cluster_view_shows_who_is_waiting(cluster):
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A, max_concurrency=1)
    registry.reserve(lambda records: records[0])

    waiting = asyncio.create_task(ask(client))
    await until(lambda: master_app.state.queue.snapshot() != [])
    (queue,) = (await client.get("/cluster/workers")).json()["queues"]

    assert queue["model"] == "mock-model"
    assert queue["depth"] == 1
    assert queue["oldest_wait_s"] >= 0
    registry.release("worker-a")
    await waiting
    assert (await client.get("/cluster/workers")).json()["queues"] == []


async def test_a_model_nobody_serves_is_still_refused_without_waiting(cluster):
    """Only a busy cluster is waited on. Queueing for a model with no workers
    would only deliver the same 503 a timeout later."""
    _, _, client = cluster

    response = await asyncio.wait_for(ask(client), timeout=QUEUE_TIMEOUT_S / 2)

    assert response.status_code == 503
    assert "no healthy worker" in response.json()["detail"]


# --- retrying elsewhere ---------------------------------------------------------


def busy(registry, worker_id):
    """Put one request on a worker, to make the scheduler's first pick certain.

    Several of these tests are about what happens *after* the first choice, which
    a random tie-break between two idle workers would decide for them.
    """
    registry.reserve(lambda records: next(r for r in records if r.worker_id == worker_id))


async def test_a_request_to_a_dead_worker_is_served_by_another(cluster):
    """The reaper needs up to one timeout to notice a worker has died, and until
    it does that worker still looks eligible. Every request arriving in that
    window used to fail against a cluster perfectly able to serve it."""
    registry, workers, client = cluster
    workers.unreachable = {WORKER_A}
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B)
    busy(registry, "worker-b")

    response = await ask(client)

    assert response.status_code == 200
    assert workers.served == [WORKER_A, WORKER_B], "dialled the dead one first, then recovered"
    assert response.headers["x-worker-id"] == "worker-b"


async def test_a_retry_does_not_go_back_to_the_worker_that_just_failed(cluster):
    """Otherwise the retry is a slower way of returning the same error."""
    registry, workers, client = cluster
    workers.unreachable = {WORKER_A}
    join(registry, "worker-a", WORKER_A)

    response = await ask(client)

    assert response.status_code == 502
    assert workers.served == [WORKER_A], "one worker, so there was nowhere to retry"


async def test_retrying_stops_after_one_attempt_elsewhere(cluster):
    registry, workers, client = cluster
    workers.unreachable = {WORKER_A, WORKER_B}
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B)

    response = await ask(client)

    assert response.status_code == 502
    assert sorted(workers.served) == [WORKER_A, WORKER_B], "two attempts, not three"


async def test_a_failover_leaves_nothing_in_flight_on_either_worker(cluster):
    """Two reservations and two releases. A slot leaked by the attempt that was
    abandoned is the failure mode this whole path invites."""
    registry, workers, client = cluster
    workers.unreachable = {WORKER_A}
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B)
    busy(registry, "worker-b")
    registry.release("worker-b")

    assert (await ask(client)).status_code == 200
    assert active(registry, "worker-a") == 0
    assert active(registry, "worker-b") == 0


async def test_a_worker_that_answers_badly_is_not_retried(cluster):
    """It is alive and it rejected the request, so a second worker would reject it
    the same way. Retrying only doubles the load to reach the same error."""
    registry, workers, client = cluster
    workers.nonsense = {WORKER_A}
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B)
    busy(registry, "worker-b")

    response = await ask(client)

    assert response.status_code == 502
    assert workers.served == [WORKER_A], "the healthy worker must not have been troubled"


async def test_a_retry_respects_capacity_like_any_other_dispatch(cluster):
    """The fallback worker is chosen by the scheduler, so a full one is not a
    fallback at all. The retry waits for it, and gives up when it stays full."""
    registry, workers, client = cluster
    workers.unreachable = {WORKER_A}
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B, max_concurrency=1)
    busy(registry, "worker-b")

    response = await ask(client)

    assert response.status_code == 502
    assert workers.served == [WORKER_A], "worker-b was full, so there was nowhere to go"


async def test_a_retry_waits_for_a_full_worker_rather_than_failing(cluster):
    registry, workers, client = cluster
    workers.unreachable = {WORKER_A}
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B, max_concurrency=1)
    busy(registry, "worker-b")

    retrying = asyncio.create_task(ask(client))
    await until(lambda: master_app.state.queue.snapshot() != [])
    registry.release("worker-b")

    response = await retrying
    assert response.status_code == 200
    assert workers.served == [WORKER_A, WORKER_B]


# --- draining -------------------------------------------------------------------


async def test_a_drained_worker_finishes_what_it_has_and_gets_nothing_new(cluster):
    registry, workers, client = cluster
    workers.delay_s = 0.1
    join(registry, "worker-a", WORKER_A)
    join(registry, "worker-b", WORKER_B)
    busy(registry, "worker-b")

    in_flight = asyncio.create_task(ask(client))
    await until(lambda: active(registry, "worker-a") == 1)
    assert (await client.post("/workers/worker-a/drain")).json()["draining"] is True
    registry.release("worker-b")

    after = await asyncio.gather(*(ask(client) for _ in range(3)))

    assert (await in_flight).headers["x-worker-id"] == "worker-a"
    assert {r.headers["x-worker-id"] for r in after} == {"worker-b"}
    assert active(registry, "worker-a") == 0


async def test_draining_can_be_called_off(cluster):
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A)
    await client.post("/workers/worker-a/drain")

    assert (await ask(client)).status_code == 503
    assert (await client.delete("/workers/worker-a/drain")).json()["draining"] is False
    assert (await ask(client)).status_code == 200


async def test_draining_a_worker_nobody_has_heard_of_is_a_404(cluster):
    _, _, client = cluster

    assert (await client.post("/workers/ghost/drain")).status_code == 404


async def test_draining_the_last_worker_tells_the_queue_rather_than_leaving_it_waiting(cluster):
    registry, _, client = cluster
    join(registry, "worker-a", WORKER_A, max_concurrency=1)
    busy(registry, "worker-a")

    waiting = asyncio.create_task(ask(client))
    await until(lambda: master_app.state.queue.snapshot() != [])
    await client.post("/workers/worker-a/drain")

    response = await asyncio.wait_for(waiting, timeout=QUEUE_TIMEOUT_S / 2)
    assert response.status_code == 503
    assert "no healthy worker" in response.json()["detail"]


# --- autoscaled models ----------------------------------------------------------


async def test_a_request_for_an_autoscaled_model_with_no_workers_waits_for_one(cluster):
    """Scaling from zero: the request is the demand that starts the first
    worker, so refusing it would mean nothing ever does."""
    registry, workers, client = cluster
    master_app.state.autoscaler = autoscaler_for(registry, {"mock-model": ScalingBounds(max=2)})

    waiting = asyncio.create_task(ask(client))
    await until(lambda: master_app.state.queue.snapshot() != [])
    join(registry, "auto-mock-model-1", WORKER_A)

    response = await waiting
    assert response.status_code == 200
    assert response.headers["x-worker-id"] == "auto-mock-model-1"


async def test_an_autoscaled_model_cannot_be_scaled_by_hand(cluster):
    """The autoscaler's next tick would undo it within a second."""
    registry, _, client = cluster
    master_app.state.autoscaler = autoscaler_for(registry, {"mock-model": ScalingBounds(max=2)})

    response = await client.post("/models/mock-model/scale", json={"workers": 3})

    assert response.status_code == 409


async def test_the_cluster_view_says_which_models_are_autoscaled(cluster):
    registry, _, client = cluster
    master_app.state.autoscaler = autoscaler_for(
        registry, {"mock-model": ScalingBounds(min=1, max=3)}
    )

    fleet = (await client.get("/cluster/workers")).json()["fleet"]

    assert fleet["autoscaled"] == {"mock-model": {"min": 1, "max": 3}}
    assert fleet["targets"] == {"mock-model": 1}, "started at its floor"
