"""Master service: owns cluster membership and health, routes client requests
to the workers that can serve them, and exposes the operator view.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, RedirectResponse

from common.config import MasterSettings, WorkerSettings
from common.context import REQUEST_ID_HEADER, RequestIdHeaderMiddleware, set_request_id
from common.logging import get_logger, log_buffer
from common.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ClusterView,
    FleetView,
    HeartbeatRequest,
    HeartbeatResponse,
    RegisterRequest,
    RegisterResponse,
    ScaleRequest,
    WorkerRecord,
    WorkerStatus,
)
from master.autoscaler import Autoscaler, autoscaler_loop
from master.fleet import Fleet, fleet_loop
from master.launcher import LocalProcessLauncher
from master.queue import QUEUE_FULL, QUEUE_TIMEOUT, RequestQueue
from master.reaper import reaper_loop
from master.registry import WorkerRegistry
from master.scheduler import ALL_WORKERS_AT_CAPACITY, select
from master.trace import RequestTrace

settings = MasterSettings()
log = get_logger("master")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Built per-app rather than at import time so each test gets a clean cluster.
    app.state.registry = WorkerRegistry()
    app.state.queue = RequestQueue(
        app.state.registry, settings.queue_max_depth, settings.queue_timeout_s
    )
    app.state.fleet = Fleet(
        app.state.registry,
        LocalProcessLauncher(
            master_url=f"http://127.0.0.1:{settings.port}",
            ports=range(settings.launch_port_first, settings.launch_port_last + 1),
            backend=settings.launch_backend,
        ),
        settings.launch_startup_timeout_s,
    )
    app.state.autoscaler = Autoscaler(
        app.state.registry,
        app.state.queue,
        app.state.fleet,
        settings.autoscale,
        # Launched workers inherit the master's environment, so this reads
        # exactly the setting each of them will start with.
        worker_slots=WorkerSettings().max_concurrency,
        target_utilization=settings.autoscale_target_utilization,
        up_after_s=settings.autoscale_up_after_s,
        down_after_s=settings.autoscale_down_after_s,
    )
    app.state.http = httpx.AsyncClient()
    app.state.reaper = asyncio.create_task(reaper_loop(app.state.registry, settings))
    app.state.autoscaler_loop = asyncio.create_task(
        autoscaler_loop(app.state.autoscaler, settings.autoscale_interval_s)
    )
    app.state.fleet_loop = asyncio.create_task(
        fleet_loop(app.state.fleet, settings.fleet_interval_s)
    )
    log.info(
        "master up on %s:%d (heartbeat %.1fs, timeout %.1fs)",
        settings.host,
        settings.port,
        settings.heartbeat_interval_s,
        settings.heartbeat_timeout_s,
    )

    yield

    # Awaited after cancelling, not just cancelled: without this the loop is
    # still pending when the event loop closes, and shutdown races it.
    for task in (app.state.reaper, app.state.autoscaler_loop, app.state.fleet_loop):
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    await app.state.fleet.shutdown()
    await app.state.http.aclose()
    log.info("master shutting down")


app = FastAPI(title="LLM Inference Master", version="0.0.1", lifespan=lifespan)
app.add_middleware(RequestIdHeaderMiddleware)


def get_registry(request: Request) -> WorkerRegistry:
    return request.app.state.registry


def get_queue(request: Request) -> RequestQueue:
    return request.app.state.queue


def get_fleet(request: Request) -> Fleet:
    return request.app.state.fleet


def get_autoscaler(request: Request) -> Autoscaler:
    return request.app.state.autoscaler


def get_http(request: Request) -> httpx.AsyncClient:
    return request.app.state.http


Registry = Annotated[WorkerRegistry, Depends(get_registry)]
Queue = Annotated[RequestQueue, Depends(get_queue)]
FleetDep = Annotated[Fleet, Depends(get_fleet)]
AutoscalerDep = Annotated[Autoscaler, Depends(get_autoscaler)]
Http = Annotated[httpx.AsyncClient, Depends(get_http)]


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok", "role": "master"}


@app.post("/workers/register")
async def register_worker(req: RegisterRequest, registry: Registry) -> RegisterResponse:
    """Join the cluster, and receive the timing policy to heartbeat against.

    The interval comes from the master rather than the worker's own config so
    that the sender's cadence and the detector's timeout can never be configured
    independently of each other.
    """
    registry.register(req)
    return RegisterResponse(
        heartbeat_interval_s=settings.heartbeat_interval_s,
        heartbeat_timeout_s=settings.heartbeat_timeout_s,
    )


@app.post("/workers/heartbeat")
async def worker_heartbeat(req: HeartbeatRequest, registry: Registry) -> HeartbeatResponse:
    if not registry.heartbeat(req):
        # Not an error the worker should retry as-is: it has to register first.
        raise HTTPException(
            status_code=404,
            detail=f"unknown worker {req.worker_id!r}; register before heartbeating",
        )
    return HeartbeatResponse()


@app.post("/workers/{worker_id}/drain")
async def drain_worker(worker_id: str, registry: Registry) -> WorkerRecord:
    """Stop routing new requests to a worker and let the ones it has finish.

    The way to take a worker out without failing anything: drain it, wait for
    `active_requests` to reach zero, then stop it. Stopping it first turns
    every request it holds into a 502.
    """
    return _drained(registry, worker_id, draining=True)


@app.delete("/workers/{worker_id}/drain")
async def undrain_worker(worker_id: str, registry: Registry) -> WorkerRecord:
    """Change of plan: let a draining worker take requests again."""
    return _drained(registry, worker_id, draining=False)


def _drained(registry: WorkerRegistry, worker_id: str, draining: bool) -> WorkerRecord:
    record = registry.drain(worker_id, draining=draining)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown worker {worker_id!r}")
    return record


@app.get("/cluster/workers")
async def cluster_workers(
    registry: Registry, queue: Queue, fleet: FleetDep, autoscaler: AutoscalerDep
) -> ClusterView:
    """Full registry dump. The operator view, and the evidence for every demo."""
    view = fleet.snapshot()
    view.autoscaled = autoscaler.bounds
    return ClusterView(workers=registry.snapshot(), queues=queue.snapshot(), fleet=view)


@app.post("/models/{model:path}/scale")
async def scale_model(
    model: str, req: ScaleRequest, fleet: FleetDep, autoscaler: AutoscalerDep
) -> FleetView:
    """Keep this many master-launched workers running for a model.

    Takes effect on the fleet's next tick rather than before this returns:
    starting a worker takes seconds, and stopping one waits for it to drain,
    so the answer is the target, not the result. Watch /cluster/workers for
    that. Workers started by hand are on top of this number and never touched.
    """
    if autoscaler.manages(model):
        # Its next tick would put the number back, so accepting this would
        # only be a promise that lasts a second.
        raise HTTPException(
            status_code=409, detail=f"model {model!r} is autoscaled; change its bounds instead"
        )
    if req.workers > settings.launch_max_per_model:
        raise HTTPException(
            status_code=400,
            detail=f"at most {settings.launch_max_per_model} launched workers per model",
        )
    fleet.set_target(model, req.workers)
    return fleet.snapshot()


# How long the command center waits for one worker's logs. Short, because the
# page polls every second and one slow worker should not stall everyone's lines.
WORKER_LOGS_TIMEOUT_S = 1.0

UI_PAGE = Path(__file__).parent / "ui" / "index.html"


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse("/ui")


@app.get("/ui", include_in_schema=False)
async def command_center() -> FileResponse:
    """The command center: chat with the master, watch the workers and the logs."""
    return FileResponse(UI_PAGE)


@app.get("/debug/logs")
async def debug_logs(
    registry: Registry, http: Http, limit: int = Query(300, ge=1, le=1000)
) -> dict:
    """The newest log lines from the master and every healthy worker, merged.

    Fetched from the workers on demand rather than pushed to the master, so the
    workers need nothing beyond an endpoint that reads their own buffer. Unhealthy
    workers are skipped: the reaper has already given up on them, and waiting on
    a dead address every second would only slow the page down. A healthy worker
    that does not answer is named in `unreachable` instead of failing the call.
    """
    healthy = [w for w in registry.snapshot() if w.status is WorkerStatus.HEALTHY]
    fetched = await asyncio.gather(*(_worker_logs(http, worker, limit) for worker in healthy))

    lines = [{**line, "source": "master"} for line in log_buffer.recent(limit)]
    unreachable = []
    for worker, worker_lines in zip(healthy, fetched):
        if worker_lines is None:
            unreachable.append(worker.worker_id)
        else:
            lines.extend({**line, "source": worker.worker_id} for line in worker_lines)

    lines.sort(key=lambda line: line.get("t", 0))
    return {"lines": lines, "unreachable": unreachable}


async def _worker_logs(http: httpx.AsyncClient, worker: WorkerRecord, limit: int):
    try:
        response = await http.get(
            f"http://{worker.address}/debug/logs",
            params={"limit": limit},
            timeout=WORKER_LOGS_TIMEOUT_S,
        )
        response.raise_for_status()
        return response.json()["lines"]
    except (httpx.HTTPError, ValueError, KeyError):
        return None


# One retry, per design §3.3. A fixed small number rather than a setting: the
# ceiling exists so a cluster that is failing everywhere cannot be made to work
# harder by a client that keeps asking, and that argument does not change with
# deployment.
MAX_ATTEMPTS = 2


# Sent with a 503 for a full queue. Short, because a full queue is a moment,
# not a state: the line is draining at the rate requests finish, and a client
# told to come back in a minute would find it long since empty.
QUEUE_FULL_RETRY_AFTER_S = 1

# How often a queued request checks whether its client is still there. Only
# while queued: once forwarded, the worker is generating either way.
DISCONNECT_POLL_S = 0.5

# Not a status HTTP defines. The one nginx uses for the same situation, so a
# log reader will likely recognise it, and nobody receives it either way.
CLIENT_CLOSED_REQUEST = 499


class ClientGone(Exception):
    """The client hung up while its request was still waiting."""


def _refusal_detail(reason: str | None, model: str, waited_s: float) -> str:
    """Say which of the refusals this is in the words a client reads."""
    if reason == QUEUE_FULL:
        return f"every worker serving model {model!r} is at capacity and the queue is full"
    if reason == QUEUE_TIMEOUT:
        return f"every worker serving model {model!r} stayed at capacity for {waited_s:.1f}s"
    if reason == ALL_WORKERS_AT_CAPACITY:
        return f"every worker serving model {model!r} is at capacity"
    return f"no healthy worker is serving model {model!r}"


async def _unless_client_leaves(request: Request, waiting):
    """Await `waiting`, abandoning it if the client disconnects first.

    Starlette does not cancel a handler when its client goes away, so without
    this a request whose caller gave up would keep its place in the queue, be
    handed a slot, and spend real generation on an answer nobody reads.
    """
    task = asyncio.ensure_future(waiting)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=DISCONNECT_POLL_S)
            if done:
                return task.result()
            if await request.is_disconnected():
                raise ClientGone
    finally:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    registry: Registry,
    queue: Queue,
    http: Http,
    request: Request,
    response: Response,
) -> ChatCompletionResponse:
    """The one endpoint a client needs. Chooses a worker and forwards to it,
    waiting in the queue for one when every worker for the model is busy.

    An id is minted here, or adopted from the caller's header, and every line
    this request writes in either process carries it. Only this endpoint is
    traced: membership traffic is a steady background hum rather than something
    anyone follows one message at a time.
    """
    request_id = set_request_id(request.headers.get(REQUEST_ID_HEADER))

    if req.stream:
        raise HTTPException(status_code=400, detail="streaming is not supported yet")

    with RequestTrace(request_id, req.model, registry, log) as trace:
        # Workers this request has already been sent to. A retry has to land
        # somewhere else; sending it back to the worker that just refused the
        # connection is a slower way of returning the same error.
        tried: set[str] = set()

        def choose(workers):
            available = [worker for worker in workers if worker.worker_id not in tried]
            # The counts come from the full cluster rather than `available`: they
            # are there to explain the state of the cluster, not of this retry.
            trace.record_selection(workers)
            return select(available, req.model, settings.heartbeat_timeout_s)

        unreachable: Exception | None = None

        for _ in range(MAX_ATTEMPTS):
            # A retry goes back in at the front: it already waited its turn.
            try:
                admission = await _unless_client_leaves(
                    request, queue.acquire(req.model, choose, front=bool(tried))
                )
            except ClientGone:
                log.info("client left while its request was queued")
                raise HTTPException(
                    status_code=CLIENT_CLOSED_REQUEST, detail="client closed the request"
                ) from None
            trace.record_admission(admission, retry=bool(tried))
            if admission.worker is None:
                break
            chosen = admission.worker
            tried.add(chosen.worker_id)

            try:
                upstream = await http.post(
                    f"http://{chosen.address}/v1/chat/completions",
                    json=req.model_dump(mode="json"),
                    headers={REQUEST_ID_HEADER: request_id},
                    timeout=settings.forward_timeout_s,
                )
                upstream.raise_for_status()
                # Parsed rather than relayed untouched, so a worker answering with
                # something that is not a completion is caught here and not by the
                # client. ValueError covers both a non-JSON body and a failed validation.
                completion = ChatCompletionResponse.model_validate(upstream.json())
            except httpx.TransportError as exc:
                # The worker never answered, so nothing has been generated and
                # nothing has been sent to the client: another worker can still
                # serve this request from the start. Retried because a worker
                # that died seconds ago stays eligible until the reaper notices,
                # and every request that arrives in that window would otherwise
                # fail against a cluster that is perfectly able to serve it.
                log.warning("worker %s could not be reached: %s", chosen.worker_id, exc)
                unreachable = exc
                trace.attempt_failed()
                continue
            except (httpx.HTTPError, ValueError) as exc:
                # The worker answered, badly. Not retried: a rejected request is
                # rejected everywhere, so a second attempt doubles the load to
                # arrive at the same error more slowly.
                log.warning("worker %s failed to serve a request: %s", chosen.worker_id, exc)
                raise HTTPException(
                    status_code=502,
                    detail=f"worker {chosen.worker_id} did not complete the request",
                ) from exc

            response.headers["X-Worker-Id"] = chosen.worker_id
            return completion

        if unreachable is not None:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"no worker serving model {req.model!r} could be reached "
                    f"(tried {', '.join(sorted(tried))})"
                ),
            ) from unreachable

        # Nothing was ever dispatched, so this is the cluster's own answer.
        # The same reason the log line carries, so a client chasing a 503 is
        # told what the operator can already see rather than a generic one.
        raise HTTPException(
            status_code=503,
            detail=_refusal_detail(trace.reason, req.model, trace.queue_s),
            headers=(
                {"Retry-After": str(QUEUE_FULL_RETRY_AFTER_S)}
                if trace.reason == QUEUE_FULL
                else None
            ),
        )


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
