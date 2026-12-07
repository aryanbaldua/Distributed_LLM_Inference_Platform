"""Shared wire contract between master, workers, and clients.

Every model here is part of an interface crossing a process boundary, so changes
ripple. Master-internal state that never leaves the process does not belong
in this file.
"""

from __future__ import annotations

from enum import Enum
from time import time
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class WorkerStatus(str, Enum):
    HEALTHY = "HEALTHY"
    UNHEALTHY = "UNHEALTHY"


# --- Worker -> Master: membership (design 3.1) -------------------------------


class RegisterRequest(BaseModel):
    worker_id: str
    address: str = Field(description="host:port the master forwards inference to")
    model: str = Field(description="exact model id served, e.g. 'Qwen/Qwen2.5-1.5B-Instruct'")
    max_concurrency: int = Field(default=3, ge=1)


class RegisterResponse(BaseModel):
    """The master owns the timing policy and hands it to the worker.

    Keeping the interval on the master side means it can never be configured
    with a timeout shorter than the interval its workers actually use.
    """

    heartbeat_interval_s: float
    heartbeat_timeout_s: float


class HeartbeatRequest(BaseModel):
    worker_id: str
    active_requests: int = Field(ge=0)
    status: WorkerStatus = WorkerStatus.HEALTHY
    gpu_utilization: float | None = Field(default=None, ge=0.0, le=1.0)
    free_vram_mb: int | None = Field(default=None, ge=0)


class HeartbeatResponse(BaseModel):
    ok: bool = True


# --- Master-internal cluster state (design 4.1) ------------------------------


class WorkerRecord(BaseModel):
    worker_id: str
    address: str
    model: str
    max_concurrency: int

    # Bumped every time a worker re-registers under an id the master already
    # knows. A restarted worker process is a new generation, which is what tells
    # "rejoined after a crash" apart from "never left" when reading the logs.
    generation: int = 1

    status: WorkerStatus = WorkerStatus.HEALTHY
    last_heartbeat: float = Field(default_factory=time)

    # Being emptied on purpose: given no new requests, while the ones it holds
    # finish. A flag beside status rather than a third status, because the two
    # answer different questions and have different owners. Status is whether
    # the worker is alive, which heartbeats and the reaper decide. Draining is
    # whether anyone still wants it, which an operator or the autoscaler
    # decides - and a heartbeat saying HEALTHY must not quietly undo that.
    draining: bool = False

    # Requests the master has dispatched here and not yet seen finish. This
    # is the number scheduling reads: it is exact and immediate, where anything
    # a worker reports is already most of a heartbeat interval out of date.
    active_requests: int = 0

    # The worker's own count, from its last heartbeat. Kept for comparison
    # against active_requests; a gap that does not close means requests are
    # being counted somewhere they are not being finished.
    reported_active_requests: int | None = None

    gpu_utilization: float | None = None
    free_vram_mb: int | None = None

    @classmethod
    def from_registration(
        cls, req: RegisterRequest, now: float | None = None, generation: int = 1
    ) -> "WorkerRecord":
        """Build a fresh record. `now` is injectable so tests never touch the clock."""
        return cls(
            worker_id=req.worker_id,
            address=req.address,
            model=req.model,
            max_concurrency=req.max_concurrency,
            generation=generation,
            last_heartbeat=time() if now is None else now,
        )

    def heartbeat_age(self, now: float | None = None) -> float:
        return (time() if now is None else now) - self.last_heartbeat


class QueueView(BaseModel):
    """Requests waiting for one model's workers to free up."""

    model: str
    depth: int
    oldest_wait_s: float


class ManagedWorkerView(BaseModel):
    """A worker the master launched itself, and where it is in its life."""

    worker_id: str
    model: str
    state: Literal["STARTING", "RUNNING", "DRAINING"]
    since: float


class ScalingBounds(BaseModel):
    """The range the autoscaler keeps a model's launched workers within."""

    min: int = Field(default=0, ge=0)
    max: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> "ScalingBounds":
        if self.min > self.max:
            raise ValueError(f"min ({self.min}) is above max ({self.max})")
        return self


class FleetView(BaseModel):
    """How many workers the master is keeping up for each model, and which."""

    targets: dict[str, int] = {}
    workers: list[ManagedWorkerView] = []
    # Models whose target the autoscaler sets, rather than a person.
    autoscaled: dict[str, ScalingBounds] = {}


class ScaleRequest(BaseModel):
    workers: int = Field(ge=0, description="how many launched workers to keep for the model")


class ClusterView(BaseModel):
    """Response for GET /cluster/workers - the operator/debug view."""

    as_of: float = Field(
        default_factory=time,
        description=(
            "Master clock when the snapshot was taken. Heartbeat age is "
            "as_of - last_heartbeat, so readers never have to trust that their "
            "own clock agrees with the master's."
        ),
    )
    workers: list[WorkerRecord]
    # Only models with someone waiting. An empty list is a cluster keeping up.
    queues: list[QueueView] = []
    fleet: FleetView = Field(default_factory=FleetView)


# --- Client -> Master: inference (design 5) ----------------------------------


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length"] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time()))
    model: str
    choices: list[ChatCompletionChoice] = Field(min_length=1)
