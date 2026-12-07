"""Starting and stopping worker processes on the master's behalf.

Only the mechanics live here: how a worker is started, how it is stopped, and
how to tell it has died. Which workers should exist is the fleet's business,
and how many is the autoscaler's. Kept that narrow so a launcher for workers
on other machines - over SSH, in containers - is a second class with the same
three methods, and nothing above it changes.
"""

from __future__ import annotations

import asyncio
import os
import socket
import sys
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from common.logging import get_logger

log = get_logger("master.launcher")

REPO_ROOT = Path(__file__).resolve().parent.parent

# How long a worker is given to exit after being asked before it is killed.
# uvicorn finishes the requests it holds on SIGTERM, but a drained worker
# holds none, so this only matters for one that is wedged.
STOP_GRACE_S = 5.0


class WorkerLauncher(Protocol):
    async def start(self, worker_id: str, model: str) -> object:
        """Start a worker. Returns a handle the other two methods take."""

    async def stop(self, handle: object) -> None:
        """Stop a worker, waiting until it has gone."""

    def exited(self, handle: object) -> bool:
        """Whether the worker has stopped without being asked to."""


class LocalProcessLauncher:
    """Workers as child processes of the master, on this machine.

    Each gets its own port from a fixed range and is pointed back at this
    master, the same way `scripts/run_local.sh` starts them by hand. Their
    output goes to the master's own terminal, so a launched worker's lines
    appear alongside everything else.
    """

    def __init__(
        self,
        master_url: str,
        ports: range,
        backend: str = "mock",
    ) -> None:
        self._master_url = master_url
        self._ports = ports
        self._backend = backend
        self._in_use: dict[int, asyncio.subprocess.Process] = {}

    async def start(self, worker_id: str, model: str) -> asyncio.subprocess.Process:
        port = self._free_port()
        env = {
            **os.environ,
            "WORKER_WORKER_ID": worker_id,
            "WORKER_PORT": str(port),
            "WORKER_MODEL": model,
            "WORKER_BACKEND": self._backend,
            "WORKER_MASTER_URL": self._master_url,
        }
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "worker.main", cwd=REPO_ROOT, env=env
        )
        self._in_use[port] = process
        log.info("started %s on port %d (pid %d)", worker_id, port, process.pid)
        return process

    async def stop(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), STOP_GRACE_S)
            except TimeoutError:
                process.kill()
                await process.wait()
        else:
            # Already gone, but still waited on: a child nobody waits for stays
            # in the process table as a zombie for as long as the master runs.
            await process.wait()
        self._in_use = {port: p for port, p in self._in_use.items() if p is not process}

    def exited(self, process: asyncio.subprocess.Process) -> bool:
        return process.returncode is not None

    def _free_port(self) -> int:
        """The lowest port in range that neither we nor anything else is using.

        Checked by binding, because the range is only a convention: a worker
        someone started by hand, or an unrelated program, may already be there,
        and a worker that cannot bind exits before it ever registers.
        """
        for port in self._ports:
            if port in self._in_use:
                continue
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                with suppress(OSError):
                    probe.bind(("0.0.0.0", port))
                    return port
        raise RuntimeError(f"no free port in {self._ports.start}-{self._ports.stop - 1}")
