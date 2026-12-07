"""Send steady load at the master and print, once a second, what happened to it
and what the cluster looked like. Made for watching the autoscaler: run it
against scripts/run_autoscale.sh and the worker count follows the load up, and
then - once it stops - back down.

    .venv/bin/python scripts/load.py                    6 a second for 40s, then watch 40s
    .venv/bin/python scripts/load.py --rate 10 --seconds 60 --quiet 60
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from collections import Counter, defaultdict

import httpx


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--master", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="mock-model")
    parser.add_argument("--rate", type=float, default=6.0, help="requests per second")
    parser.add_argument("--seconds", type=int, default=40, help="how long to send for")
    parser.add_argument("--quiet", type=int, default=40, help="how long to keep watching after")
    args = parser.parse_args()

    statuses: dict[int, Counter] = defaultdict(Counter)
    latencies: dict[int, list[float]] = defaultdict(list)
    started = time.perf_counter()

    async with httpx.AsyncClient(base_url=args.master, timeout=120) as http:

        async def one() -> None:
            sent_at = time.perf_counter()
            try:
                response = await http.post(
                    "/v1/chat/completions",
                    json={"model": args.model, "messages": [{"role": "user", "content": "hi"}]},
                )
                status = response.status_code
            except httpx.HTTPError:
                status = 0
            second = int(time.perf_counter() - started)
            statuses[second][status] += 1
            latencies[second].append(time.perf_counter() - sent_at)

        async def send() -> None:
            # Fired on a fixed schedule rather than one after another, so a slow
            # cluster gets more requests piling up, the way real traffic does.
            requests = []
            for i in range(int(args.rate * args.seconds)):
                await asyncio.sleep(max(0.0, started + i / args.rate - time.perf_counter()))
                requests.append(asyncio.create_task(one()))
            await asyncio.gather(*requests)

        sender = asyncio.create_task(send())
        print(" t   phase  done  ok  503  p50     workers (+starting -draining)  queued  target")
        for second in range(args.seconds + args.quiet):
            await asyncio.sleep(max(0.0, started + second + 1 - time.perf_counter()))
            print(f"{second + 1:>3}s {'load ' if second < args.seconds else 'quiet'}"
                  f"  {report(statuses[second], latencies[second])}  {await cluster(http, args.model)}")
        await sender


def report(statuses: Counter, latencies: list[float]) -> str:
    p50 = f"{statistics.median(latencies):5.2f}s" if latencies else "    - "
    return f"{sum(statuses.values()):>4} {statuses[200]:>3}  {statuses[503]:>3}  {p50}"


async def cluster(http: httpx.AsyncClient, model: str) -> str:
    try:
        view = (await http.get("/cluster/workers", timeout=2)).json()
    except httpx.HTTPError:
        return "master not answering"
    serving = [w for w in view["workers"] if w["model"] == model and w["status"] == "HEALTHY"]
    draining = sum(w["draining"] for w in serving)
    starting = sum(
        w["state"] == "STARTING" for w in view["fleet"]["workers"] if w["model"] == model
    )
    queued = sum(q["depth"] for q in view["queues"] if q["model"] == model)
    target = view["fleet"]["targets"].get(model, "-")
    workers = f"{len(serving) - draining} (+{starting} -{draining})"
    return f"{workers:<31}  {queued:>6}  {target:>6}"


if __name__ == "__main__":
    asyncio.run(main())
