#!/usr/bin/env bash
# Live view of cluster membership. Run alongside run_local.sh in a second pane;
# this is the pane you watch while killing and restarting workers.
#
#   scripts/watch_cluster.sh          follow until Ctrl-C
#   scripts/watch_cluster.sh --once   print one snapshot and exit
set -uo pipefail
cd "$(dirname "$0")/.."

MASTER="${MASTER_URL:-http://127.0.0.1:8000}"
PYTHON="${PYTHON:-.venv/bin/python}"

render() {
  # Heartbeat age is computed against the master's own as_of, so the numbers
  # do not drift if this machine's clock disagrees with the master's.
  "$PYTHON" -c '
import json, sys

body = json.load(sys.stdin)
workers = body["workers"]
if not workers:
    print("  (no workers registered)")
for w in workers:
    print("  %-12s %-9s gen %-3d %-20s age %5.1fs  active %d" % (
        w["worker_id"], "DRAINING" if w.get("draining") else w["status"],
        w["generation"], w["address"],
        body["as_of"] - w["last_heartbeat"], w["active_requests"],
    ))
fleet = body.get("fleet", {"targets": {}, "workers": []})
for model, target in fleet["targets"].items():
    mine = [w["state"] for w in fleet["workers"] if w["model"] == model]
    print("  launched for %s: target %d, %d running, %d starting, %d draining" % (
        model, target, mine.count("RUNNING"), mine.count("STARTING"), mine.count("DRAINING"),
    ))
for q in body.get("queues", []):
    print("  queued for %s: %d waiting, oldest %.1fs" % (q["model"], q["depth"], q["oldest_wait_s"]))
'
}

snapshot() {
  echo "cluster @ $MASTER   $(date +%H:%M:%S)"
  curl -s --max-time 2 "$MASTER/cluster/workers" | render 2>/dev/null \
    || echo "  master is not answering"
}

if [[ "${1:-}" == "--once" ]]; then
  snapshot
  exit 0
fi

while true; do
  out="$(snapshot)"
  clear
  printf '%s\n' "$out"
  sleep 1
done
