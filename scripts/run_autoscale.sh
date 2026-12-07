#!/usr/bin/env bash
# A master that scales its own mock workers between 1 and 6 with demand. No
# workers are started by hand: the one that appears is the autoscaler's floor.
# Drive it from a second pane with:
#
#   .venv/bin/python scripts/load.py
#
# Each worker takes two requests at a time, two seconds each, so it can serve
# one request a second. Scale-down waits 20s of quiet rather than the default
# 30s, to keep the demo short. Ctrl-C stops the master and every worker it
# started.
set -euo pipefail
cd "$(dirname "$0")/.."

source .venv/bin/activate

export MASTER_AUTOSCALE='{"mock-model": {"min": 1, "max": 6}}'
export MASTER_AUTOSCALE_DOWN_AFTER_S=20
export WORKER_MAX_CONCURRENCY=2
export WORKER_MOCK_DELAY_S=2.0

echo "master :8000, autoscaling mock-model 1-6 workers   (Ctrl-C to stop)"
exec python -m master.main
