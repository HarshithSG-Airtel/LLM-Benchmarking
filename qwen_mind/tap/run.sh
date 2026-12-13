#!/usr/bin/env bash
# Supervised start for the thought-tap: restarts it if it ever dies.
#   start: nohup bash tap/run.sh &
#   stop:  pkill -f 'qwen_mind/tap' ; pkill -f 'tap.server'
set -u
cd "$(dirname "$0")/.."
PY=/mnt/tmp/B0336827/LLM-Benchmarking/venv_all/bin/python
mkdir -p logs
echo "[$(date)] tap supervisor started (pid $$)" >> logs/tap.log
while true; do
  $PY -m tap.server >> logs/tap.log 2>&1
  echo "[$(date)] tap exited (code $?), restarting in 2s" >> logs/tap.log
  sleep 2
done
