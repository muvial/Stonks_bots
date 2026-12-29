#!/usr/bin/env bash
# Stop the supervisor and its poller child (also stops a legacy unsupervised poller).
cd "$(dirname "$0")"
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
stopped_any=0
if alive state/supervisor.pid; then
  sup=$(cat state/supervisor.pid)
  kill -TERM "$sup" 2>/dev/null
  for _ in $(seq 1 20); do kill -0 "$sup" 2>/dev/null || break; sleep 0.5; done
  kill -KILL "$sup" 2>/dev/null
  stopped_any=1
fi
rm -f state/supervisor.pid
if alive state/poller.pid; then
  pid=$(cat state/poller.pid)
  # Only kill it if it really is our poller (guard against pid reuse).
  if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "run_bot.py poll"; then
    kill -TERM "$pid" 2>/dev/null
    for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -KILL "$pid" 2>/dev/null
    stopped_any=1
  fi
fi
rm -f state/poller.pid
if [ "$stopped_any" -eq 1 ]; then echo "Poller stopped."; else echo "Poller is not running."; fi
