#!/usr/bin/env bash
# Supervisor: keep "python3 run_bot.py poll" running. Restarts it whenever it exits
# (crash, watchdog os._exit, kill) with a short backoff. Logs to logs/poller.log.
# Environment is inherited by the child.
# Stop it with ./stop_poller.sh (SIGTERM makes it stop the child and exit).
cd "$(dirname "$0")"
mkdir -p state logs

BACKOFF_MIN=3
BACKOFF_MAX=30
HEALTHY_RUN_S=120   # a child that ran at least this long resets the backoff

child=""
stopping=0

log() { echo "$(date '+%Y-%m-%dT%H:%M:%S%z') supervisor[$$]: $*" >> logs/poller.log; }

on_term() {
  stopping=1
  log "stop requested"
  if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
    kill -TERM "$child" 2>/dev/null
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "$child" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "$child" 2>/dev/null
  fi
  rm -f state/poller.pid
  [ "$(cat state/supervisor.pid 2>/dev/null)" = "$$" ] && rm -f state/supervisor.pid
  log "stopped"
  exit 0
}
trap on_term TERM INT HUP

echo $$ > state/supervisor.pid
log "started"

backoff=$BACKOFF_MIN
INTERVAL="${1:-}"
while [ "$stopping" -eq 0 ]; do
  started=$(date +%s)
  if [ -n "$INTERVAL" ]; then
    python3 run_bot.py poll --interval "$INTERVAL" >> logs/poller.log 2>&1 &
  else
    python3 run_bot.py poll >> logs/poller.log 2>&1 &
  fi
  child=$!
  echo "$child" > state/poller.pid
  log "poller started (pid $child)"
  wait "$child"
  rc=$?
  # wait returns >128 when interrupted by our trap; loop until the child is really gone
  while kill -0 "$child" 2>/dev/null && [ "$stopping" -eq 0 ]; do
    wait "$child"
    rc=$?
  done
  [ "$stopping" -eq 1 ] && break
  rm -f state/poller.pid
  ran=$(( $(date +%s) - started ))
  if [ "$rc" -eq 3 ]; then
    # Not logged in (token file missing). Keep trying slowly until login succeeds.
    delay=60
  else
    if [ "$ran" -ge "$HEALTHY_RUN_S" ]; then backoff=$BACKOFF_MIN; fi
    delay=$backoff
    backoff=$(( backoff * 2 ))
    [ "$backoff" -gt "$BACKOFF_MAX" ] && backoff=$BACKOFF_MAX
  fi
  log "poller (pid $child) exited rc=$rc after ${ran}s; restarting in ${delay}s"
  # interruptible sleep
  sleep "$delay" &
  wait $!
done
