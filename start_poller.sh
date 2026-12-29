#!/usr/bin/env bash
# Start the supervised poller in the background (nohup) with pidfiles.
# state/supervisor.pid = supervisor loop, state/poller.pid = current poller child.
cd "$(dirname "$0")"
mkdir -p state logs
if ! python3 -c "from bolsa_bot import auth; raise SystemExit(0 if auth.is_logged_in() else 1)"; then
  echo "Not logged in: secrets/token.json has no tokens. Run 'python3 run_bot.py login' and approve it in the browser first." >&2
  exit 3
fi
if [ -f state/supervisor.pid ] && kill -0 "$(cat state/supervisor.pid)" 2>/dev/null; then
  echo "Supervisor already running (pid $(cat state/supervisor.pid))."
  exit 0
fi
if [ -f state/poller.pid ] && kill -0 "$(cat state/poller.pid)" 2>/dev/null; then
  echo "An unsupervised poller is still running (pid $(cat state/poller.pid)). Run ./stop_poller.sh first."
  exit 0
fi
INTERVAL="${1:-}"
# setsid: own process group, detached from the launching shell.
if [ -n "$INTERVAL" ]; then
  setsid nohup ./supervise.sh "$INTERVAL" >> logs/poller.log 2>&1 < /dev/null &
else
  setsid nohup ./supervise.sh >> logs/poller.log 2>&1 < /dev/null &
fi
echo $! > state/supervisor.pid
sleep 2
if kill -0 "$(cat state/supervisor.pid)" 2>/dev/null; then
  echo "Supervisor started (pid $(cat state/supervisor.pid)); poller pid $(cat state/poller.pid 2>/dev/null || echo '?')."
else
  echo "Supervisor failed to start; see logs/poller.log" >&2
  rm -f state/supervisor.pid
  exit 1
fi
