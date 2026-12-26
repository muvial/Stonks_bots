#!/usr/bin/env bash
# Start the poller in the background (nohup) with a pidfile.
cd "$(dirname "$0")"
mkdir -p state logs
if ! python3 -c "from bolsa_bot import auth; raise SystemExit(0 if auth.is_logged_in() else 1)"; then
  echo "Not logged in: secrets/token.json has no tokens. Run 'python3 run_bot.py login' and approve it in the browser first." >&2
  exit 3
fi
if [ -f state/poller.pid ] && kill -0 "$(cat state/poller.pid)" 2>/dev/null; then
  echo "Poller already running (pid $(cat state/poller.pid))."
  exit 0
fi
INTERVAL="${1:-}"
if [ -n "$INTERVAL" ]; then
  nohup python3 run_bot.py poll --interval "$INTERVAL" >> logs/poller.log 2>&1 &
else
  nohup python3 run_bot.py poll >> logs/poller.log 2>&1 &
fi
echo $! > state/poller.pid
sleep 1
if kill -0 "$(cat state/poller.pid)" 2>/dev/null; then
  echo "Poller started (pid $(cat state/poller.pid))."
else
  echo "Poller failed to start; see logs/poller.log" >&2
  rm -f state/poller.pid
  exit 1
fi
