#!/usr/bin/env bash
cd "$(dirname "$0")"
if [ -f state/poller.pid ] && kill -0 "$(cat state/poller.pid)" 2>/dev/null; then
  kill "$(cat state/poller.pid)"
  rm -f state/poller.pid
  echo "Poller stopped."
else
  rm -f state/poller.pid
  echo "Poller is not running."
fi
