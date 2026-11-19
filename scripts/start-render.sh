#!/usr/bin/env bash
set -e

cleanup() {
  if [ -n "${PYTHON_PID:-}" ]; then
    kill "$PYTHON_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd /app/python_ai
PORT=8000 python inference_server.py &
PYTHON_PID=$!

for _ in $(seq 1 120); do
  if curl --fail --silent http://127.0.0.1:8000/health >/dev/null; then
    break
  fi
  sleep 1
done

cd /app
exec node dist/server.cjs
