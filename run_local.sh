#!/usr/bin/env bash
# Hosts ClassCut Studio on this machine at http://localhost:7860 (PORT=... to change).
# Sets up .venv on first run and restarts the server if it ever crashes. Ctrl-C stops it.
set -u
cd "$(dirname "$0")"
PORT="${PORT:-7860}"
command -v ffmpeg >/dev/null || { echo "ffmpeg is required (brew install ffmpeg)"; exit 1; }
if [ ! -x .venv/bin/uvicorn ]; then
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt || exit 1
fi
[ -f .env ] && { set -a; . ./.env; set +a; }
# use the cached Whisper model once it has been downloaded, so startup needs no network
ls ~/.cache/huggingface/hub 2>/dev/null | grep -q faster-whisper && export HF_HUB_OFFLINE=1
trap 'echo; echo "ClassCut stopped."; exit 0' INT TERM
while true; do
  echo "ClassCut Studio -> http://localhost:$PORT"
  .venv/bin/uvicorn app:app --host 127.0.0.1 --port "$PORT"
  echo "Server exited; restarting in 2 s (Ctrl-C to stop)"
  sleep 2
done
