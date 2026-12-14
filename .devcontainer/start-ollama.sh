#!/usr/bin/env bash
# Starts the Ollama server in the background, if it isn't running, and waits until it answers.
set -euo pipefail

if ! curl -fs http://localhost:11434/api/version >/dev/null; then
  setsid nohup ollama serve >/tmp/ollama.log 2>&1 < /dev/null &
fi

for _ in $(seq 1 60); do
  curl -fs http://localhost:11434/api/version >/dev/null && exit 0
  sleep 1
done

echo "Ollama didn't start. See /tmp/ollama.log." >&2
exit 1
