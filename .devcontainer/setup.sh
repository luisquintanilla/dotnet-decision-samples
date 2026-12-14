#!/usr/bin/env bash
# Installs Ollama and pulls the models the samples in local/ use.
set -euo pipefail

if ! command -v ollama >/dev/null; then
  sudo apt-get update -qq && sudo apt-get install -y -qq zstd >/dev/null
  curl -fsSL https://ollama.com/install.sh | sh
fi

bash .devcontainer/start-ollama.sh

ollama pull d1               # the decision model
ollama pull granite4:micro   # chat model for 02 (fast route) and 04
ollama pull granite4:tiny-h  # chat model for 02 (deep route)
