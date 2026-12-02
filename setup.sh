#!/bin/bash
# One-time setup: Python env, Breeze TTS 2 code + weights, Whisper, and links for the CLI and Claude Code skill.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
BREEZE_COMMIT=a43d19e718b322e1cb3b2aa66f6d37d7945f4b21

[ -d vendor/breeze-tts ] || git clone -q https://github.com/breezeblue-ai/breeze-tts vendor/breeze-tts
git -C vendor/breeze-tts checkout -q "$BREEZE_COMMIT"

uv venv -q --allow-existing --python 3.12 .venv
uv pip install -q --python .venv/bin/python --torch-backend cu128 \
  -r vendor/breeze-tts/requirements.txt -r requirements.txt

.venv/bin/hf download BreezeBlue/breeze-tts-2 --local-dir weights/breeze-tts-2 >/dev/null
.venv/bin/hf download openai/whisper-large-v3 --include "*.json" "*.txt" "model.safetensors" >/dev/null

mkdir -p ~/.local/bin ~/.claude/skills
ln -sfn "$PWD/narrate" ~/.local/bin/narrate
ln -sfn "$PWD/skills/narrate" ~/.claude/skills/narrate
echo "done: try  narrate examples/script.json"
