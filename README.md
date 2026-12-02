# narrator

Text to audiobook-style narration. Local voice (Breeze TTS 2) or Gemini TTS; every paragraph is checked with Whisper and regenerated if it's wrong.

## Setup

Linux, NVIDIA GPU (~12 GB VRAM), [uv](https://docs.astral.sh/uv/).

```
git clone <this repo> narrator
cd narrator
./setup.sh
```

Downloads ~11 GB. Puts `narrate` in `~/.local/bin` and the `/narrate` skill in `~/.claude/skills`.

## Use

```
narrate examples/script.json -o out.mp3              # voice G (default)
narrate examples/script.json --voice Charon          # Gemini; needs GEMINI_API_KEY or --key-file
narrate design NAME "a calm Scottish woman in her 40s" --seed 3
narrate check out.wav text.txt
```

A script is a list of paragraphs: `say` (spoken text), optional `check` (what Whisper should hear, if it differs) and `dir` (tone). In Claude Code, `/narrate` writes the script for you.

Breeze TTS 2 weights are non-commercial.
