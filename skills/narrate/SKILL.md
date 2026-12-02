---
name: narrate
description: Turn text (notes, articles, chapters, markdown) into audiobook-style narration MP3s with the `narrate` tool — writes a speech-ready script, generates audio with a locked voice (default G, local GPU) or Gemini Charon, and checks/retries every paragraph with Whisper. Use when the user asks to narrate, read aloud, make audio or an audiobook track from text, or to change narrator voice.
---

# Narrate

The `narrate` command (repo: `readlink -f ~/.claude/skills/narrate/../..`) does generation, checking and mixing. Your job is the **script** and reading the **report**.

## 1. Write the script

`script.json`: `{"paragraphs": [{"say": ..., "check": ..., "dir": ...}]}`

Rewrite the text for the ear, don't just copy it:
- Headings become short spoken transitions ("So, first: new tools.", "Next: the first big picture."). Point/chapter titles get "Point fifteen." style openers.
- Lists become prose sentences. Tables become one sentence per row. Brackets become asides or are dropped. No markdown, emoji, URLs, image captions.
- Abbreviations and symbols spelled out (e.g. -> for example, ~ -> about, → -> leads to).
- Numbers and years written as words in `say` ("nineteen sixty-two"); put the digit version in `check`.
- Names the model may mispronounce: spell by sound in `say` ("Doo-boh", "Lay-ven-hook"), real spelling in `check`. Only add `check` when it differs from `say`.
- Keep the meaning and wording of the source; this is a reading, not a summary. Quotations stay verbatim.
- One paragraph per entry, at most ~80 words (Breeze generates each separately; longer ones risk being cut off). Short headings (≤ 9 words) get a longer pause before them automatically.
- `dir` is a **light** tone hint ("Calm, engaged storytelling, natural rise and fall."; "A short spoken heading, clear and slightly brighter."). Heavy, dramatic directions make the voice sound forced or whispery. When unsure, leave it out.

## 2. Run

```
narrate script.json -o out/track.mp3 [--voice G|Charon|<folder>]
```

- Long jobs: run in the background and wait on the process. ~15 s of compute per paragraph on Breeze.
- Default voice is G (Breeze, local, unlimited). `--voice Charon` uses Gemini (needs `GEMINI_API_KEY` or `--key-file`; free tier ≈ 10 requests/day, each request covers up to 1100 words; never print the key).
- The wrapper runs RAM-capped (11 GB) via systemd-run, because loading models can trigger the kernel OOM killer and kill the Claude session. Don't run other big models at the same time.
- Only one Breeze run at a time on the GPU.

## 3. Read the report

It prints one line per paragraph and writes `out/track.report.json`. Exit code 1 means some paragraph still failed after all tries.
- `word mismatch`: look at `heard`. If it's only a name spelled differently, the audio is fine — improve `check` (or the sound-spelling) for next time. If words are really wrong/missing, rewrite that paragraph's `say` (simpler phrasing, split it, sound-spell the word) and rerun.
- `pace` / `silence`: usually a bad take; rerun with `--tries 6`, or shorten the paragraph.
- Tell the user what failed and what you changed. Don't claim a track is clean unless the report says so.

## Voices

`voices/<name>/voice.json`. Swapping voice = `--voice`, nothing else changes; both are loudness-matched (-21.4 LUFS).
- **G**: Breeze TTS 2, designed (no real person copied): warm mature British male, calm audiobook reader. Mid-sentence breaths are shortened automatically.
- **Charon**: Gemini `gemini-3.8-flash-tts` prebuilt voice.
- New voice: `narrate design NAME "description" --seed N` -> listen to `voices/NAME/ref.wav`; try other seeds until the user likes one. Describe a full, natural speaking voice; avoid words that push it theatrical. Don't clone real people's voices.
