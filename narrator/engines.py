"""Speech engines. voices/<name>/voice.json says which one a voice uses."""
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class Breeze:
    """Breeze TTS 2, local GPU (~8 GB VRAM). With ref audio: clone that voice; without: design from `direction`."""
    batch_words = 0           # one paragraph per generation

    def __init__(self, voice, vdir):
        sys.path.insert(0, str(ROOT / "vendor" / "breeze-tts"))
        from breeze_infer.runtime import load_runtime, resolve_device, set_all_seeds, update_generation_config_for_breeze
        from breeze_infer.templates import get_template, prepare_inputs, select_template_name
        from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
        self._seed, self._prep, self._tpl, self._sel = set_all_seeds, prepare_inputs, get_template, select_template_name
        self.voice = voice
        self.ref = None
        if voice.get("ref_audio"):
            self.ref = (str(vdir / voice["ref_audio"]), (vdir / voice["ref_text"]).read_text().strip())
        self.tok, self.model, self.atok = load_runtime(ROOT / "weights" / "breeze-tts-2", device=resolve_device(),
                                                       attn_implementation="eager")
        update_generation_config_for_breeze(self.model)
        self.rt = FastBreezeStreamingRuntime(
            self.model, self.atok,
            FastStreamingConfig(max_new_tokens=1500, max_seq_len=2048, repetition_penalty=1.1), tokenizer=self.tok)
        self.sr = self.rt.sample_rate

    def say(self, text, direction=None, seed=1, cfg=None):
        req = {"id": "r", "text": text, "speaker": "S0"}
        if self.ref:
            req["ref_audio_path"], req["ref_text"] = self.ref
        if direction:
            req["instruction"] = direction
        self._seed(seed)
        inp = self._prep(self.tok, self.atok, self.model, [req], self._tpl(self._sel(req)),
                         guidance_scale=cfg or self.voice.get("cfg", 2.0), guidance_scale_ref=None, guidance_scale_ins=None)
        return np.concatenate([c.audio for c in self.rt.iter_audio_chunks(inp, request_id="r", seed=seed)]).astype(np.float32)


class QuotaExhausted(Exception):
    pass


class Gemini:
    """Gemini TTS over the API. Paragraphs are sent together, up to max_words per request."""
    sr = 24000
    pause = 21                # seconds between requests (free tier: 3 per minute)

    def __init__(self, voice, vdir, key):
        self.voice, self.key, self._last = voice, key, 0.0
        self.batch_words = voice.get("max_words", 1100)

    def say(self, text, direction=None, seed=1):
        time.sleep(max(0.0, self._last + self.pause - time.time()))
        v = self.voice
        body = {"contents": [{"parts": [{"text": v["style"] + "\n\n" + text}]}],
                "generationConfig": {"responseModalities": ["AUDIO"],
                                     "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": v["voice"]}}}}}
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{v['model']}:generateContent",
            data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    data = json.load(r)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")
                if e.code == 429 and ("PerDay" in msg or "per day" in msg.lower()):
                    raise QuotaExhausted("daily quota used up")
                if e.code in (429, 500, 503) and attempt < 3:
                    time.sleep(30 * (attempt + 1))
                    continue
                raise SystemExit(f"Gemini API error {e.code}: {msg[:400]}")
        self._last = time.time()
        pcm = base64.b64decode(data["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
        import qa
        audio = qa.trim_tail(np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768, self.sr)
        return qa.trim_lead(audio, self.sr, v["style"])


def load(voice_arg, key_file=None):
    vdir = Path(voice_arg) if Path(voice_arg).is_dir() else ROOT / "voices" / voice_arg
    voice = json.loads((vdir / "voice.json").read_text())
    if voice["engine"] == "breeze":
        return Breeze(voice, vdir), voice
    if voice["engine"] == "gemini":
        import os
        key = os.environ.get("GEMINI_API_KEY") or (Path(key_file).read_text().strip() if key_file else None)
        if not key:
            raise SystemExit("Gemini voice: set GEMINI_API_KEY or pass --key-file")
        return Gemini(voice, vdir, key), voice
    raise SystemExit(f"unknown engine {voice['engine']}")
