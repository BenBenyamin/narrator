"""narrate SCRIPT.json [-o OUT.mp3] [--voice G]       narrate a script, checked and retried
narrate design NAME "voice description" [--seed N]  make a new Breeze voice in voices/NAME
narrate check AUDIO TEXTFILE                        Whisper-check one audio file
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import engines
import qa

GAP, HEADING_GAP = 0.55, 0.85      # silence after a paragraph / before a short heading (<= 9 words)
SAMPLE = ("Every animal on Earth lives alongside a vast crowd of microscopic partners. For most of history we "
          "could not see them, and when we finally did, we mostly saw them as enemies. That picture has changed, "
          "slowly and then all at once.")


def units(paras, batch_words):
    """Group paragraphs into generation units: one each, or up to batch_words together (API engines)."""
    if not batch_words:
        return [[p] for p in paras]
    out, cur = [], []
    for p in paras:
        if cur and sum(len(q["say"].split()) for q in cur + [p]) > batch_words:
            out.append(cur)
            cur = []
        cur.append(p)
    return out + [cur] if cur else out


def to_mp3(audio, sr, path, lufs):
    import imageio_ffmpeg
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, audio, sr)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", f.name,
                        "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11", "-ar", "24000",
                        "-c:a", "libmp3lame", "-b:a", "64k", str(path)], check=True)


def narrate(a):
    script = json.loads(Path(a.script).read_text())
    out = Path(a.out or Path(a.script).with_suffix(".mp3"))
    tts, voice = engines.load(a.voice or script.get("voice", "G"), a.key_file)
    tries = a.tries or voice.get("tries", 4)
    groups = units(script["paragraphs"], tts.batch_words)
    pieces, report = [], []
    for i, g in enumerate(groups):
        say = "\n\n".join(p["say"] for p in g)
        check = "\n\n".join(p.get("check", p["say"]) for p in g)
        best, made = None, 0
        for t in range(tries):
            try:
                audio = tts.say(say, g[0].get("dir") if len(g) == 1 else None, seed=1 + t)
            except engines.QuotaExhausted as e:
                sys.exit(f"stopped at unit {i}: {e}; nothing saved")
            r = qa.check(audio, tts.sr, check)
            made += 1
            r.update(seed=1 + t, audio=audio)
            if best is None or (r["ok"], -r["wer"]) > (best["ok"], -best["wer"]):
                best = r
            if r["ok"]:
                break
        audio, cut = qa.fix_breaths(best["audio"], tts.sr, say) if voice.get("fix_breaths") else (best["audio"], 0)
        entry = {"unit": i, "paragraphs": len(g), "ok": best["ok"], "tries": made, "seed": best["seed"],
                 "wer": round(best["wer"], 3), "problems": best["problems"], "breaths_cut": cut,
                 "dur": round(len(audio) / tts.sr, 2)}
        if not best["ok"]:
            entry["heard"] = best["heard"]
        report.append(entry)
        print(f"  [{i + 1:2}/{len(groups)}] {'ok ' if best['ok'] else 'BAD'} tries={made} "
              f"wer={best['wer']:.0%} breaths_cut={cut} {' '.join(best['problems'])}", flush=True)
        nxt = groups[i + 1][0]["say"] if i + 1 < len(groups) else ""
        pieces += [audio, np.zeros(int(tts.sr * (HEADING_GAP if nxt and len(nxt.split()) <= 9 else GAP)), np.float32)]
    out.parent.mkdir(parents=True, exist_ok=True)
    to_mp3(np.concatenate(pieces), tts.sr, out, voice.get("loudness_lufs", -21.4))
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    bad = [e["unit"] for e in report if not e["ok"]]
    print(f"saved {out}  ({sum(e['dur'] for e in report) / 60:.1f} min, "
          f"{sum(e['tries'] - 1 for e in report)} retries, failed units: {bad or 'none'})")
    sys.exit(1 if bad else 0)


def design(a):
    vdir = engines.ROOT / "voices" / a.name
    if vdir.exists():
        sys.exit(f"{vdir} already exists")
    tts = engines.Breeze({}, vdir)
    text = Path(a.text).read_text().strip() if a.text else SAMPLE
    audio = tts.say(text, a.description, seed=a.seed, cfg=4.0)
    r = qa.check(audio, tts.sr, text)
    vdir.mkdir(parents=True)
    sf.write(vdir / "ref.wav", audio, tts.sr)
    (vdir / "ref.txt").write_text(text + "\n")
    (vdir / "voice.json").write_text(json.dumps(
        {"engine": "breeze", "ref_audio": "ref.wav", "ref_text": "ref.txt", "cfg": 2.0, "fix_breaths": True,
         "tries": 4, "loudness_lufs": -21.4, "designed_from": a.description, "design_seed": a.seed,
         "design_cfg": 4.0}, indent=1) + "\n")
    print(f"saved {vdir}/ref.wav  check: {'ok' if r['ok'] else ' '.join(r['problems'])}  -- listen before using it")


def check(a):
    audio, sr = sf.read(a.audio, dtype="float32")
    r = qa.check(audio.mean(1) if audio.ndim > 1 else audio, sr, Path(a.text).read_text())
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, indent=1))


def main():
    argv = sys.argv[1:]
    p = argparse.ArgumentParser(prog="narrate", usage=__doc__)
    if argv[:1] == ["design"]:
        p.add_argument("name")
        p.add_argument("description")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--text", help="file with the sentence(s) the voice sample reads")
        design(p.parse_args(argv[1:]))
    elif argv[:1] == ["check"]:
        p.add_argument("audio")
        p.add_argument("text")
        check(p.parse_args(argv[1:]))
    else:
        p.add_argument("script")
        p.add_argument("-o", "--out")
        p.add_argument("--voice", help="voice name in voices/ or a voice folder (default: script's, else G)")
        p.add_argument("--tries", type=int)
        p.add_argument("--key-file", help="file holding the Gemini API key (or set GEMINI_API_KEY)")
        narrate(p.parse_args(argv))


if __name__ == "__main__":
    main()
