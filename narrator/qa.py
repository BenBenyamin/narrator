"""Quality check: transcribe with Whisper and compare to the intended text; shorten mid-sentence breaths."""
import difflib
import re

import jiwer
import numpy as np
import soxr

_asr = None


def whisper():
    global _asr
    if _asr is None:
        import torch
        from transformers import pipeline
        _asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3",
                        torch_dtype=torch.float16, device="cuda:0")
    return _asr


def _to16k(audio, sr):
    return {"raw": soxr.resample(audio, sr, 16000).astype(np.float32), "sampling_rate": 16000}


def _num(m):
    from num2words import num2words
    return " " + num2words(int(m.group(0))) + " "


def norm(t):
    # acronyms are spoken letter by letter: "rRNA", "DNA", "R-R-N-A" all become "r r n a" / "d n a"
    t = re.sub(r"\b[a-z]?[A-Z]{2,}s?\b", lambda m: " ".join(m.group(0)), t)
    t = re.sub(r"\d+", _num, t.replace(",", ""))
    t = t.lower().replace("—", " ").replace("-", " ")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def fuzzy(ref, hyp, cutoff=0.7):
    """Swap a heard word for a near-identical script word, so Whisper's spelling of names isn't an error."""
    vocab = set(ref.split())
    out = []
    for w in hyp.split():
        if w not in vocab and len(w) >= 4:
            m = difflib.get_close_matches(w, vocab, n=1, cutoff=cutoff)
            w = m[0] if m else w
        out.append(w)
    return " ".join(out)


def _rms_db(audio, sr, frame, ref):
    n = int(sr * frame)
    r = np.sqrt((audio[: len(audio) // n * n].reshape(-1, n) ** 2).mean(1)) + 1e-9
    return 20 * np.log10(r / ref(r))


def longest_silence(audio, sr, db=-45, frame=0.05):
    if len(audio) < int(sr * frame):
        return 0.0
    best = run = 0
    for q in _rms_db(audio, sr, frame, np.max) < db:
        run = run + 1 if q else 0
        best = max(best, run)
    return best * frame


def check(audio, sr, text, max_wer=0.12, sec_per_word=(0.25, 0.55), max_gap=2.5):
    dur = len(audio) / sr
    heard = whisper()(_to16k(audio, sr), return_timestamps=True,
                      generate_kwargs={"language": "en", "task": "transcribe"})["text"]
    ref = norm(text)
    wer = jiwer.wer(ref, fuzzy(ref, norm(heard))) if ref else 0.0
    words = len(ref.split()) or 1
    spw, gap = dur / words, longest_silence(audio, sr)
    problems = []
    if wer > max_wer:
        problems.append(f"word mismatch {wer:.0%}")
    if words >= 12 and not sec_per_word[0] <= spw <= sec_per_word[1]:
        problems.append(f"pace {spw:.2f}s/word")
    if gap > max_gap:
        problems.append(f"silence {gap:.1f}s")
    if (np.abs(audio) >= 0.999).sum() > 0.0005 * len(audio):   # a few full-scale peaks are fine
        problems.append("clipping")
    return {"ok": not problems, "wer": wer, "sec_per_word": spw, "max_gap": gap, "dur": dur,
            "problems": problems, "heard": heard.strip()}


def _pauses(a, sr, db=-28, frame=0.02, minlen=0.15):
    q = _rms_db(a, sr, frame, lambda r: np.percentile(r, 95)) < db
    out, i = [], 0
    while i < len(q):
        if not q[i]:
            i += 1
            continue
        j = i
        while j < len(q) and q[j]:
            j += 1
        if (j - i) * frame >= minlen and i > 0 and j < len(q):
            out.append((i * frame, j * frame))
        i = j
    return out


def fix_breaths(a, sr, text, keep=0.08):
    """Shorten pauses that don't follow , . : ; ? ! in the script text to `keep` seconds."""
    script = text.split()
    words = whisper()(_to16k(a, sr), return_timestamps="word", generate_kwargs={"language": "en"})["chunks"]
    cuts = []
    for s, e in _pauses(a, sr):
        n = sum(1 for w in words if (w["timestamp"][0] or 0) <= (s + e) / 2)
        # map by word count onto the script; Whisper times run late, so allow one word of slack
        before = [script[k] for k in (n - 1, n - 2, n) if 0 <= k < len(script)]
        if before and not any(w[-1:] in ".,:;?!" for w in before):
            cuts.append((s, e))
    out, pos, half = [], 0, int(keep * sr / 2)
    for s, e in cuts:
        mid = (int(s * sr) + int(e * sr)) // 2
        out.append(a[pos: mid - half])
        pos = mid + half
    out.append(a[pos:])
    return np.concatenate(out), len(cuts)


def trim_tail(a, sr):
    """Gemini ends clips with a short loud burst after a brief silence: cut at the last quiet
    20 ms window in the final second, with a 50 ms fade."""
    step = sr // 50
    for i in range(len(a) - step, max(0, len(a) - sr), -step):
        if np.sqrt((a[i:i + step] ** 2).mean()) < 60 / 32768:
            cut = i + step
            if len(a) - cut < int(0.05 * sr):
                return a
            a = a[:cut].copy()
            f = int(0.05 * sr)
            a[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
            return a
    return a


def trim_lead(a, sr, prefix):
    """Cut the style instruction if the model read it aloud before the text."""
    p = norm(prefix).split()
    words = whisper()(_to16k(a, sr), return_timestamps="word", generate_kwargs={"language": "en"})["chunks"]
    heard = [norm(w["text"]) for w in words]
    if len(heard) <= len(p) or jiwer.wer(" ".join(p), " ".join(heard[:len(p)])) > 0.3:
        return a
    start = words[len(p)]["timestamp"][0] or 0.0
    return a[max(0, int((start - 0.05) * sr)):]
