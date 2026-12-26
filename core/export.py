"""Replace only the voice of the lines that have a German take. Music, noise and picture stay untouched."""
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from . import config, timing
from .files import read_mono, sha, write_json
from .film import RATE, SPEECH_RATE
from .plan import load_plan
from .review import why_original
from .voice import current, load_takes, ranked


def loudness(x):
    w = RATE // 100
    y = x[:len(x) // w * w].reshape(-1, w)
    return float(np.sqrt(np.percentile(np.mean(y.astype("float64") ** 2, axis=1), 80) + 1e-12))


def export(film, approved_only=False):
    """Returns (video or None, report)."""
    plan, takes = load_plan(film), load_takes(film)
    original, _ = sf.read(str(film.audio), dtype="float64", always_2d=True)
    vocals, _ = sf.read(str(film.vocals), dtype="float64", always_2d=True)
    if len(vocals) != len(original):
        raise ValueError("Original sound and separated voice differ in length")
    voice, mask = np.zeros(len(original)), np.zeros(len(original))
    timeline, last, fade = [], 0, round(.012 * RATE)
    for s, r in zip(plan["lines"], film.analysis["segments"]):
        take = None
        if s["status"] == "approved":
            take = takes.get(s["approved"])
            if not take or not current(s, take):
                raise ValueError(f"Line {s['id']}: the approved take is missing or no longer matches the text")
        elif s["status"] == "open" and not approved_only:
            take = next(iter(ranked(s, takes)), None)
        if not take:
            timeline.append(dict(id=s["id"], used="original", reason=why_original(s, takes)))
            continue
        path = film.takes / take["id"] / "take.wav"
        if sha(path) != take["sha256"]:
            raise ValueError(f"Line {s['id']}: the audio file was modified")
        y = read_mono(path, RATE).astype("float64")
        a, b = (round(r[k] * RATE / SPEECH_RATE) for k in ("start_sample", "end_sample"))
        left = a + round((timing.MARGIN + take["lead"]) * RATE)
        right = left + len(y)
        if left < last or right > len(original):
            raise ValueError(f"Line {s['id']}: the take overlaps the previous line or the end of the film")
        last = right
        gain = min(3., loudness(vocals[a:b].mean(axis=1)) / loudness(y), .84 / np.max(np.abs(y)))
        voice[left:right] += y * gain
        mask[a:b] = 1
        lo, hi = max(0, a - fade), min(len(mask), b + fade)
        mask[lo:a] = np.maximum(mask[lo:a], np.linspace(0, 1, a - lo))
        mask[b:hi] = np.maximum(mask[b:hi], np.linspace(1, 0, hi - b))
        timeline.append(dict(id=s["id"], used="german", german=s["german"], take=take["id"], check=take.get("check"),
                             start=left / RATE, end=right / RATE, gain_db=round(20 * math.log10(gain), 2)))
    german = sum(t["used"] == "german" for t in timeline)
    kept = [f"Line {t['id']} stays original: {t['reason']}" for t in timeline if t["used"] == "original"]
    if not german:
        return None, "\n".join(["No video was made, because no line has a German take.", *kept])
    mix = original - vocals * mask[:, None] + voice[:, None]
    scale = min(1., .89 / max(float(np.max(np.abs(resample_poly(c, 4, 1)))) for c in mix.T))
    source = Path(film.project["source"]["path"])
    if not source.is_file() or sha(source) != film.project["source"]["sha256"]:
        raise FileNotFoundError(f"The original video was moved or changed: {source}. Run the workflow from the start.")
    name = f"{source.stem}_DE_{time.strftime('%Y%m%d-%H%M%S')}"
    dest, wav = film.folder / f"{name}.mp4", film.folder / "mix.tmp.wav"
    try:
        sf.write(str(wav), mix * scale, RATE, subtype="PCM_24")
        subprocess.run([str(config.tool("ffmpeg")), "-v", "error", "-nostdin", "-y", "-i", str(source), "-i", str(wav),
            "-map", f"0:{film.project['media']['video_stream']}", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-metadata:s:a:0", "language=deu", "-movflags", "+faststart", str(dest)], check=True, timeout=600)
    finally:
        wav.unlink(missing_ok=True)
    write_json(film.folder / f"{name}.json", dict(scale=scale, timeline=timeline))
    return dest, "\n".join([f"Video: {dest}", f"German: {german} of {len(timeline)} lines", *kept])
