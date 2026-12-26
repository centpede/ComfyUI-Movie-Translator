"""Replace only the voice of the lines that have a German take. Music, noise and picture stay untouched."""
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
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


BLOCK = 30 * RATE        # a long film is mixed in pieces, so memory use stays small
CEILING = .999           # the sum may be as loud as the original file, but never clip
VOICE_CEILING = .84
REACH = round(.040 * RATE)      # the level is lowered this long before and after a peak, so it cannot be heard as a jump


def mixed(film, voice, mask, start, stop):
    """Original sound minus the separated voice of the dubbed lines plus the German voice."""
    original, _ = sf.read(str(film.audio), start=start, stop=stop, dtype="float64", always_2d=True)
    vocals, _ = sf.read(str(film.vocals), start=start, stop=stop, dtype="float64", always_2d=True)
    return original - vocals * mask[start:stop, None] + voice[start:stop, None]


def headroom(peaks, ceiling, reach):
    """Gain below 1 only around samples above the ceiling, with smooth transitions. Everything else stays at exactly 1."""
    gain = np.minimum(1., ceiling / np.maximum(peaks, 1e-9))
    if gain.min() >= 1:
        return gain
    gain = minimum_filter1d(gain, 2 * reach + 1, mode="nearest")
    for _ in range(2):
        gain = uniform_filter1d(gain, 2 * (reach // 2) + 1, mode="nearest")
    return np.minimum(gain, 1.)


def level(film, voice, mask):
    """Gain curve for the whole film. Only the moments that would clip are lowered, not the film."""
    n, out = len(voice), np.ones(len(voice), "float32")
    for start in range(0, n, BLOCK):
        stop = min(n, start + BLOCK)
        lo, hi = max(0, start - 3 * REACH), min(n, stop + 3 * REACH)
        peaks = np.abs(mixed(film, voice, mask, lo, hi)).max(axis=1)
        out[start:stop] = headroom(peaks, CEILING, REACH)[start - lo:stop - lo]
    return out


def export(film, approved_only=False):
    """Returns (video or None, report)."""
    plan, takes = load_plan(film), load_takes(film)
    length = sf.info(str(film.audio)).frames
    if sf.info(str(film.vocals)).frames != length:
        raise ValueError("Original sound and separated voice differ in length")
    voice, mask = np.zeros(length, "float32"), np.zeros(length, "float32")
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
        if left < last or right > length:
            raise ValueError(f"Line {s['id']}: the take overlaps the previous line or the end of the film")
        last = right
        spoken = sf.read(str(film.vocals), start=a, stop=b, dtype="float64", always_2d=True)[0].mean(axis=1)
        # As loud as the original voice. Single peaks are lowered by up to 6 dB instead of making the whole line quieter.
        gain = min(3., loudness(spoken) / loudness(y), 2 * VOICE_CEILING / np.max(np.abs(y)))
        y = y * gain
        voice[left:right] += y * headroom(np.abs(y), VOICE_CEILING, round(.005 * RATE))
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
    source = Path(film.project["source"]["path"])
    if not source.is_file() or sha(source) != film.project["source"]["sha256"]:
        raise FileNotFoundError(f"The original video was moved or changed: {source}. Run the workflow from the start.")
    name = f"{source.stem}_DE_{time.strftime('%Y%m%d-%H%M%S')}"
    dest, wav = film.folder / f"{name}.mp4", film.folder / "mix.tmp.wav"
    try:
        curve = level(film, voice, mask)
        with sf.SoundFile(str(wav), "w", samplerate=RATE, channels=2, subtype="PCM_24", format="WAV") as out:
            for start in range(0, length, BLOCK):
                stop = min(length, start + BLOCK)
                out.write(mixed(film, voice, mask, start, stop) * curve[start:stop, None])
        subprocess.run([str(config.tool("ffmpeg")), "-v", "error", "-nostdin", "-y", "-i", str(source), "-i", str(wav),
            "-map", f"0:{film.project['media']['video_stream']}", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-metadata:s:a:0", "language=deu", "-movflags", "+faststart", str(dest)], check=True, timeout=3600)
    finally:
        wav.unlink(missing_ok=True)
    write_json(film.folder / f"{name}.json", dict(lowest_level_db=round(20 * math.log10(float(curve.min())), 2), lowered_seconds=round(float(np.mean(curve < .999)) * film.seconds, 1), timeline=timeline))
    return dest, "\n".join([f"Video: {dest}", f"German: {german} of {len(timeline)} lines", *kept])
