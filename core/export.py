"""Replace only the voice of the lines that have a German take. Music, noise and picture stay untouched."""
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt
import soundfile as sf

from . import config, timing
from .files import read_mono, sha, write_json
from .film import RATE, SPEECH_RATE
from .plan import load_plan
from .review import why_original
from .voice import current, load_takes, ranked


_LOW = butter(2, 60, "highpass", fs=RATE, output="sos")
_HIGH = butter(1, 1500, "highpass", fs=RATE, output="sos")


def loudness(x):
    """Typical level of the spoken parts in dB. Neither a pause nor a single stressed word may decide for the whole line."""
    x = sosfilt(_LOW, x)
    x = x + .58 * sosfilt(_HIGH, x)         # close to the K weighting of broadcast loudness meters
    w = min(len(x), RATE // 20)
    power = np.mean(x[:len(x) // w * w].reshape(-1, w) ** 2, axis=1)
    power = 10 * np.log10(power + 1e-10)
    return float(np.mean(power[power >= np.percentile(power, 95) - 20]))


def targets(lines, raised=None):
    """Wanted level of every line from (speaker, start, voice, background). It follows the original voice, but neither a
    speaker nor a scene jumps from line to line, whispering stays understandable, and nobody gets lost in the background.
    raised: how many semitones every line is above the usual pitch of its speaker, or None."""
    out, film = [], float(np.median([v for _, _, v, _ in lines])) if lines else 0.
    floor = film - QUIET
    for (speaker, start, voice, background), higher in zip(lines, raised or [None] * len(lines)):
        near = [(math.exp(-abs(t - start) / NEAR), s, v, b) for s, t, v, b in lines if abs(t - start) < 3 * NEAR]
        everyone = sum(w * v for w, _, v, _ in near) / sum(w for w, *_ in near)
        own = [(w, v) for w, s, v, _ in near if s == speaker]
        # Someone with one or two lines in a scene has no usual level of their own, so the scene counts as well.
        usual = (sum(w * v for w, v in own) + SCENE * everyone) / (sum(w for w, _ in own) + SCENE)
        stress = max(-MAX_STRESS, min(MAX_STRESS, voice - usual))
        level = film + SCENES * (usual - film) + EXPRESSION * stress
        # A shout must stay a shout. It is louder and also higher, a line that is only louder may be a matter of recording.
        # Compared with the other lines of the scene, because a shout raises its own average.
        others = [(w, v) for w, _, v, _ in near]
        others.remove((1., voice))
        if others and (higher or 0) >= HIGHER:
            calm = sum(w * v for w, v in others) / sum(w for w, _ in others)
            level += SHOUTING * max(0., min(MAX_STRESS, voice - calm) - SHOUT)
        level += max(0., floor - level) / 2
        # Music swells and fades between two lines. The whole scene is raised, not each line on its own.
        music = max(sum(w * b for w, *_, b in near) / sum(w for w, *_ in near), background - SWELL)
        out.append(max(level, min(music + CLEAR, level + MAX_LIFT)))
    return out


def level_voice(y, target):
    """Bring a take to the wanted level. Single peaks are lowered by up to 6 dB instead of making the line quieter."""
    gain, most = 1., min(6., 2 * VOICE_CEILING / np.max(np.abs(y)))
    for _ in range(3):                      # lowering peaks costs a little loudness, so measure again
        out = y * gain
        out = out * headroom(np.abs(out), VOICE_CEILING, round(.005 * RATE))
        gain = min(most, gain * 10 ** ((target - loudness(out)) / 20))
    out = y * gain
    return out * headroom(np.abs(out), VOICE_CEILING, round(.005 * RATE)), gain


BLOCK = 30 * RATE        # a long film is mixed in pieces, so memory use stays small
CEILING = .999           # the sum may be as loud as the original file, but never clip
VOICE_CEILING = .84
OVERLAP = round(.7 * RATE)      # very short lines may overlap their neighbors, more would be a mistake
NEAR, EXPRESSION = 8., .3       # seconds that count as the same moment, and how much of a difference between lines remains
HIGHER, SHOUT, SHOUTING = 4., 3., .6     # a shout: semitones above the usual pitch and dB above the scene, and how much of the rest is kept in addition
SCENE, MAX_STRESS = 2., 8.      # weight of the other voices of a scene, and dB from which a line counts as mismeasured
SCENES = .5              # how much of the difference between loud and quiet scenes remains
QUIET = 6.               # dB below the usual level of the film, from there on whispering is raised by half
CLEAR, SWELL, MAX_LIFT = 4., 1., 8.      # dB above the background, how much less in a short swell, and how far a line may be raised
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
    timeline, chosen, levels, raised, last, fade = [], [], [], [], 0, round(.012 * RATE)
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
        a, b = (round(r[k] * RATE / SPEECH_RATE) for k in ("start_sample", "end_sample"))
        sound, spoken = (sf.read(str(p), start=a, stop=b, dtype="float64", always_2d=True)[0].mean(axis=1) for p in (film.audio, film.vocals))
        chosen.append((s, take, path, a, b))
        levels.append((s["speaker"], r["start"], loudness(spoken), loudness(sound - spoken)))
        height = timing.pitch(spoken, RATE)
        raised.append(None if height is None or take.get("speaker_pitch") is None else height - take["speaker_pitch"])
        timeline.append(None)
    for (s, take, path, a, b), target in zip(chosen, targets(levels, raised)):
        y = read_mono(path, RATE).astype("float64")
        left = a + round((timing.MARGIN + take["lead"]) * RATE)
        right = left + len(y)
        if left < max(0, last - OVERLAP) or right > length:
            raise ValueError(f"Line {s['id']}: the take overlaps the previous line or the end of the film")
        last = max(last, right)
        y, gain = level_voice(y, target)
        voice[left:right] += y
        mask[a:b] = 1
        lo, hi = max(0, a - fade), min(len(mask), b + fade)
        mask[lo:a] = np.maximum(mask[lo:a], np.linspace(0, 1, a - lo))
        mask[b:hi] = np.maximum(mask[b:hi], np.linspace(1, 0, hi - b))
        timeline[timeline.index(None)] = (dict(id=s["id"], used="german", german=s["german"], take=take["id"], check=take.get("check"),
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
