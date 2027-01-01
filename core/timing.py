"""Fit German speech to the picture without ever cutting a word."""
import math
import subprocess

import numpy as np

from .files import RATE, read_mono, read_speech, write_mono
from .film import SPEECH_RATE

VERSION = 1
TIGHT = 1                # version of the last resort for very short lines
MARGIN = .025            # safety distance at both ends of a line
MIN_TEMPO, EASY_TEMPO, MAX_TEMPO = .85, 1.25, 1.35
OVERRUN = .8             # seconds a line may reach into a free pause
BORROW, BORROW_SELF = .3, .1     # seconds a very short line may overlap another speaker, or the same one
LEAD_IN, LEAD_OUT = .030, .050
SPOKEN = .369, .0548     # seconds per text and per character, measured with 1573 takes of a whole film


def frame_db(x, rate, ms=5):
    w = max(1, round(rate * ms / 1000))
    y = x[:len(x) // w * w].reshape(-1, w)
    return 10 * np.log10(np.mean(y.astype("float64") ** 2, axis=1) + 1e-12), w


def speech_bounds(x, rate):
    """First and last audible sample, relative to the speech level."""
    db, w = frame_db(x, rate)
    if not len(db):
        raise ValueError("Audio is too short")
    active = np.flatnonzero(db > max(-62., np.percentile(db, 95) - 42.))
    if not len(active):
        raise ValueError("No speech found")
    return int(active[0]) * w, min(len(x), (int(active[-1]) + 1) * w)


def voiced(x, rate):
    """Audible moments as rows of 40 ms, or None."""
    w = round(.04 * rate)
    if len(x) < w or not np.isfinite(x).all():
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, w)[::round(.01 * rate)]
    db = 10 * np.log10(1e-12 + np.mean(frames ** 2, axis=1))
    active = db > max(-65, np.percentile(db, 95) - 28)
    if active.sum() < 6:
        return None
    y = frames[active].astype(float)
    return y - y.mean(1, keepdims=True)


def pitch(x, rate):
    """Median pitch of the voiced parts in semitones, or None. Up to 480 Hz. Finished takes were scored with it, so it stays."""
    y = voiced(x, rate)
    if y is None:
        return None
    w = y.shape[1]
    ac = np.fft.irfft(abs(np.fft.rfft(y, n=2 * w)) ** 2)[:, :w]
    lo, hi = int(rate / 480), int(rate / 65)
    z = ac[:, lo:hi] / np.maximum(ac[:, :1], 1e-10)
    peaks = np.where((z[:, 1:-1] > z[:, :-2]) & (z[:, 1:-1] >= z[:, 2:]), z[:, 1:-1], 0)
    good = peaks.max(1) > .48
    if good.sum() < 8:
        return None
    return float(np.median(12 * np.log2(rate / (peaks.argmax(1)[good] + lo + 1))))


def pitches(x, rate):
    """Pitch of every voiced moment in semitones, or None. Up to 700 Hz, for children and shouts.

    Even weight for all periods, and a small preference for the shorter one. Checked against Praat with 300 lines."""
    y = voiced(x, rate)
    if y is None:
        return None
    w, lo, hi = y.shape[1], int(rate / 700), int(rate / 65)
    window = np.hanning(w)
    ac, own = (np.fft.irfft(abs(np.fft.rfft(v, n=2 * w)) ** 2)[..., :hi] for v in (y * window, window))
    z = (ac / np.maximum(ac[:, :1], 1e-10) / (own / own[0]))[:, lo:]
    peaks = np.where((z[:, 1:-1] > z[:, :-2]) & (z[:, 1:-1] >= z[:, 2:]), z[:, 1:-1], 0)
    good = peaks.max(1) > .48
    if good.sum() < 8:
        return None
    cost = np.where(peaks > 0, peaks - .02 * np.log2(np.arange(lo + 1, lo + 1 + peaks.shape[1])), -9)
    return 12 * np.log2(rate / (cost.argmax(1)[good] + lo + 1))


def effort(x, rate):
    """How forcefully somebody speaks: level of 1 to 4 kHz against 60 Hz to 1 kHz, in dB. Loudness does not matter."""
    power, f = abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2, np.fft.rfftfreq(len(x), 1 / rate)
    return float(10 * np.log10((power[(f > 1000) & (f < 4000)].sum() + 1e-12) / (power[(f > 60) & (f <= 1000)].sum() + 1e-12)))


def manner(x, rate):
    """How something is said: median pitch, range of the pitch (both in semitones) and effort. Unknown values are None."""
    found = pitches(x, rate)
    middle, wide = (None, None) if found is None else (float(np.median(found)), float(np.percentile(found, 90) - np.percentile(found, 10)))
    return middle, wide, effort(x, rate)


def slot(film, rows, i):
    """Samples available for line i: the comfortable length, and the longest one including a free pause."""
    x = read_speech(film.speech)
    r, b = rows[i], rows[i]["end_sample"]
    after = rows[i + 1]["start_sample"] if i + 1 < len(rows) else len(x)
    step, extra = SPEECH_RATE // 100, 0
    while extra + step <= min(SPEECH_RATE // 4, after - b - round(MARGIN * SPEECH_RATE)) and np.max(np.abs(x[b + extra:b + extra + step])) < .007:
        extra += step
    limit = int(((b - r["start_sample"] + extra) / SPEECH_RATE - 2 * MARGIN) * RATE)
    end = rows[i + 1]["start"] if i + 1 < len(rows) else film.seconds
    room = min(end - r["start"], r["end"] - r["start"] + OVERRUN) - 2 * MARGIN
    return limit, max(limit, int(room * RATE))


def text_limits(film, rows, i):
    """Characters a German text needs and may have: (at least, comfortable, at most). An estimate, only speaking shows it.

    At least: at the slowest tempo it fills half of the line. At most: it fits at the fastest one, with a slight overlap."""
    letters = lambda seconds: int((seconds - SPOKEN[0]) / SPOKEN[1])
    room = slot(film, rows, i)[1] / RATE
    least = letters(.5 * MIN_TEMPO * (rows[i]["end"] - rows[i]["start"])) + 1
    most = min(400, max(10, letters((room + sum(borrow(rows, i))) * MAX_TEMPO)))
    return min(max(1, least), most), min(most, max(1, letters(room * MAX_TEMPO))), most


def borrow(rows, i):
    """Seconds that a line may start earlier and end later when nothing else helps. People in films do talk over each other."""
    row = rows[i]
    if i:
        before = BORROW if rows[i - 1]["speaker"] != row["speaker"] else max(BORROW_SELF, min(BORROW, row["start"] - rows[i - 1]["end"]))
    else:
        before = BORROW
    after = 0. if i + 1 == len(rows) else BORROW if rows[i + 1]["speaker"] != row["speaker"] else BORROW_SELF
    return min(before, row["start"]), after


def mouth(film, row):
    """When the original is really speaking: seconds until the first word, and duration. None without word times."""
    if not row["words"]:
        return None
    first, last = row["words"][0]["start"], max(w["end"] for w in row["words"])
    x, sr = read_speech(film.speech), SPEECH_RATE
    level = lambda t: 10 * math.log10(float(np.mean(x[max(0, round(t * sr)):round((t + .05) * sr)] ** 2)) + 1e-9)
    # Word times are rounded to 80 ms. The steepest rise just before is the more exact onset.
    low = max(row["start"], first - .16)
    steps = [low + k * .01 for k in range(round((first + .04 - low) / .01) + 1) if low + k * .01 >= .05]
    rise = {t: level(t) - level(t - .05) for t in steps}
    if rise and max(rise.values()) >= 6:
        first = max(rise, key=rise.get)
    if last - first < .15:
        return None
    return max(0., first - row["start"] - MARGIN - LEAD_IN), last - first


def stretch(x, tempo, ffmpeg, folder):
    src, dst = folder / "tempo_in.wav", folder / "tempo_out.wav"
    write_mono(src, x)
    subprocess.run([str(ffmpeg), "-v", "error", "-nostdin", "-y", "-i", str(src), "-af", f"rubberband=tempo={tempo:.6f}:pitch=1",
        "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(dst)], check=True, timeout=60)
    return read_mono(dst)


def fit(x, limit, longest, span, ffmpeg, folder):
    """Remove silence, adjust the tempo gently. Returns (audio, tempo), or (None, needed tempo) if it cannot fit."""
    a, b = speech_bounds(x, RATE)
    y = x[max(0, a - round(LEAD_IN * RATE)):min(len(x), b + round(LEAD_OUT * RATE))].copy()
    if len(y) / limit > EASY_TEMPO:
        limit = min(max(limit, math.ceil(len(y) / EASY_TEMPO)), longest)
    needed, tempo = len(y) / limit, 1.
    if needed > MAX_TEMPO:
        return None, needed
    # If the line fits anyway, bring its duration closer to the movement of the mouth.
    goal = min(1.10, max(MIN_TEMPO, len(y) / ((span + LEAD_IN + LEAD_OUT) * RATE))) if span else 1.
    if abs(goal - 1) > .02 and len(y) / goal <= limit * .99:
        z = stretch(y, goal, ffmpeg, folder)
        if len(z) <= limit:
            y, tempo, needed = z, goal, 1.
    if needed > 1:
        tempo = min(MAX_TEMPO, needed * 1.01)
        for _ in range(3):
            z = stretch(y, tempo, ffmpeg, folder)
            if len(z) <= limit:
                break
            if tempo >= MAX_TEMPO:
                return None, needed
            tempo = min(MAX_TEMPO, tempo * len(z) / limit * 1.005)
        else:
            return None, needed
        y = z
    n = min(len(y) // 2, round(.003 * RATE))
    y[:n] *= np.linspace(0, 1, n)
    y[-n:] *= np.linspace(1, 0, n)
    return y, tempo
