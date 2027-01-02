"""Several voices for a line that a group says together: a class, an audience, a crowd.

The voice model always makes one person out of a sample, even if the sample is a choir. So some German base voices say the line
one by one. Here they are brought together: word by word to the same rhythm, but never exactly at the same moment.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve

from . import base, timing
from .files import RATE, read_speech
from .film import SPEECH_RATE

VERSION = 1
# Who speaks. Different ages, so that the voices can be told apart.
MEMBERS = {
    "group": ("m40", "f46", "m53", "f34", "m28", "f60"),
    "group_men": ("m40", "m28", "m53", "m23", "m68", "m60"),
    "group_women": ("f46", "f34", "f60", "f28", "f23", "f68"),
    "group_children": ("g10", "b10", "g07", "b08", "g12", "b13"),
}
FEWEST = 2               # voices, with less it is no group
SHORTEST = 1.5           # seconds of a phrase, shorter ones are a poor voice sample
LATE = 0., .02, .035, .015, .05, .03         # seconds after the first voice
LOUD = 0., -1., -2., -1., -3., -2.           # dB
ROOM, DECAY = .3, .05    # a little common room holds the voices together
HOP, WIDE, BANDS = .01, .025, 20
SLOWEST, FASTEST = .5, 2.        # how far a voice may be slowed down or sped up for a moment


def members(kind):
    """The voices of this kind of group that are installed."""
    there = {v[0] for v in base.voices()}
    return [name for name in MEMBERS.get(kind, ()) if name in there]


def phrases(film, row, kind):
    """[(name, span)]: for every voice the phrase that is said about as forcefully as the original line. The pitch of a group says nothing."""
    force = timing.effort(read_speech(film.speech)[row["start_sample"]:row["end_sample"]], SPEECH_RATE)
    out = []
    for name in members(kind):
        mine = [v for v in base.voices() if v[0] == name]
        long = [v for v in mine if v[1][1] - v[1][0] >= SHORTEST * SPEECH_RATE] or mine
        out.append((name, list(min(long, key=lambda v: (abs(v[2][2] - force), v[1]))[1])))
    return out


def features(x):
    """Shape of the sound every 10 ms, independent of loudness and pitch as far as possible."""
    w, hop = round(WIDE * RATE), round(HOP * RATE)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (w // 2, w)), w)[::hop][:len(x) // hop + 1]
    power, f = np.abs(np.fft.rfft(frames * np.hanning(w), axis=1)) ** 2, np.fft.rfftfreq(w, 1 / RATE)
    edges = 700 * (np.expm1(np.linspace(np.log1p(100 / 700), np.log1p(7000 / 700), BANDS + 1)))
    z = np.stack([power[:, (f >= a) & (f < max(b, a + RATE / w))].sum(1) for a, b in zip(edges, edges[1:])], 1)
    z = 10 * np.log10(z + 1e-7 * z.max() + 1e-12)
    return ((z - z.mean(0)) / (z.std(0) + 1e-6)).astype("float32")


def times(lead, other):
    """For every 10 ms of the leading voice: where the other one is at the same sound (dynamic time warping)."""
    a, b = features(lead), features(other)
    n, m = len(a), len(b)
    far = max(30, round(.25 * max(n, m)))
    cost, step = np.full((n + 1, m + 1), np.inf), np.zeros((n + 1, m + 1), "int8")
    cost[0, 0] = 0
    for i in range(1, n + 1):
        middle = round(i * m / n)
        lo, hi = max(1, middle - far), min(m, middle + far)
        near = np.sqrt(((b[lo - 1:hi] - a[i - 1]) ** 2).sum(1))
        for j, d in zip(range(lo, hi + 1), near.tolist()):
            ways = cost[i - 1, j - 1] + d, cost[i - 1, j] + 1.5 * d, cost[i, j - 1] + 1.5 * d
            step[i, j] = k = ways.index(min(ways))
            cost[i, j] = ways[k]
    i, j, found = n, m, [[] for _ in range(n)]
    while i and j:
        found[i - 1].append(j - 1)
        k = step[i, j]
        i, j = i - (k != 2), j - (k != 1)
    path = np.array([np.mean(v) if v else 0. for v in found])
    return uniform_filter1d(path, 15, mode="nearest")


def follow(x, path):
    """Say x in the rhythm of path, by overlapping short pieces that fit together. Pitch and voice stay as they are."""
    hop, frame, search = round(.015 * RATE), 2 * round(.015 * RATE), round(.008 * RATE)
    total = round(len(path) * HOP * RATE)
    window = np.hanning(frame + 1)[:frame]
    y, src = np.zeros(total + 2 * frame), np.pad(x.astype("float64"), (frame, 3 * frame))
    at, previous = 0., None
    for out in range(0, total + 1, hop):
        want = np.interp(out / RATE / HOP, np.arange(len(path)), path) * HOP * RATE
        at = float(np.clip(want, at + SLOWEST * hop, at + FASTEST * hop)) if previous is not None else max(0., want)
        at = min(at, float(len(x)))
        p = round(at) + frame - hop
        if previous is not None:
            ideal = src[previous + hop:previous + hop + frame]
            lo = max(0, p - search)
            area = src[lo:p + search + frame]
            if len(ideal) == frame and len(area) >= frame and np.any(ideal):
                match = np.correlate(area, ideal, "valid")
                size = np.sqrt(np.convolve(area ** 2, np.ones(frame), "valid") + 1e-9)
                p = lo + int(np.argmax(match / size))
        p = min(p, len(src) - frame)
        y[out:out + frame] += src[p:p + frame] * window
        previous = p
    return y[hop:hop + total].astype("float32")


def trimmed(x):
    a, b = timing.speech_bounds(x, RATE)
    return x[a:b]


def together(voices):
    """One recording of a group from the recordings of its members."""
    voices = [trimmed(x) for x in voices]
    middle = sorted(len(x) for x in voices)[len(voices) // 2]
    lead = min(voices, key=lambda x: abs(len(x) - middle))
    out = np.zeros(len(lead) + round((max(LATE) + 4 * DECAY) * RATE))
    for i, x in enumerate(voices):
        y = x if x is lead else follow(x, times(lead, x))
        y = y * 10 ** (LOUD[i % len(LOUD)] / 20) / (np.sqrt(np.mean(y ** 2)) + 1e-9)
        start = round(LATE[i % len(LATE)] * RATE)
        y = y[:len(out) - start]
        out[start:start + len(y)] += y
    n = round(5 * DECAY * RATE)
    echo = np.random.default_rng(1).standard_normal(n) * np.exp(-np.arange(n) / RATE / DECAY)
    out += ROOM * fftconvolve(out, echo / np.sqrt(np.sum(echo ** 2)))[:len(out)]
    return (out * .9 / np.max(np.abs(out))).astype("float32")
