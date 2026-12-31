"""German base voices for people with too little original speech.

Confucius4-TTS takes pronunciation and mood from one part of the voice sample, and the sound of the voice from another.
A long sample is good for both. A very short one often carries the accent of the original language into the German lines.
Then a phrase of a German recording with a fitting mood shows how to speak, and the original sample only says whose voice it is.
"""
from functools import lru_cache
import subprocess

import numpy as np

from . import config, timing
from .files import digest, read_json, read_mono, read_speech, write_mono
from .film import SPEECH_RATE

VERSION = 2
FOLDER = config.PACKAGE / "base_voices/de"
SHIFT = 3.               # semitones a base voice is moved at most, further away it sounds like somebody else
MEN, NOT_MEN = 88., 91.  # semitones, about 161 and 192 Hz: below, only men are considered, above, only women and children
LEVEL = .08              # both parts of a pattern have the same loudness
LONGEST_LINE = 6         # seconds of the original line in a pattern
# What the takes of a line try, in this order: (which base voice, the best one is 0; followed by the original line?).
# None speaks as with enough original speech. It may have an accent, so it only counts if nothing else is understood.
WAYS = (0, True), (1, True), (0, False), (2, True), None, (1, False)


@lru_cache(maxsize=1)
def _voices(path, changed):
    return tuple((v["name"], tuple(p["span"]), tuple(p["manner"]), v["who"]) for v in read_json(path)["voices"] if (FOLDER / f"{v['name']}.flac").is_file()
                 for p in v["phrases"])


def voices():
    """((name, [first, last sample], manner, who), ...): every voice says several phrases in different moods. Empty if the folder is missing. Then everybody speaks with the original voice."""
    path = FOLDER / "voices.json"
    return _voices(path, path.stat().st_mtime_ns) if path.is_file() else ()


def fitting(manner, usual=None):
    """The best phrase of every base voice by how well it matches the way the original line was said, as (name, span, semitones to move it).

    usual: pitch of the person in general. An excited man is as high as a woman, but he should not speak like one."""
    def away(voice):
        return sum(abs(a - b) / scale for a, b, scale in zip(manner, voice[2], (3, 6, 4)) if a is not None)

    out = []
    known = voices()
    if usual is not None and not MEN <= usual <= NOT_MEN:
        known = [v for v in known if (v[3] == "man") == (usual < MEN)] or known
    for name, span, own, _ in sorted(known, key=lambda v: (away(v), v)):
        if any(name == other[0] for other in out):
            continue
        move = 0. if manner[0] is None else round(float(np.clip(manner[0] - own[0], -SHIFT, SHIFT)), 1)
        out.append((name, list(span), move if abs(move) >= 1 else 0.))
    return out


def target(film, row, usual, short):
    """How the German line should sound: like the original one. One or two words are often mumbled, so they are never lower than usual."""
    height, wide, force = timing.manner(read_speech(film.speech)[row["start_sample"]:row["end_sample"]], SPEECH_RATE)
    if height is None or short and usual is not None:
        height = usual if height is None else max(height, usual)
    return height, wide, force


def pattern(film, way, span, ffmpeg):
    """Sound file that shows how to speak: the German recording, then the original line for its mood."""
    name, part, move = way
    path = film.voices / f"pattern-{digest([VERSION, name, part, move, span])[:10]}.wav"
    if path.is_file():
        return path
    film.voices.mkdir(exist_ok=True)
    x = read_mono(FOLDER / f"{name}.flac", SPEECH_RATE)[part[0]:part[1]]
    if move:
        src, dst = path.with_suffix(".in.wav"), path.with_suffix(".out.wav")
        try:
            write_mono(src, x, SPEECH_RATE)
            subprocess.run([str(ffmpeg), "-v", "error", "-nostdin", "-y", "-i", str(src), "-af", f"rubberband=pitch={2 ** (move / 12):.6f}:formant=preserved",
                            "-ac", "1", "-ar", str(SPEECH_RATE), "-c:a", "pcm_s16le", str(dst)], check=True, timeout=60)
            x = read_mono(dst, SPEECH_RATE)
        finally:
            src.unlink(missing_ok=True)
            dst.unlink(missing_ok=True)
    even = lambda y: y * min(LEVEL / (np.sqrt(np.mean(y ** 2)) + 1e-9), .95 / (np.max(np.abs(y)) + 1e-9))
    parts = [even(x)]
    if span:
        parts += [np.zeros(SPEECH_RATE // 10, "float32"), even(read_speech(film.speech)[span[0]:span[1]])]
    write_mono(path, np.concatenate(parts), SPEECH_RATE)
    return path
