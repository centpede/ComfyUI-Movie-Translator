"""One project folder per film. The same film always continues in the same folder."""
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import soundfile as sf

from . import config
from .files import read_json, sha, write_json

SCHEMA = "movie-translator/project/1"
RATE = 44100            # original sound and separated voice
SPEECH_RATE = 16000     # speech recognition
TESTED_SECONDS = 900    # longest clip dubbed so far. Longer ones only cause a hint.
MAX_SECONDS = 2700      # beyond this the speech recognition needs more than 12 GB of graphics memory
MAX_DELTA = 5           # seconds of sound that may be missing or too much at the end


class Film:
    """Paths inside a project folder. Nothing in here is absolute, so a folder can be moved."""

    def __init__(self, folder):
        self.folder = Path(folder)
        if not (self.folder / "project.json").is_file():
            raise FileNotFoundError(f"Project folder is missing: {self.folder}. Restart ComfyUI and run the workflow again.")
        self.project = read_json(self.folder / "project.json")
        if self.project.get("schema") != SCHEMA:
            raise ValueError(f"Not a Movie Translator project: {self.folder}")
        self.audio = self.folder / "original.wav"
        self.vocals = self.folder / "vocals.wav"
        self.speech = self.folder / "speech_16k.wav"
        self.plan = self.folder / "plan.json"
        self.takes = self.folder / "takes"
        self.voices = self.folder / "voices"
        self.review = self.folder / "review"

    @property
    def analysis(self):
        path = self.folder / "analysis.json"
        if not path.is_file():
            raise FileNotFoundError("This film has not been analyzed yet")
        return read_json(path)

    @property
    def seconds(self):
        return self.project["media"]["samples"] / RATE


def _fraction(value, label):
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Missing or invalid {label}: {value!r}") from exc


def _duration(stream):
    if stream.get("duration_ts") not in (None, "N/A") and stream.get("time_base") not in (None, "N/A"):
        return _fraction(stream["duration_ts"], "duration") * _fraction(stream["time_base"], "time base")
    return _fraction(stream.get("duration"), "stream duration")


def check_media(probe):
    """Accept only what the export can reproduce exactly."""
    names = set(probe["format"].get("format_name", "").split(","))
    if not names & {"mov", "mp4"}:
        raise ValueError("Only MP4 and MOV files are supported")
    video = [s for s in probe["streams"] if s.get("codec_type") == "video"]
    audio = [s for s in probe["streams"] if s.get("codec_type") == "audio"]
    if len(video) != 1 or len(audio) != 1 or video[0].get("disposition", {}).get("attached_pic"):
        raise ValueError(f"Exactly one video and one audio track are required, found {len(video)} and {len(audio)}")
    v, a = video[0], audio[0]
    # Many files start picture or sound a little later. Time zero is the earlier of the two, as in every player.
    picture, speech = (_fraction(s.get("start_time"), "start time") for s in (v, a))
    zero = min(picture, speech)
    delay = speech - zero
    length, sound = _duration(v) + picture - zero, _duration(a) + delay
    if not 0 < length <= MAX_SECONDS:
        raise ValueError(f"The clip is {float(length) / 60:.1f} minutes long, the current limit is {MAX_SECONDS // 60} minutes")
    if abs(length - sound) > MAX_DELTA:
        raise ValueError(f"Audio and video differ in length by {float(sound - length):.2f} s")
    if int(a.get("channels", 0)) < 1:
        raise ValueError("The audio track has no channels")
    return dict(video_stream=v["index"], audio_stream=a["index"], seconds=float(length), samples=round(length * RATE),
                channels=int(a["channels"]), sound_delay=float(delay))


def _copy_exact(source, target, delay, samples):
    """Shift the sound by its delay and make it exactly as long as the picture. In pieces, a long film needs gigabytes."""
    with sf.SoundFile(str(source)) as src:
        missing = samples - delay - src.frames
        if abs(missing) > MAX_DELTA * RATE:
            raise ValueError(f"Decoded sound differs from the picture by {missing / RATE:.2f} s")
        with sf.SoundFile(str(target), "w", samplerate=RATE, channels=2, subtype="PCM_24", format="WAV") as out:
            out.write(np.zeros((min(delay, samples), 2)))
            while out.frames < samples:
                x = src.read(min(1 << 20, samples - out.frames), dtype="float64", always_2d=True)
                if not len(x):
                    x = np.zeros((min(1 << 20, samples - out.frames), 2))
                out.write(x)


def import_film(source):
    source = Path(source).resolve()
    ffmpeg, ffprobe = config.tool("ffmpeg"), config.tool("ffprobe")
    identity = sha(source)
    name = re.sub(r"[^\w-]+", "_", source.stem).strip("_")[:60] or "film"
    root = config.output_root()
    # The content decides, so a renamed or moved file finds its project again.
    folder = next((p.parent for p in root.glob(f"*-{identity[:8]}/project.json")), root / f"{name}-{identity[:8]}")
    done = folder / "project.json"
    if done.is_file() and (folder / "original.wav").is_file():
        project = read_json(done)
        if project.get("schema") == SCHEMA and project["source"]["sha256"] == identity:
            if project["source"]["path"] != str(source):
                project["source"]["path"] = str(source)
                write_json(done, project)
            return Film(folder)
    result = subprocess.run([str(ffprobe), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source)],
                            capture_output=True, check=True, timeout=60)
    media = check_media(json.loads(result.stdout))
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "decoded.tmp.wav"
    try:
        subprocess.run([str(ffmpeg), "-v", "error", "-nostdin", "-y", "-i", str(source), "-map", f"0:{media['audio_stream']}",
            "-vn", "-ac", "2", "-ar", str(RATE), "-c:a", "pcm_s24le", str(raw)], check=True, timeout=1800)
        _copy_exact(raw, folder / "original.wav", round(media["sound_delay"] * RATE), media["samples"])
    finally:
        raw.unlink(missing_ok=True)
    write_json(done, dict(schema=SCHEMA, media=media,
                          source=dict(path=str(source), name=source.name, bytes=source.stat().st_size, sha256=identity)))
    return Film(folder)
