"""Who says what and when: MOSS transcription with speakers, then word times from the Qwen3 forced aligner."""
import gc
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unicodedata

import numpy as np
import soundfile as sf

from . import config
from .files import digest, read_json, sha, write_json
from .film import RATE, SPEECH_RATE

VERSION = 2
MIN_LINE = .2            # seconds


def letters(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def stamp(path):
    """Identity of a model by names, sizes and dates. Hashing gigabytes on every run would only cost time."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files]


def merge_turns(segments, turns, frames):
    """MOSS writes text and speakers separately. Both must describe the same intervals."""
    if len(segments) != len(turns):
        raise ValueError("Transcription and speaker list have different lengths")
    found, notes = [], []
    for i, (s, t) in enumerate(zip(segments, turns), 1):
        if any(s[k] != t[k] for k in ("start_sample", "end_sample", "text")):
            raise ValueError(f"Transcription and speaker list differ at line {i}")
        a, b, text = s["start_sample"], s["end_sample"], s["text"]
        if type(a) is not int or type(b) is not int or not isinstance(text, str):
            raise ValueError(f"Invalid entry at line {i}")
        if text.strip():
            found.append([max(0, a), min(b, frames), (t.get("speaker_id") or "").strip() or "S??", text.strip()])
    # People interrupt each other. The new speaker keeps the beginning, unless that would cost half of the line before.
    found.sort(key=lambda r: r[0])
    kept = []
    for row in found:
        if kept and row[0] < kept[-1][1]:
            before = kept[-1]
            if row[0] - before[0] >= (before[1] - before[0]) / 2:
                before[1] = row[0]
            else:
                row[0] = before[1]
        if row[1] - row[0] < MIN_LINE * SPEECH_RATE:
            notes.append(f"Not dubbed, too short or covered by another voice at {row[0] / SPEECH_RATE:.1f} s: {row[3]}")
        else:
            kept.append(row)
    return [dict(id=i, start=a / SPEECH_RATE, end=b / SPEECH_RATE, start_sample=a, end_sample=b, speaker=speaker, text=text, words=[])
            for i, (a, b, speaker, text) in enumerate(kept, 1)], notes


def usable_words(items, row):
    """Keep valid word times only. A wrong transcript is an error, a single bad word is not."""
    items = list(items)
    if not items or letters("".join(str(w.text) for w in items)) != letters(row["text"]):
        raise ValueError("Aligned words do not match the text")
    length, previous, words = row["end"] - row["start"], 0., []
    for w in items:
        start, end = float(w.start_time), float(w.end_time)
        if not (math.isfinite(start) and math.isfinite(end)) or start < previous - 1e-7 or start >= length or end <= start or end > length + .080001:
            continue
        start, end = max(start, previous), min(end, length)
        if end > start:
            words.append(dict(word=str(w.text), start=round(row["start"] + start, 6), end=round(row["start"] + end, 6)))
            previous = end
    return words


def token_limit(seconds):
    """Room for the transcript. Sound and text share 131072 tokens, and sound takes about 14 per second."""
    return min(5120 + 10 * seconds, 128000 - 14 * seconds)


def transcribe(wav, frames, cli, model, device, log):
    with tempfile.TemporaryDirectory(prefix="moss-", dir=wav.parent) as tmp:
        tmp = Path(tmp)
        cmd = [str(cli), "--task", "asr", "--family", "moss_transcribe_diarize", "--model", str(model), "--backend", device,
               "--mode", "offline", "--audio", str(wav), "--text-out", str(tmp / "text.txt"),
               "--segments-out", str(tmp / "segments.json"), "--turns-out", str(tmp / "turns.json"), "--metrics"]
        if frames > 240 * SPEECH_RATE:
            # The default of 5120 tokens is not enough for long dialogue. Reaching the limit is an error, never a silent cut.
            cmd += ["--request-option", f"max_tokens={token_limit(frames // SPEECH_RATE)}"]
        with log.open("wb") as stream:
            subprocess.run(cmd, cwd=str(cli.parent), stdout=stream, stderr=subprocess.STDOUT, check=True,
                           timeout=900 + 4 * frames // SPEECH_RATE)
        return merge_turns(read_json(tmp / "segments.json"), read_json(tmp / "turns.json"), frames)


def align(wav, rows, model, language, device):
    import torch
    from qwen_asr import Qwen3ForcedAligner
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    gpu = device == "cuda"
    aligner = Qwen3ForcedAligner.from_pretrained(str(model), dtype=torch.bfloat16 if gpu else torch.float32,
                                                 device_map="cuda:0" if gpu else "cpu")
    problems = []
    try:
        x, _ = sf.read(str(wav), dtype="float32")
        for row in rows:
            clip = x[row["start_sample"]:row["end_sample"]]
            try:
                if not letters(row["text"]):
                    raise ValueError("no letters in text")
                with torch.inference_mode():
                    result = aligner.align(audio=(clip, SPEECH_RATE), text=row["text"], language=language)
                row["words"] = usable_words(result[0].items, row)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:   # one difficult line must not stop a film
                problems.append(f"Line {row['id']}: no word times ({exc})")
    finally:
        del aligner
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()
    return problems


def save_vocals(film, audio):
    """Separated voice from the MelBand node. It must have exactly the length of the film."""
    wave, rate = audio["waveform"], int(audio["sample_rate"])
    if rate != RATE or wave.ndim != 3 or wave.shape[0] != 1 or wave.shape[1] not in (1, 2):
        raise ValueError(f"vocals: expected mono or stereo audio at {RATE} Hz")
    if wave.shape[-1] != film.project["media"]["samples"]:
        raise ValueError("vocals: length differs from the film. Connect the vocals output of the same run.")
    y = wave[0].detach().cpu().float().numpy()
    with sf.SoundFile(str(film.vocals), "w", samplerate=RATE, channels=len(y), subtype="FLOAT", format="WAV") as out:
        for i in range(0, y.shape[1], 1 << 20):
            piece = y[:, i:i + (1 << 20)].T
            if not np.isfinite(piece).all():
                raise ValueError("vocals: contains invalid samples")
            out.write(piece)


def analyze(film, vocals, language, transcriber=transcribe, aligner=align):
    language = language.strip()
    if not language:
        raise ValueError("Enter the language of the film, for example English")
    values = config.settings()
    cli, moss, words = config.tool("audiocpp_cli"), config.tool("moss_model"), config.tool("aligner_model")
    save_vocals(film, vocals)
    subprocess.run([str(config.tool("ffmpeg")), "-v", "error", "-nostdin", "-y", "-i", str(film.vocals), "-ac", "1",
        "-ar", str(SPEECH_RATE), "-c:a", "pcm_s16le", str(film.speech)], check=True, timeout=1800)
    pcm, _ = sf.read(str(film.speech), dtype="int16")
    key = digest(dict(version=VERSION, language=language, samples=len(pcm), device=values["device"],
                      speech=sha(film.speech), moss=stamp(moss), aligner=stamp(words)))
    path = film.folder / "analysis.json"
    if path.is_file() and read_json(path).get("key") == key:
        return read_json(path), True
    print("[Movie Translator] Recognizing speech and speakers", flush=True)
    rows, notes = transcriber(film.speech, len(pcm), cli, moss, values["device"], film.folder / "transcription.log")
    print("[Movie Translator] Measuring word times", flush=True)
    problems = notes + (aligner(film.speech, rows, words, language, values["device"]) if rows else [])
    result = dict(schema="movie-translator/analysis/1", key=key, language=language, segments=rows, problems=problems)
    write_json(path, result)
    return result, False


def report(result, reused):
    rows = result["segments"]
    head = f"Lines: {len(rows)}, speakers: {len({r['speaker'] for r in rows})}" + (" (unchanged)" if reused else "")
    return "\n".join([head, *(f"{r['id']} [{r['speaker']}] {r['start']:.1f}-{r['end']:.1f} s  {r['text']}" for r in rows), *result["problems"]])
