"""Who says what and when: MOSS transcription with speakers, then word times from the Qwen3 forced aligner."""
import gc
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from . import config, speakers
from .files import digest, letters, read_json, sha, write_json
from .film import RATE, SPEECH_RATE

VERSION = 2
MIN_LINE = .2            # seconds
# In one piece, the time stamps of a 75 minute film slipped by half a minute near the end. Sections of 20 minutes stay exact.
WHOLE = 1500             # seconds, up to here a clip is recognized in one piece
SECTION, OVERLAP = 1200, 180
WINDOW, ENOUGH, IN_PLACE = 300, 20, .7   # seconds, words, and share of words that must be found where the recognition says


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
    from transformers import AutoProcessor, Qwen3ASRForTokenClassification
    config.native_model("aligner_model", model)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    gpu = device == "cuda"
    processor = AutoProcessor.from_pretrained(str(model), local_files_only=True)
    aligner = Qwen3ASRForTokenClassification.from_pretrained(str(model), dtype=torch.bfloat16 if gpu else torch.float32,
        local_files_only=True).to("cuda:0" if gpu else "cpu").eval()
    problems = []
    try:
        x, _ = sf.read(str(wav), dtype="float32")
        for row in rows:
            clip = x[row["start_sample"]:row["end_sample"]]
            try:
                if not letters(row["text"]):
                    raise ValueError("no letters in text")
                inputs, words = processor.prepare_forced_aligner_inputs(audio=clip, transcript=row["text"], language=language)
                inputs = inputs.to(aligner.device, aligner.dtype)
                with torch.inference_mode():
                    logits = aligner(**inputs).logits
                times = processor.decode_forced_alignment(logits=logits, input_ids=inputs["input_ids"], word_lists=words,
                                                          timestamp_token_id=aligner.config.timestamp_token_id)[0]
                row["words"] = usable_words([SimpleNamespace(**t) for t in times], row)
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


def slipped(rows):
    """Stretches in which the words are not where the recognition says, as (start, share of words found)."""
    count = {}
    for r in rows:
        words = len(re.findall(r"[^\W_][\w'’-]*", r["text"]))
        entry = count.setdefault(int(r["start"] // WINDOW), [0, 0])
        entry[0] += min(len(r["words"]), words)
        entry[1] += words
    return [(k * WINDOW, a / b) for k, (a, b) in sorted(count.items()) if b >= ENOUGH and a / b < IN_PLACE]


def split(seconds):
    """Equal sections of at most 20 minutes. Neighbors share three minutes."""
    n = math.ceil((seconds - OVERLAP) / (SECTION - OVERLAP))
    step = (seconds - OVERLAP) / n
    return [(round(i * step, 3), min(round(i * step + step + OVERLAP, 3), seconds)) for i in range(n)]


def seam(left, right, start, end):
    """Time inside the shared stretch where both passes are silent for the longest time, away from the unsure edges."""
    margin = min(20., (end - start) / 4)
    spans = [(r["start"], r["end"]) for r in left + right if r["end"] > start and r["start"] < end]

    def room(t):
        return min((max(a - t, t - b) for a, b in spans), default=end - start)

    times = [start + margin + i * .05 for i in range(int((end - start - 2 * margin) / .05) + 1)]
    return max(times, key=lambda t: (min(room(t), 5.), -abs(t - (start + end) / 2)))


def join(parts):
    """One list of rows without gaps or repetitions. parts: (start, end, rows) in order."""
    rows, lower = [], -math.inf
    for i, (_, end, found) in enumerate(parts):
        upper = seam(found, parts[i + 1][2], parts[i + 1][0], end) if i + 1 < len(parts) else math.inf
        for r in found:
            if lower <= (r["start"] + r["end"]) / 2 < upper:
                if rows and r["start"] < rows[-1]["end"]:      # only if nobody pauses for three minutes
                    r = dict(r, start=rows[-1]["end"], start_sample=rows[-1]["end_sample"])
                    r["words"] = [w for w in r["words"] if w["start"] >= r["start"]]
                    if r["end"] - r["start"] < MIN_LINE:
                        continue
                rows.append(r)
        lower = upper
    return rows


def recognize_part(film, start, end, language, run):
    """One section as if it were a film of its own, with the times of the whole film."""
    first = round(start * SPEECH_RATE)
    x, _ = sf.read(str(film.speech), start=first, stop=round(end * SPEECH_RATE), dtype="int16")
    log = film.folder / f"transcription-{int(start // 60):03d}min.log"
    with tempfile.TemporaryDirectory(prefix="section-", dir=film.folder) as tmp:
        piece = Path(tmp) / "section.wav"
        sf.write(str(piece), x, SPEECH_RATE, subtype="PCM_16")
        rows, notes = run["transcriber"](piece, len(x), run["cli"], run["moss"], run["device"], log)
        if rows:
            run["aligner"](piece, rows, run["words"], language, run["device"])    # its notes name lines of this section only
    for r in rows:
        r.update(start_sample=r["start_sample"] + first, end_sample=r["end_sample"] + first)
        r.update(start=r["start_sample"] / SPEECH_RATE, end=r["end_sample"] / SPEECH_RATE)
        for w in r["words"]:
            w.update(start=round(w["start"] + first / SPEECH_RATE, 6), end=round(w["end"] + first / SPEECH_RATE, 6))
    return rows, [f"Section from minute {start / 60:.0f}: {note}" for note in notes]


def recognize_sections(film, seconds, language, run, printer):
    """Recognize a long film in overlapping sections and find the same people in all of them."""
    parts, problems, sections = [], [], split(seconds)
    for i, (start, end) in enumerate(sections, 1):
        print(f"[Movie Translator] Section {i} of {len(sections)}, from minute {start / 60:.0f} to {end / 60:.0f}", flush=True)
        rows, notes = recognize_part(film, start, end, language, run)
        pieces = [(start, end, rows)]
        if slipped(rows):
            print("[Movie Translator] Time stamps slipped, trying again in two halves", flush=True)
            middle = (start + end) / 2
            halves, more = [], []
            for a, b in ((start, middle + OVERLAP / 2), (middle - OVERLAP / 2, end)):
                found, extra = recognize_part(film, a, b, language, run)
                halves.append((a, b, found))
                more += extra
            if len(slipped(join(halves))) < len(slipped(rows)):
                pieces, notes = halves, more
        parts += pieces
        problems += notes
    everything = [r for *_, rows in parts for r in rows]
    try:
        print("[Movie Translator] Comparing the voices of all sections", flush=True)
        found = printer(film.speech, everything, film.folder / "speakers.log")
    except Exception as exc:      # the shared lines still say who is who
        found = [None] * len(everything)
        problems.append(f"The voices could not be compared, so speakers may change their number between sections ({exc})")
    prints, k = [], 0
    for *_, rows in parts:
        prints.append(found[k:k + len(rows)])
        k += len(rows)
    speakers.unite([rows for *_, rows in parts], prints)
    rows, names = join(parts), {}
    for i, r in enumerate(rows, 1):
        r.update(id=i, speaker=names.setdefault(r.pop("person"), f"S{len(names) + 1:02d}"))
        if not r["words"]:
            problems.append(f"Line {i}: no word times")
    return rows, problems


def analyze(film, vocals, language, transcriber=transcribe, aligner=align, printer=speakers.voices):
    language = language.strip()
    if not language:
        raise ValueError("Enter the language of the film, for example English")
    values = config.settings()
    cli, moss, words = config.tool("audiocpp_cli"), config.tool("moss_model"), config.tool("aligner_model")
    save_vocals(film, vocals)
    subprocess.run([str(config.tool("ffmpeg")), "-v", "error", "-nostdin", "-y", "-i", str(film.vocals), "-ac", "1",
        "-ar", str(SPEECH_RATE), "-c:a", "pcm_s16le", str(film.speech)], check=True, timeout=1800)
    pcm, _ = sf.read(str(film.speech), dtype="int16")
    identity = dict(version=VERSION, language=language, samples=len(pcm), device=values["device"],
                    speech=sha(film.speech), moss=stamp(moss), aligner=stamp(words))
    whole, seconds = digest(identity), len(pcm) / SPEECH_RATE
    key = whole if seconds <= WHOLE else digest(dict(identity, sections=[SECTION, OVERLAP], speakers=speakers.VERSION))
    path = film.folder / "analysis.json"
    if path.is_file():
        saved = read_json(path)
        # An older result in one piece stays valid as long as its times are right. It may carry many hours of takes.
        if saved.get("key") == key or saved.get("key") == whole and not slipped(saved["segments"]):
            return saved, True
    print("[Movie Translator] Recognizing speech and speakers", flush=True)
    if seconds <= WHOLE:
        rows, notes = transcriber(film.speech, len(pcm), cli, moss, values["device"], film.folder / "transcription.log")
        print("[Movie Translator] Measuring word times", flush=True)
        problems = notes + (aligner(film.speech, rows, words, language, values["device"]) if rows else [])
    else:
        rows, problems = recognize_sections(film, seconds, language, dict(transcriber=transcriber, aligner=aligner, cli=cli, moss=moss,
                                                                          words=words, device=values["device"]), printer)
    problems += [f"Minute {int(t // 60)} to {int((t + WINDOW) // 60)}: only {share:.0%} of the words were found in place, please check"
                 for t, share in slipped(rows)]
    result = dict(schema="movie-translator/analysis/1", key=key, language=language, segments=rows, problems=problems)
    write_json(path, result)
    return result, False


def report(result, reused):
    rows = result["segments"]
    head = f"Lines: {len(rows)}, speakers: {len({r['speaker'] for r in rows})}" + (" (unchanged)" if reused else "")
    return "\n".join([head, *(f"{r['id']} [{r['speaker']}] {r['start']:.1f}-{r['end']:.1f} s  {r['text']}" for r in rows), *result["problems"]])
