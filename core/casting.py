"""Voice samples with pictures for every speaker, and the samples the user has confirmed."""
import io
import re
import subprocess
import tempfile
import threading

import numpy as np

from . import base, config, faces, group, timing
from .files import digest, read_json, read_speech, write_json
from .film import SPEECH_RATE
from .plan import edit_german, edit_original, join_line, load_plan, move_lines, save_plan, split_line

VERSION = 1
PAGE = 6                 # what casting.json contains. An older one is made again when the page opens.
WIDTH, STEP = 640, .5    # pictures: width in pixels, one every half second
OFFERED = 10             # samples per speaker
SHORTEST = 1.5           # seconds, shorter lines are offered only if there is nothing else
PORTRAITS, APART = 4, 60 # pictures per person, and seconds between them if possible
LONGEST = 12             # seconds of several samples together
LEAST = 6                # seconds a chosen sample needs for the original voice
CLIPPED = .001           # up to this share of clipped values a line can still be a voice sample
VOICES = "original", "base", *group.MEMBERS


# ---------- Clean lines ----------
def sound(film, rows, wanted):
    """Lines that are not nearly silent, as (samples, line id, row): those without clipping, and those with a few clipped values nobody hears."""
    x, pools = read_speech(film.speech), ([], [])
    for r in rows:
        y = x[r["start_sample"]:r["end_sample"]]
        if r["id"] in wanted and len(y) and 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9) > -40:
            share = np.mean(np.abs(y) >= .999)
            if share <= CLIPPED:
                pools[int(share > 0)].append((len(y), r["id"], r))
    return pools


def clean(film, rows, wanted):
    """Lines for a voice sample. Slightly clipped ones only count if there is too little without them, so that other voices stay as they are."""
    spotless, slight = sound(film, rows, wanted)
    return sorted(spotless if sum(n for n, *_ in spotless) >= LEAST * SPEECH_RATE else spotless + slight, key=lambda p: (-p[0], p[1]))


def own(film, rows, lines, speaker):
    """Clean lines for the automatic sample. Lines moved here on the page do not change a voice that is already good."""
    mine = [s for s in lines if s["speaker"] == speaker]
    return (clean(film, rows, {s["id"] for s in mine if not s.get("moved_from")})
            or clean(film, rows, {s["id"] for s in mine}))


def automatic(pool):
    """The longest clean lines of a speaker, about 6 to 10 seconds."""
    chosen, total = [], 0
    for n, _, r in pool:
        if total and total + n > 10 * SPEECH_RATE:
            continue
        chosen.append(r)
        total += n
        if total >= 6 * SPEECH_RATE:
            break
    return sorted(chosen, key=lambda r: r["id"])


def enough():
    """Seconds of clean speech a person needs to speak with the original voice. 0: everybody does."""
    return config.settings().get("original_voice_seconds", 0) if base.voices() else 0


def voice_of(film, rows, lines, speaker, choice=None, mode=None):
    """"original", "base" (see base.py), a kind of group (see group.py) or "try": the original voice, and a base voice only if that has an accent.
    What the user has set for this person comes first."""
    needed = enough()
    if mode in VOICES and base.voices():
        return mode
    if not needed:
        return "original"
    if sum(n for n, *_ in own(film, rows, lines, speaker)) < needed * SPEECH_RATE:
        return "try"
    short = choice and sum(b - a for a, b in choice["spans"]) < min(LEAST, needed) * SPEECH_RATE
    return "try" if short else "original"


# ---------- Confirmed samples ----------
STEPS = "original", "german"        # the page before the translation, and the one after it
_LOCK = threading.Lock()


def load_choices(film):
    """asked: {step: key of the recognition it was confirmed for}, names: [key, {speaker: name}], choices: samples"""
    path = film.folder / "voices.json"
    return dict(dict(asked={}, names=[None, {}], modes=[None, {}], choices=[]), **(read_json(path) if path.is_file() else {}))


def confirmed(film, rows, lines):
    """{speaker: choice}. Samples are kept as times in the film, because numbers change with a new recognition."""
    who, found = {s["id"]: s["speaker"] for s in lines}, {}
    for c in load_choices(film)["choices"]:
        votes, owner = {}, []
        for a, b in c["spans"]:
            here = {}
            for r in rows:
                both = min(b, r["end_sample"]) - max(a, r["start_sample"])
                if both > 0:
                    here[who[r["id"]]] = here.get(who[r["id"]], 0) + both
            owner.append(max(sorted(here), key=here.get) if here else None)
            for s, n in here.items():
                votes[s] = votes.get(s, 0) + n
        if votes:
            speaker = max(sorted(votes), key=votes.get)
            # A line that was given to someone else is no sample of this voice anymore
            c = dict(c, spans=[span for span, s in zip(c["spans"], owner) if s == speaker])
            rank = (c["speaker"] == speaker, votes[speaker])
            if c["spans"] and (speaker not in found or rank > found[speaker][0]):
                found[speaker] = rank, c
    return {s: c for s, (_, c) in found.items()}


def names_of(film, chosen):
    """Names belong to the numbers of one recognition. Those of confirmed voices are found again after a new one."""
    key, names = load_choices(film)["names"]
    return {**{s: c["name"] for s, c in chosen.items()}, **(names if key == film.analysis["key"] else {})}


def modes_of(film):
    """{speaker: "original" or "base"}, only where the user has decided it. Valid for the numbers of one recognition."""
    key, modes = load_choices(film)["modes"]
    return modes if key == film.analysis["key"] else {}


def state(film, plan=None):
    """Changes whenever something the page can edit has changed, so an outdated page cannot overwrite it."""
    lines = (plan or load_plan(film))["lines"]
    known = load_choices(film)
    return digest([film.analysis["key"], known["choices"], known["names"], known["modes"], [[s["id"], s["speaker"], s["original"], s["german"], s["status"],
                   s.get("moved_from"), s.get("original_from"), s.get("german_from"), s.get("stale")] for s in lines]])[:16]


class Outdated(ValueError):
    pass


def save(film, data):
    """Bring the project to the state of the page. Whatever the page does not name goes back to where it was before.

    {"state": ..., "who": {line: speaker}, "original": {line: text}, "german": {line: text},
     "voices": {speaker: [sample]}, "names": {speaker: name}, "modes": {speaker: one of VOICES}, "done": step or null}"""
    with _LOCK:
        return _save(film, data)


def _save(film, data):
    fields = ("who", "original", "german", "voices", "names", "modes")
    if not isinstance(data, dict) or any(not isinstance(data.get(f), dict) for f in fields) or data.get("done") not in (None, *STEPS):
        raise ValueError("Invalid data")
    plan, rows = load_plan(film), film.analysis["segments"]
    if data.get("state") != state(film, plan):
        raise Outdated("outdated")
    index = {str(s["id"]): (i, s) for i, s in enumerate(plan["lines"])}
    if any(n not in index or not isinstance(v, str) for f in fields[:3] for n, v in data[f].items()):
        raise ValueError("Unknown line")
    speakers = {s["speaker"] for s in plan["lines"]} | {r["speaker"] for r in rows}
    if any(s not in speakers and not re.fullmatch(r"S\d{2,4}", s) for s in data["who"].values()):
        raise ValueError("Unknown speaker")
    if any(m not in VOICES for m in data["modes"].values()):
        raise ValueError("Unknown kind of voice")
    texts = {f: {n: " ".join(t.split()) for n, t in data[f].items()} for f in ("original", "german")}
    for n, text in texts["original"].items():
        if not 1 <= len(text) <= 400:
            raise ValueError(f"Line {n}: 1 to 400 characters")
    for n, text in texts["german"].items():
        i, s = index[n]
        there = s["german"], s.get("german_from", s)["german"]
        if text not in there:
            least, _, most = timing.text_limits(film, rows, i)
            least, most = min([least, *(len(t) for t in there if t)]), max(most, *map(len, there))    # what exists is allowed
            if not least <= len(text) <= most:
                raise ValueError(f"Line {n}: {least} to {most} characters")
    before = {s["id"]: s["speaker"] for s in plan["lines"]}
    for n, (_, s) in index.items():
        target = data["who"].get(n, s.get("moved_from", s["speaker"]))
        if target != s["speaker"]:
            move_lines(plan, {s["id"]}, target)
        edit_original(s, texts["original"].get(n))
        edit_german(s, texts["german"].get(n))
    now, known = confirmed(film, rows, [dict(s, speaker=before[s["id"]]) for s in plan["lines"]]), load_choices(film)
    spans = {f"{r['start_sample']}-{r['end_sample']}" for r in rows} | {f"{a}-{b}" for c in now.values() for a, b in c["spans"]}
    names = {s: v[:60].strip() for s, v in data["names"].items() if isinstance(v, str)}
    choices = []
    for speaker, keys in sorted(data["voices"].items()):
        if not isinstance(keys, list) or not keys or any(not isinstance(k, str) or k not in spans for k in keys):
            raise ValueError("Unknown sample")
        picked = sorted([int(n) for n in k.split("-")] for k in set(keys))
        if len(picked) > 1 and sum(b - a for a, b in picked) > LONGEST * SPEECH_RATE:
            raise ValueError(f"More than {LONGEST} seconds")
        choices.append(dict(speaker=speaker, name=names.get(speaker, ""), spans=picked))
    save_plan(film, plan)
    key = film.analysis["key"]
    asked = dict(known["asked"], **({data["done"]: key} if data.get("done") else {}))
    write_json(film.folder / "voices.json", dict(asked=asked, names=[key, names], modes=[key, data["modes"]], choices=choices))
    return state(film, plan)


# ---------- Two people in one line ----------
SHORTEST_HALF = .2       # seconds


def halves(row, k, number):
    """The row before and from word k on. Cut in the middle of the pause between both words."""
    words, at = row["words"], 0
    if not isinstance(k, int) or isinstance(k, bool) or not 0 < k < len(words):
        raise ValueError("Unknown word")
    for w in words[:k + 1]:
        found = row["text"].find(w["word"], at)
        if found < 0:
            raise ValueError("The words of this line are not clear enough to split it")
        start, at = found, found + len(w["word"])
    texts = row["text"][:start].strip(), row["text"][start:].strip()
    cut = round((words[k - 1]["end"] + words[k]["start"]) / 2 * SPEECH_RATE)
    if min(cut - row["start_sample"], row["end_sample"] - cut) < SHORTEST_HALF * SPEECH_RATE:
        raise ValueError("One half would be too short")
    return [dict(row, text=texts[0], end_sample=cut, end=cut / SPEECH_RATE, words=words[:k], whole=row),
            dict({n: v for n, v in row.items() if n != "whole"}, id=number, text=texts[1], start_sample=cut, start=cut / SPEECH_RATE, words=words[k:])]


def divide(film, data):
    """{"state": ..., "line": number, "word": first word of the second person, or null to put both halves together again}"""
    with _LOCK:
        plan, analysis = load_plan(film), film.analysis
        if not isinstance(data, dict) or data.get("state") != state(film, plan):
            raise Outdated("outdated")
        rows, number = analysis["segments"], data.get("line")
        i = next((i for i, r in enumerate(rows) if r["id"] == number), None)
        if i is None:
            raise ValueError("Unknown line")
        if data.get("word") is None:
            whole = rows[i].get("whole")
            if not whole:
                raise ValueError("This line was not split")
            gone = {r["id"] for r in rows if r["id"] != number and whole["start_sample"] <= r["start_sample"] < whole["end_sample"]}
            rows = [whole if r["id"] == number else r for r in rows if r["id"] not in gone]
            join_line(plan, rows, number, gone)
        else:
            parts = halves(rows[i], data["word"], max(r["id"] for r in rows) + 1)
            rows = [*rows[:i], *parts, *rows[i + 1:]]
            split_line(plan, rows, number, parts)
        analysis = dict(analysis, segments=rows)
        write_json(film.folder / "analysis.json", analysis)
        save_plan(film, plan)
        return state(film, plan)


def waiting(film, step="german"):
    """A new recognition can find other people, so it asks again. Confirmed samples are kept."""
    return load_choices(film)["asked"].get(step) != film.analysis["key"]


def ask_again(film, step="german"):
    """There are new translations that nobody has seen yet."""
    known = load_choices(film)
    if known["asked"].pop(step, None):
        write_json(film.folder / "voices.json", known)


# ---------- Pictures ----------
def moments(rows):
    """Numbers of the pictures to look at: one per second of a line, at least one."""
    wanted = {}
    for r in rows:
        first, last = int(np.ceil(r["start"] / STEP)), int(r["end"] / STEP)
        for n in list(range(first, last + 1))[1 if last - first > 2 else 0::2] or [round((r["start"] + r["end"]) / 2 / STEP)]:
            wanted.setdefault(n, r["id"])
    return wanted


def pictures(film, wanted, tick):
    """Yield (number, RGB picture). Picture n shows the film at n * STEP seconds."""
    video = film.project["media"]["video_stream"]
    probe = subprocess.run([str(config.tool("ffprobe")), "-v", "error", "-select_streams", str(video), "-show_entries",
                            "stream=width,height,sample_aspect_ratio:stream_side_data=rotation", "-of", "default=nw=1", film.project["source"]["path"]],
                           capture_output=True, check=True, text=True, timeout=60).stdout
    info = dict(row.split("=", 1) for row in probe.splitlines() if "=" in row)
    ratio = [int(n) for n in re.findall(r"\d+", info.get("sample_aspect_ratio", ""))]
    w, h = int(info["width"]) * (ratio[0] / ratio[1] if len(ratio) == 2 and all(ratio) else 1), int(info["height"])
    if abs(int(float(info.get("rotation", 0)))) % 180 == 90:
        w, h = h, w
    height = max(2, round(WIDTH * h / w / 2) * 2)
    # round=up: the last picture that is already visible at this time, as in a player
    cmd = [str(config.tool("ffmpeg")), "-v", "error", "-nostdin", "-i", film.project["source"]["path"], "-map", f"0:{video}", "-an", "-sn",
           "-vf", f"fps={round(1 / STEP)}:start_time=0:round=up,scale={WIDTH}:{height}:flags=bicubic,setsar=1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size, last = WIDTH * height * 3, max(wanted)
    with tempfile.TemporaryFile() as errors:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        try:
            for n in range(last + 1):
                raw = p.stdout.read(size)
                if len(raw) < size:
                    if p.wait() or n == 0:
                        errors.seek(0)
                        raise RuntimeError(f"FFmpeg cannot read the picture: {errors.read()[-300:].decode(errors='replace')}")
                    break
                if n % 20 == 0:
                    tick()
                if n in wanted:
                    yield n, np.frombuffer(raw, "uint8").reshape(height, WIDTH, 3)
        finally:
            p.stdout.close()
            if p.poll() is None:
                p.kill()
            p.wait()


def jpeg(picture, box=None):
    from PIL import Image
    image = Image.fromarray(picture) if isinstance(picture, np.ndarray) else Image.open(io.BytesIO(picture)).convert("RGB")
    if box:
        image = image.crop(box).resize((320, 320), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return out.getvalue()


def look(film, rows, tick, progress):
    """Pictures of all lines and the faces in them. Done once per recognition."""
    folder = film.folder / "casting"
    folder.mkdir(exist_ok=True)
    try:
        finder, problem = faces.Finder(), None
    except Exception as exc:      # the pictures of the scenes help without faces, too
        finder, problem = None, f"No faces: {type(exc).__name__}: {exc}"
    key = digest([VERSION, faces.VERSION, film.analysis["key"], film.project["source"]["sha256"], finder is not None])
    mark, store = folder / "pictures.json", folder / "faces.npy"
    if mark.is_file() and store.is_file():
        saved = read_json(mark)
        if saved["key"] == key:
            return saved["pictures"], np.load(store, allow_pickle=False), problem
    mark.unlink(missing_ok=True)
    for old in folder.glob("picture_*.jpg"):
        old.unlink()
    print("[Movie Translator] Looking for the people in the film", flush=True)
    wanted, found, seen = moments(rows), [], []
    for picture_number, picture in pictures(film, wanted, tick):
        (folder / f"picture_{picture_number:05d}.jpg").write_bytes(jpeg(picture))
        seen.append(picture_number)
        if finder:
            tick()
            h, w = picture.shape[:2]
            for f in finder(picture):
                f = f.copy()
                f[0:14:2] /= w
                f[1:14:2] /= h
                found.append(np.concatenate([[picture_number], f]))
        progress(len(seen), len(wanted))
    table = np.array(found, "float32").reshape(-1, 144)
    np.save(store, table)
    write_json(mark, dict(key=key, pictures=seen))
    return seen, table, problem


def portraits(folder, table, mine):
    """Large, frontal and typical pictures of one person, from different parts of the film."""
    center = table[mine, 16:].mean(axis=0)

    def quality(i):
        f = table[i]
        turned = abs((f[5] + f[7]) / 2 - f[9]) / max(f[3], 1e-6)    # the nose sits between the eyes
        return float(f[16:] @ center) + min(f[4], .5) - 2 * turned

    order, chosen = sorted(mine, key=lambda i: (-quality(i), i)), []
    for apart in (APART, 0):
        for i in order:
            if len(chosen) < PORTRAITS and all(table[i, 0] != table[j, 0] and abs(table[i, 0] - table[j, 0]) * STEP >= apart for j in chosen):
                chosen.append(i)
    return chosen


def cast(film, tick=lambda: None, progress=lambda done, total: None):
    """Everything the page shows. Returns (data, problem)"""
    plan, rows = load_plan(film), film.analysis["segments"]
    seen, table, problem = look(film, rows, tick, progress)
    folder, who = film.folder / "casting", {s["id"]: s["speaker"] for s in plan["lines"]}
    row_of = {r["id"]: r for r in rows}
    owner = moments(rows)
    for n in {*seen, *(int(n) for n in table[:, 0])} - set(owner):       # the pictures are older than a split line
        owner[n] = min(rows, key=lambda r: max(r["start"] - n * STEP, n * STEP - r["end"]))["id"]
    owners = [owner[int(n)] for n in table[:, 0]]
    groups, person = faces.assign(table[:, 16:], owners, who)
    chosen, x = confirmed(film, rows, plan["lines"]), read_speech(film.speech)
    for old in folder.glob("person_*.jpg"):
        old.unlink()
    names, modes, people, extra = names_of(film, chosen), modes_of(film), [], []
    (good, slight), facts = ({n for _, n, _ in pool} for pool in sound(film, rows, set(who))), {}
    face_of = {}             # whose face is the largest in the picture of a line
    for i in sorted(range(len(table)), key=lambda i: table[i, 4]):
        for s, g in person.items():
            if groups[i] == g:
                face_of.setdefault(owners[i], {})[s] = i
    picture_of = {}
    for n in seen:
        picture_of.setdefault(owner[n], n)
    active = [s for s in plan["lines"] if s["status"] != "original"]
    for speaker in sorted({s["speaker"] for s in active}, key=lambda n: (-sum(s["speaker"] == n for s in active), n)):
        pool = clean(film, rows, {n for n, s in who.items() if s == speaker})
        usual = {r["id"] for r in automatic(own(film, rows, plan["lines"], speaker))}
        fixed = chosen[speaker]["spans"] if speaker in chosen else []
        mine = [i for i in range(len(table)) if speaker in person and groups[i] == person[speaker]]
        pitch = {n: timing.pitch(x[r["start_sample"]:r["end_sample"]], SPEECH_RATE) for _, n, r in pool if n in usual or r["end"] - r["start"] >= SHORTEST}
        known = sorted(p for p in pitch.values() if p is not None)
        middle, visible = known[len(known) // 2] if known else None, {}
        for i in mine:
            n = owners[i]
            if n not in visible or table[i, 4] > table[visible[n], 4]:
                visible[n] = i
        off = {n: None if p is None or middle is None else float(p - middle) for n, p in pitch.items()}
        value = {n: min(row_of[n]["end"] - row_of[n]["start"], 6) + (1.5 if n in visible else 0) - .4 * abs(off[n] or 0) for n in pitch}
        offered = sorted(usual) + [n for n in sorted(value, key=lambda n: (-value[n], n)) if n not in usual]
        for n in {s["id"] for s in plan["lines"] if s["speaker"] == speaker}:
            face = visible.get(n)
            facts[n] = dict(offered=n in offered[:OFFERED], high=bool((off.get(n) or 0) > 4),
                            picture=None if face is None else int(table[face, 0]),
                            box=None if face is None else [round(float(v) * 100, 2) for v in table[face, 1:5]])
        # Samples from an earlier recognition need not match a line of this one
        keys = {f"{r['start_sample']}-{r['end_sample']}" for r in rows}
        for a, b in fixed:
            if f"{a}-{b}" not in keys:
                r = max(rows, key=lambda r: min(b, r["end_sample"]) - max(a, r["start_sample"]))
                extra.append(dict(key=f"{a}-{b}", speaker=speaker, start=a / SPEECH_RATE, samples=b - a, text=r["text"],
                                  picture=min(seen, key=lambda n: abs(n * STEP - (a + b) / 2 / SPEECH_RATE), default=None)))
        shown = []
        for k, i in enumerate(portraits(folder, table, mine) if mine else []):
            raw = (folder / f"picture_{int(table[i, 0]):05d}.jpg").read_bytes()
            w, h = _size(raw)
            left, top, wide, high = table[i, 1] * w, table[i, 2] * h, table[i, 3] * w, table[i, 4] * h
            half = min(high * 1.05, w / 2, h / 2)
            cx, cy = min(max(left + wide / 2, half), w - half), min(max(top + high / 2, half), h - half)
            (folder / f"person_{len(people)}_{k}.jpg").write_bytes(jpeg(raw, tuple(int(v) for v in (cx - half, cy - half, cx + half, cy + half))))
            shown.append(f"person_{len(people)}_{k}.jpg")
        people.append(dict(speaker=speaker, name=names.get(speaker, ""), mode=modes.get(speaker), portraits=shown,
                           twins=sorted(s for s, g in person.items() if s != speaker and g == person.get(speaker)),
                           selected=[f"{a}-{b}" for a, b in fixed]))
    lines = []
    for i, s in enumerate(plan["lines"]):
        r, there, speaker, fact = row_of[s["id"]], face_of.get(s["id"], {}), s["speaker"], facts[s["id"]]
        # Only a hint: often somebody can be seen who does not speak
        other = None if not there or speaker in there or speaker not in person else max(there, key=lambda p: table[there[p], 4])
        least, easy, most = timing.text_limits(film, rows, i)
        lines.append(dict(id=s["id"], key=f"{r['start_sample']}-{r['end_sample']}", start=r["start"], samples=r["end_sample"] - r["start_sample"],
                          speaker=speaker, speaker_from=s.get("moved_from", speaker), original=s["original"], original_from=s.get("original_from", s)["original"],
                          german=s["german"], german_from=s.get("german_from", s)["german"], limits=[least, easy, most], stale=bool(s.get("stale")), by_hand=s["by_hand"],
                          words=[w["word"] for w in r["words"]], split="whole" in r, kept=s["status"] == "original", clean=s["id"] in good, slight=s["id"] in slight, offered=fact["offered"], high=fact["high"], box=fact["box"], other=other,
                          picture=fact["picture"] if fact["picture"] is not None else int(table[there[other], 0]) if other else picture_of.get(s["id"])))
    alike = film.folder / "known.json"
    alike = read_json(alike) if alike.is_file() else {}
    for p in people:
        p["like"] = alike.get("like", {}).get(p["speaker"]) if alike.get("key") == film.analysis["key"] else None
    data = dict(page=PAGE, film=film.project["source"]["name"], longest=LONGEST, least=min(LEAST, enough()), enough=enough(), base=bool(base.voices()), faces=problem is None, state=state(film, plan),
                taken=sorted({r["speaker"] for r in rows} | {s["speaker"] for s in lines} | {s["speaker_from"] for s in lines}),
                stamp=digest([film.analysis["key"], sorted(who.items())])[:10], people=people, lines=lines, extra=extra)
    write_json(folder / "casting.json", data)
    return data, problem


def _size(raw):
    from PIL import Image
    return Image.open(io.BytesIO(raw)).size


def sample(film, key):
    """One sample as WAV, at an even loudness for listening."""
    import soundfile as sf
    a, b = (int(n) for n in key.split("-"))
    y = read_speech(film.speech)[a:b]
    if not len(y) or b - a > 60 * SPEECH_RATE:
        raise ValueError("Invalid sample")
    y = y * min(8., .1 / (np.sqrt(np.mean(y ** 2)) + 1e-6), .9 / (np.max(np.abs(y)) + 1e-6))
    out = io.BytesIO()
    sf.write(out, y, SPEECH_RATE, subtype="PCM_16", format="WAV")
    return out.getvalue()
