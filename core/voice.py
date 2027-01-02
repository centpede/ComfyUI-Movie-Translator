"""Speak every German line with the voice of its original speaker."""
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

import numpy as np

from . import base, casting, config, group, timing
from .checker import Checker, fold, judge
from .files import RATE, digest, read_json, read_mono, read_speech, sha, write_json, write_mono
from .film import SPEECH_RATE
from .numbers import spoken
from .plan import load_plan, save_plan
from .translation import shorten

MODEL = "Confucius4-0267ef80"
OWN = "own recording"
ACCENT = .25             # share of the words with an accent from which a person needs a base voice
MIN_REFERENCE = .4       # seconds of original voice, below that there is nothing to clone


# ---------- Takes ----------
def own_recordings(film):
    """{second of the film: file} from own/0h40m38s.wav. Named by time, because numbers of lines change with a new recognition."""
    found = {}
    for path in sorted((film.folder / "own").glob("*.wav")):
        m = re.fullmatch(r"(\d+)h(\d+)m(\d+)s", path.stem, re.I)
        if m:
            found[int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])] = path
    return found


def load_takes(film):
    """All takes. Those from a voice sample or an own recording that is no longer in use are marked with old_voice."""
    takes, used = {}, film.takes / "voices.json"
    used = read_json(used) if used.is_file() else {}
    own = {sha(path) for path in own_recordings(film).values()}
    for path in sorted(film.takes.glob("*/take.json")):
        t = read_json(path)
        if t["id"] != path.parent.name or t["id"] != digest(t["spec"])[:10]:
            raise ValueError(f"Take was modified: {path}")
        takes[t["id"]] = dict(t, old_voice=used.get(t["spec"]["speaker"], t["spec"]["voice"]) != t["spec"]["voice"]
                             or t["spec"]["model"] == OWN and t["spec"]["own"] not in own)
    return takes


def current(line, take):
    """Does a take still belong to the text and speaker of this line?"""
    s = take["spec"]
    return s["line"] == line["id"] and s["speaker"] == line["speaker"] and s["text"] == line["german"] and s["say"] == spoken(line["german"])


def fresh(line, take):
    """Current, and spoken with the present voice of the speaker. Otherwise one person would speak with two voices."""
    return current(line, take) and not take.get("old_voice")


def misheard(take):
    """How far the heard text is from the wanted one. 0: every word was understood and only the ending is unsure."""
    if take.get("check") == "ending_unclear":
        return 0.
    return 2. - difflib.SequenceMatcher(None, fold(take["spec"]["text"]), fold(take.get("heard") or ""), autojunk=False).ratio()


def ranked(line, takes):
    """Best take first. An own recording always wins, takes without a score come last, the best understood of them first."""
    ready = [t for t in takes.values() if fresh(line, t) and t["status"] == "ready"]
    return sorted(ready, key=lambda t: (t["spec"]["model"] != OWN, t.get("score") is None, misheard(t) if t.get("score") is None else t["score"], t["id"]))


def numbered(film, line, takes):
    """Assign T1, T2 ... once and remember them, so later runs never renumber."""
    path = film.review / "numbers.json"
    path.parent.mkdir(exist_ok=True)
    book = read_json(path) if path.exists() else {}
    row = book.setdefault(str(line["id"]), [])
    row += [t["id"] for t in sorted(ranked(line, takes), key=lambda t: (t["spec"]["seed"], t["id"])) if t["id"] not in row]
    write_json(path, book)
    return {i + 1: takes[t] for i, t in enumerate(row) if t in takes and current(line, takes[t]) and takes[t]["status"] == "ready"}


def score(take):
    """Smaller is better. This only sorts, it does not replace listening."""
    if take["status"] != "ready" or take.get("check") not in ("ok", "ending_unchecked", "similar"):
        return None
    aim, way = take.get("aim"), take["spec"].get("way", "")
    wanted = aim[0] if aim else take.get("speaker_pitch")
    there = take["height"] if aim else take.get("pitch")
    off = abs(there - wanted) if there is not None and wanted is not None else 4.
    foreign = 4 if take.get("german", 0) < 0 else 0         # only measured for people with little original speech
    if aim:             # with a base voice, takes differ much more in how close they come to the original line
        off = min(off, 12) + min(abs(take["effort"] - aim[1]), 12) / 2 + (8 if way is None else 0)
    return round((off if aim else min(off, 12)) + 6 * abs(take["tempo"] - 1) + 4 * abs(take.get("late") or 0) + (1 if take["clipped"] > 2 else 0) + foreign
                 + {"ok": 0, "ending_unchecked": .5, "similar": 1.5}[take["check"]], 3)


# ---------- Voices ----------
def reference(film, rows, lines, speaker, choices=None):
    """The confirmed samples of a speaker, or else the longest clean lines, about 6 to 10 seconds."""
    x, sr = read_speech(film.speech), SPEECH_RATE
    mine, choice = {s["id"] for s in lines if s["speaker"] == speaker}, (choices or {}).get(speaker)
    spans = choice["spans"] if choice else [[r["start_sample"], r["end_sample"]] for r in casting.automatic(casting.own(film, rows, lines, speaker))]
    pieces = [x[a:b] for a, b in spans if len(x[a:b])]
    total = sum(map(len, pieces))
    if total < MIN_REFERENCE * sr:
        return None
    parts = []
    for y in pieces:
        y, n = y.copy(), min(80, len(y) // 2)
        y[:n] *= np.linspace(0, 1, n)
        y[-n:] *= np.linspace(1, 0, n)
        parts += [y, np.zeros(round(.12 * sr), "float32")]
    clip = np.concatenate(parts[:-1])
    film.voices.mkdir(exist_ok=True)
    path = film.voices / f"{digest([speaker, sorted(mine), digest(clip.tolist())])[:10]}.wav"
    write_mono(path, clip, sr)
    return dict(path=path, sha256=sha(path), seconds=total / sr, pitch=timing.pitch(clip, sr), confirmed=bool(choice))


def confucius_python(folder):
    folder = Path(folder)
    found = [folder / ".venv/Scripts/python.exe", folder / ".venv/bin/python"]
    return next((p for p in found if p.is_file() and (folder / "confuciustts").is_dir()), None)


def confucius_env(base):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    if (base / "hf").is_dir():
        env.update(HF_HOME=str(base / "hf"), HF_HUB_OFFLINE="1")
    return env


def run_confucius(jobs, film, tick, progress=lambda done, total: None):
    """One process for all lines, so the model loads only once. Returns {id: {ok, ...}}"""
    base, device = Path(config.settings()["confucius_dir"]), config.settings()["device"]
    python = confucius_python(base)
    batch = film.takes / f"batch-{uuid.uuid4().hex[:8]}.json"
    write_json(batch, jobs)
    log, limit = batch.with_suffix(".log"), time.monotonic() + 900 + 180 * len(jobs)
    with log.open("wb") as stream:
        p = subprocess.Popen([str(python), str(config.PACKAGE / "scripts/confucius_worker.py"), str(base), str(batch), "--device", device],
                             cwd=str(base), env=confucius_env(base), stdout=stream, stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                tick()
                progress(sum(Path(job["out"]).is_file() for job in jobs), len(jobs))
                if time.monotonic() > limit:
                    raise RuntimeError(f"Confucius4 takes too long, see {log}")
                time.sleep(.5)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    result = batch.with_suffix(".result.json")
    done = read_json(result) if result.exists() else {}
    if p.returncode and not done:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
        done = {job["id"]: dict(ok=False, error=f"Confucius4 stopped: {' '.join(tail)[:300]} | {log}") for job in jobs}
    return done


def accents(film):
    """{speaker: voice sample with which the original voice had an accent}"""
    path = film.takes / "accents.json"
    return read_json(path) if path.is_file() else {}


def find_accents(film, tried):
    """Which people sound foreign with their little original speech? Remembers them and returns {speaker: share of the words}.

    One decision per person, because a person must not change the voice from line to line."""
    plan, takes, found = load_plan(film), load_takes(film), {}
    for name, sample in tried.items():
        bad = total = 0
        for s in plan["lines"]:
            best = ranked(s, takes) if s["speaker"] == name and s["status"] == "open" else []
            if best and best[0]["spec"]["model"] != OWN and "german" in best[0]:
                n = len(s["german"].split())
                total += n
                bad += n * (best[0]["german"] < 0 or best[0]["check"] == "mismatch")
        if total and bad / total > ACCENT:
            found[name] = bad / total
    if found:
        write_json(film.takes / "accents.json", dict(accents(film), **{name: tried[name] for name in found}))
    return found


# ---------- Recording ----------
def fit_take(folder, limit, longest, lips, ffmpeg, extra=None):
    """Turn the raw model output into take.wav with the right start and length."""
    x = read_mono(folder / "raw.wav")
    lead, span = lips or (0., None)
    cut = round(lead * RATE)
    y, tempo = timing.fit(x, max(limit - cut, RATE // 10), max(longest - cut, RATE // 10), span, ffmpeg, folder)
    if y is None and cut:
        lead = 0.        # better a little early than no German line at all
        y, tempo = timing.fit(x, limit, longest, span, ffmpeg, folder)
    if y is None and extra:
        # Last resort for lines like "Ridiculous!" between two other voices: overlap them for a moment.
        for early in (0., extra[0]):
            lead, room = -early, longest + round((early + extra[1]) * RATE)
            y, tempo = timing.fit(x, room, room, span, ffmpeg, folder)
            if y is not None:
                break
    if y is None:
        return dict(status="too_long", timing=timing.VERSION, tight=timing.TIGHT if extra else 0, needed_tempo=round(tempo, 3))
    write_mono(folder / "take.wav", y)
    late = None if span is None else round(lead + len(y) / RATE - timing.LEAD_OUT - (lips[0] + timing.LEAD_IN + span), 3)
    return dict(status="ready", timing=timing.VERSION, sha256=sha(folder / "take.wav"), seconds=round(len(y) / RATE, 3), lead=round(lead, 4),
                late=late, tempo=round(tempo, 3), clipped=int(np.sum(np.abs(y) >= .999)), pitch=timing.pitch(y, RATE))


def patterns(film, rows, i, line, voice, count, ffmpeg):
    """For a person with a base voice: [(what the take is made of, sound file that shows how to speak or None)], and the aim."""
    x_row, short = rows[i], len(line["original"].split()) <= 2
    aim = base.target(film, x_row, voice["usual"], short)
    ways, clean = base.fitting(aim, voice["usual"]), {r["id"]: r for r in voice["lines"]}
    row, there = clean.get(x_row["id"]), timing.manner(read_speech(film.speech)[x_row["start_sample"]:x_row["end_sample"]], SPEECH_RATE)[0]
    if short and (row is None or there is None or aim[0] is not None and there < aim[0] - 2):
        # Mumbled. The longest other line of the person shows better how to speak.
        row = next((r for r in voice["lines"] if len(r["text"].split()) > 2), row)
    span = [row["start_sample"], min(row["end_sample"], row["start_sample"] + base.LONGEST_LINE * SPEECH_RATE)] if row else None
    out = []
    for k in range(count):
        way = base.WAYS[k % len(base.WAYS)]
        if way is None:
            out.append((None, None))
        else:
            chosen, part = ways[min(way[0], len(ways) - 1)], span if way[1] else None
            out.append(([base.VERSION, *chosen, part], lambda chosen=chosen, part=part: str(base.pattern(film, chosen, part, ffmpeg))))
    return out, [aim[0], aim[2]]


def _record(film, takes, seed, checker, synth, tick, progress, only=None, tight=False, tried=None):
    plan, rows = load_plan(film), film.analysis["segments"]
    missing = [str(s["id"]) for s in plan["lines"] if s["status"] == "open" and not s["german"]]
    if missing:
        raise ValueError("Lines without German text: " + ", ".join(missing))
    ffmpeg = config.tool("ffmpeg")
    if synth is run_confucius and not confucius_python(config.settings()["confucius_dir"]):
        raise FileNotFoundError(f"Confucius4-TTS is not installed in {config.settings()['confucius_dir']}. Run scripts/Install-Confucius4.ps1")
    film.takes.mkdir(exist_ok=True)
    accent, tried = accents(film), {} if tried is None else tried
    notes, voices, choices, modes = [], {}, casting.confirmed(film, rows, plan["lines"]), casting.modes_of(film)
    for name in sorted({s["speaker"] for s in plan["lines"] if s["status"] == "open"}):
        kind = modes.get(name)
        if kind in group.MEMBERS and len(group.members(kind)) >= group.FEWEST:
            # Needs no sample of the original. The name of the voice holds the members, so takes of different groups never mix.
            voices[name] = dict(sha256=f"{kind}:{digest([group.VERSION, group.members(kind)])[:16]}", pitch=None, group=kind)
            notes.append(f"Speaker {name}: a group of {len(group.members(kind))} German base voices, set by you")
            continue
        voices[name] = reference(film, rows, plan["lines"], name, choices)
        if voices[name] is None:
            notes.append(f"Speaker {name}: too little clean speech to clone, the original sound stays")
        else:
            notes.append(f"Speaker {name}: voice from {voices[name]['seconds']:.1f} s of original sound{', confirmed by you' if voices[name].get('confirmed') else ''}")
            kind = casting.voice_of(film, rows, plan["lines"], name, choices.get(name), modes.get(name))
            if kind == "try" and accent.get(name) != voices[name]["sha256"]:
                notes[-1] += ", little speech, but no accent found"
                tried[name] = voices[name]["sha256"]
            elif kind != "original":
                notes[-1] += ", spoken after a German base voice" + (" because the original voice had an accent" if kind == "try" else "")
                # Another name for the voice, so that takes of both kinds never mix
                voices[name].update(sha256=f"base:{voices[name]['sha256']}", lines=[r for *_, r in casting.own(film, rows, plan["lines"], name)],
                                    usual=timing.manner(read_mono(voices[name]["path"], SPEECH_RATE), SPEECH_RATE)[0])
    used = film.takes / "voices.json"
    write_json(used, dict(read_json(used) if used.is_file() else {}, **{name: v["sha256"] for name, v in voices.items() if v}))
    jobs, slots, refit, fresh_takes, choirs, reused, own = [], {}, [], [], {}, 0, own_recordings(film)
    for second in own:
        if sum(int(r["start"]) == second for r in rows) != 1:
            notes.append(f"Own recording {own[second].name}: no single line starts in this second, so it is not used")
    for i, s in enumerate(plan["lines"]):
        voice = voices.get(s["speaker"])
        if s["status"] != "open" or voice is None or only is not None and s["id"] not in only:
            continue
        limit, longest = timing.slot(film, rows, i)
        if limit < .2 * RATE:
            notes.append(f"Line {s['id']}: the time span is too short")
            continue
        spec = dict(line=s["id"], speaker=s["speaker"], text=s["german"], say=spoken(s["german"]), limit=limit, voice=voice["sha256"])
        seeds, aim, shown = [seed + 1000 * s["round"] + k for k in range(takes)], None, {}
        if "lines" in voice:
            seeds = [seed + 1000 * s["round"] + k for k in range(max(3, takes + 1))]
            ways, aim = patterns(film, rows, i, s, voice, len(seeds), ffmpeg)
            specs = [dict(spec, seed=n, model=MODEL, way=way) for n, (way, _) in zip(seeds, ways)]
            shown = {n: make for n, (_, make) in zip(seeds, ways) if make}
        elif "group" in voice:
            specs = [dict(spec, seed=n, model=MODEL, group=group.phrases(film, rows[i], voice["group"])) for n in seeds]
        else:
            specs = [dict(spec, seed=n, model=MODEL) for n in seeds]
        mine = own.get(int(rows[i]["start"]))
        if mine and sum(int(r["start"]) == int(rows[i]["start"]) for r in rows) == 1:
            specs.append(dict(spec, seed=0, model=OWN, own=sha(mine)))
        for spec in specs:
            tid = digest(spec)[:10]
            folder = film.takes / tid
            old = read_json(folder / "take.json") if (folder / "take.json").exists() else None
            raw = (folder / "raw.wav").is_file()
            slots[tid] = (spec, limit, longest, timing.mouth(film, rows[i]), voice["pitch"], timing.borrow(rows, i) if tight else None, aim)
            if old and raw and old["status"] in ("ready", "too_long"):
                if old["timing"] == timing.VERSION and (old["status"] == "too_long" and not (tight and old.get("tight") != timing.TIGHT) or old["status"] == "ready" and (folder / "take.wav").is_file() and sha(folder / "take.wav") == old["sha256"]):
                    reused += 1
                else:
                    refit.append(tid)
                continue
            if spec["model"] == OWN:
                folder.mkdir(exist_ok=True)
                write_mono(folder / "raw.wav", read_mono(mine))
                refit.append(tid)
                continue
            if raw and old is None:
                refit.append(tid)       # spoken in a run that was stopped before the take was finished
                continue
            (folder / "raw.wav").unlink(missing_ok=True)
            folder.mkdir(exist_ok=True)
            fresh_takes.append(tid)
            if "group" in spec:
                choirs[tid] = []
                for name, span in spec["group"]:
                    out = folder / f"{name}.wav"
                    out.unlink(missing_ok=True)
                    choirs[tid].append((f"{tid}-{name}", out))
                    jobs.append(dict(id=f"{tid}-{name}", text=spec["say"], reference=str(base.pattern(film, (name, span, 0.), None, ffmpeg)), seed=spec["seed"], out=str(out)))
                continue
            jobs.append(dict(id=tid, text=spec["say"], reference=str(voice["path"]), seed=spec["seed"], out=str(folder / "raw.wav"),
                             **(dict(pattern=shown[spec["seed"]]()) if spec["seed"] in shown else {})))
    if jobs:
        print(f"[Movie Translator] Speaking {len(fresh_takes)} takes", flush=True)
    done = synth(jobs, film, tick, progress) if jobs else {}
    failed = []
    for tid in [*refit, *fresh_takes]:
        tick()
        spec, limit, longest, lips, height, extra, aim = slots[tid]
        try:
            if tid in choirs:
                spoke = [out for job, out in choirs[tid] if done.get(job, {}).get("ok")]
                if len(spoke) < max(group.FEWEST, len(choirs[tid]) / 2):       # one or two missing voices are not noticed in a group
                    raise ValueError(next((done[job]["error"] for job, _ in choirs[tid] if "error" in done.get(job, {})), "no result from Confucius4"))
                write_mono(film.takes / tid / "raw.wav", group.together([read_mono(out) for out in spoke]))
                for _, out in choirs[tid]:
                    out.unlink(missing_ok=True)
            elif tid not in refit and not done.get(tid, {}).get("ok"):
                raise ValueError(done.get(tid, {}).get("error", "no result from Confucius4"))
            result = fit_take(film.takes / tid, limit, longest, lips, ffmpeg, extra)
            if aim and result["status"] == "ready":
                height, _, force = timing.manner(read_mono(film.takes / tid / "take.wav", SPEECH_RATE), SPEECH_RATE)
                result.update(aim=aim, height=height, effort=force)
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            result = dict(status="failed", error=f"{type(exc).__name__}: {exc}"[:600])
            failed.append(f"Line {spec['line']}: {result['error']}")
        if spec["model"] == OWN:
            notes.append(f"Line {spec['line']}: " + ("own recording used" if result["status"] == "ready" else "the own recording does not fit into the time span"))
        write_json(film.takes / tid / "take.json", dict(result, id=tid, spec=spec, speaker_pitch=height))
    if failed and len(failed) == len(fresh_takes) + len(refit):
        raise RuntimeError(f"All {len(failed)} takes failed. First reason: {failed[0]}")
    listen_for = {t for t, (spec, *_, aim) in slots.items() if spec["model"] != OWN and (aim or spec["speaker"] in tried)}
    pending = [t for t in load_takes(film).values() if t["status"] == "ready" and ("check" not in t or t["id"] in listen_for and "german" not in t)]
    if pending:
        print(f"[Movie Translator] Checking {len(pending)} takes", flush=True)
        with checker() as listen:
            for n, t in enumerate(pending):
                tick()
                progress(n, len(pending))
                path = film.takes / t["id"] / "take.wav"
                if "check" not in t:
                    heard, tails = listen(path, t["spec"]["text"])
                    t.update(heard=heard, check=judge(t["spec"]["text"], heard, tails, t["seconds"]))
                if t["id"] in listen_for:
                    t["german"] = listen.german(path)
                t["score"] = score(t)
                t.pop("old_voice", None)
                write_json(film.takes / t["id"] / "take.json", t)
    return [f"New: {len(fresh_takes)}, only adjusted: {len(refit)}, unchanged: {reused}, failed: {len(failed)}", *notes, *failed]


def too_long(plan, takes):
    """Automatic texts that fit in no take: {line: smallest tempo that would be needed}"""
    out = {}
    for s in plan["lines"]:
        mine = [t for t in takes.values() if fresh(s, t)]
        if s["status"] == "open" and not s["by_hand"] and mine and all(t["status"] == "too_long" for t in mine):
            out[s["id"]] = min(t["needed_tempo"] for t in mine)
    return out


def record(film, takes=2, seed=42, checker=None, synth=run_confucius, ask=None, tick=lambda: None, progress=lambda done, total: None):
    """Record all open lines. Lines that are too long are shortened and spoken again, at most twice."""
    checker = checker or (lambda: Checker(config.tool("checker_model"), config.settings()["device"]))
    tried, changes = {}, []
    report = _record(film, takes, seed, checker, synth, tick, progress, tried=tried)
    found_accents = find_accents(film, tried)
    if found_accents:
        changes.append("Accent with the original voice: " + ", ".join(f"{name} {share:.0%}" for name, share in found_accents.items()) + " of the words, spoken again after a German base voice")
        report = _record(film, takes, seed, checker, synth, tick, progress)
    for _ in range(2):
        plan = load_plan(film)
        late = too_long(plan, load_takes(film))
        if not late:
            break
        # There is hardly a shorter word with the same meaning, so speak a single word again before replacing it.
        words = {s["id"] for s in plan["lines"] if s["id"] in late and len(s["german"].split()) == 1}
        if words:
            _record(film, takes + 3, seed, checker, synth, tick, progress, words, True)
            late = too_long(plan, load_takes(film))
            saved = [str(n) for n in sorted(words - set(late))]
            changes.append(f"Single words spoken again: {len(words)}, now fitting: {', '.join(saved) or 'none'}")
            if not late:
                break
        lines = [s for s in plan["lines"] if s["id"] in late]
        before = {s["id"]: s["german"] for s in lines}
        try:
            shorten(plan, lines, {s["id"]: max(6, int(len(s["german"]) * 1.15 / late[s["id"]])) for s in lines}, ask)
        except (RuntimeError, json.JSONDecodeError) as exc:
            changes.append(f"Shortening failed: {exc}")
        new = [f"Line {s['id']} shortened: {before[s['id']]} -> {s['german']}" for s in lines if s["german"] != before[s["id"]]]
        if not new:
            break
        save_plan(film, plan)
        changes += new
        report = _record(film, takes, seed, checker, synth, tick, progress)
    # Whatever is still too long may now overlap its neighbors a little.
    plan, found = load_plan(film), load_takes(film)
    stuck = {s["id"] for s in plan["lines"] if s["status"] == "open" and not ranked(s, found)
             and any(fresh(s, t) and t["status"] == "too_long" and t.get("tight") != timing.TIGHT for t in found.values())}
    if stuck:
        _record(film, takes, seed, checker, synth, tick, progress, stuck, True)
        found = load_takes(film)
        saved = [str(s["id"]) for s in plan["lines"] if s["id"] in stuck and ranked(s, found)]
        changes.append(f"Very short lines: {len(stuck)}, fitted with a slight overlap: {', '.join(saved) or 'none'}")
    # The model drawls single words now and then. Other takes of the same word are often much shorter.
    slow = {s["id"] for s in plan["lines"] if s["status"] == "open" and not ranked(s, found)
            and any(fresh(s, t) and t["status"] == "too_long" for t in found.values())}
    if slow:
        _record(film, takes + 3, seed, checker, synth, tick, progress, slow, True)
        found = load_takes(film)
        saved = [str(s["id"]) for s in plan["lines"] if s["id"] in slow and ranked(s, found)]
        changes.append(f"Slowly spoken lines tried again: {len(slow)}, now fitting: {', '.join(saved) or 'none'}")
    # A line that was never understood gets up to three more takes. They cost little and often one of them is good.
    plan, found = load_plan(film), load_takes(film)
    unclear = {s["id"] for s in plan["lines"] if s["status"] == "open" and ranked(s, found) and ranked(s, found)[0].get("score") is None
               and ranked(s, found)[0]["spec"]["model"] != OWN}
    if unclear:
        extra = _record(film, takes + 3, seed, checker, synth, tick, progress, unclear)
        plan, found = load_plan(film), load_takes(film)
        better = [str(s["id"]) for s in plan["lines"] if s["id"] in unclear and ranked(s, found)[0].get("score") is not None]
        changes.append(f"Unclear lines spoken again: {len(unclear)}, now understood: {', '.join(better) or 'none'}")
        changes += [row for row in extra[1:] if row.startswith("Line ") and "failed" in row.lower() and row not in report]
    # Lines that only fitted later have not been judged yet.
    late = find_accents(film, {name: sample for name, sample in tried.items() if name not in found_accents})
    if late:
        return record(film, takes, seed, checker, synth, ask, tick, progress)
    return "\n".join([*report, *changes])
