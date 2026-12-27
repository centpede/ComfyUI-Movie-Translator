"""Listening files and a short report that lists only what needs attention."""
import numpy as np
from scipy.signal import resample_poly

from . import timing
from .files import RATE, read_mono, read_speech, write_mono
from .film import SPEECH_RATE
from .plan import load_plan
from .voice import current, load_takes, numbered, ranked


def why_original(line, takes):
    if line["status"] == "original":
        return "set to original in decisions"
    if not line["german"]:
        return "no German text"
    mine = [t for t in takes.values() if current(line, t)]
    if not mine:
        return "no take was made"
    if any(t["status"] == "ready" for t in mine):
        return "not approved"
    long = [t["needed_tempo"] for t in mine if t["status"] == "too_long"]
    if long:
        return f"too long, needs tempo {min(long):.2f} but {timing.MAX_TEMPO} is the limit. Shorten the text."
    return "failed: " + str(mine[0].get("error", mine[0]["status"]))


def review(film):
    plan, takes = load_plan(film), load_takes(film)
    x = read_speech(film.speech)
    film.review.mkdir(exist_ok=True)
    full, short = ["Each file plays the original first, then T1, T2 and so on.", ""], []
    similar = 0
    for s, r in zip(plan["lines"], film.analysis["segments"]):
        table = numbered(film, s, takes)
        state = s["status"]
        if state == "approved":
            state += " T" + next((str(n) for n, t in table.items() if t["id"] == s["approved"]), "?")
        full.append(f"{s['id']} [{s['speaker']}] {state} | {s['original']} -> {s['german'] or '(no text)'}")
        if table:
            clip = resample_poly(x[r["start_sample"]:r["end_sample"]], RATE // SPEECH_RATE, 1)
            parts = []
            for y in [clip] + [read_mono(film.takes / t["id"] / "take.wav") for t in table.values()]:
                parts += [y * min(8., .1 / (np.sqrt(np.mean(y ** 2)) + 1e-6), .9 / (np.max(np.abs(y)) + 1e-6)), np.zeros(round(.7 * RATE), "float32")]
            write_mono(film.review / f"line_{s['id']:03d}.wav", np.concatenate(parts[:-1]))
        full += [f"    T{n}: {t.get('check')}, tempo {t['tempo']:.2f}, seed {t['spec']['seed']}, score {t.get('score')}, heard: {t.get('heard', '')}" for n, t in table.items()]
        if s["status"] != "open":
            continue
        best = next(iter(ranked(s, takes)), None)
        if best is None:
            short.append(f"{s['id']}: no German take, {why_original(s, takes)}")
        elif best.get("check") == "similar":
            similar += 1
        elif best.get("check") != "ok":
            number = next(n for n, t in table.items() if t["id"] == best["id"])
            short.append(f"{s['id']} T{number}: {best.get('check')} | expected: {s['german']} | heard: {best.get('heard', '')}")
    (film.review / "overview.txt").write_text("\n".join(full) + "\n", encoding="utf-8")
    total = len(plan["lines"])
    return "\n".join([f"{total - len(short)} of {total} lines look fine.",
                      *(["", "Please listen to these only:", *short] if short else ["Nothing to check."]),
                      *(["", f"{similar} more sound almost like the text, often just a name. They are in overview.txt."] if similar else []), "", f"Listening files: {film.review}"])
