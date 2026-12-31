"""Give short passages to people who are already known from longer ones, before or after them in the film.

The recognition sometimes hears a new person in a few short lines of a known one. Voice and face decide together.
Measured on a film of 75 minutes with seven main characters: of short passages up to 4 seconds, 1 to 3 percent went to the wrong person.
A single word says little about a voice. Without the face of that person in the picture, it stays on its own.
"""
import numpy as np

from . import casting, faces, speakers
from .files import read_json, write_json
from .film import SPEECH_RATE
from .plan import load_plan, move_lines, save_plan

KNOWN = 9                # seconds of clean speech from which a person is known. Whoever has less may be a part of somebody else.
HINT = 30                # up to here the page tells who sounds alike, but nothing is moved
LINES = 20               # the longest lines are enough to know a voice
ALIKE, AHEAD = .78, .1   # by the voice alone: how similar, and how much more than to anybody else
SEEN = .45               # enough if the face of the same person is seen in at least half of the lines
SOUNDS = .6              # below that, not even a hint
SHORTEST = 1.            # seconds of speech without which the voice alone decides nothing


def decide(alike, seconds, share):
    """alike: {known person: similarity}, share: {known person: share of the lines that show the face}. Returns (person or None, sure)"""
    order = sorted(alike, key=lambda s: (-alike[s], s))
    if not order:
        return None, False
    best = order[0]
    ahead = alike[best] - (alike[order[1]] if len(order) > 1 else 0.)
    voice = seconds >= SHORTEST and alike[best] >= ALIKE and ahead >= AHEAD
    face = alike[best] >= SEEN and share.get(best, 0.) >= .5
    return (best, True) if voice or face else (best, False) if alike[best] >= SOUNDS else (None, False)


def visible(film, rows, who, known, tick, progress):
    """{line: known people whose face is seen in it}. Empty without the face models."""
    _, table, _ = casting.look(film, rows, tick, progress)
    owner = casting.moments(rows)
    owners = [owner.get(int(n)) for n in table[:, 0]]
    groups, person = faces.assign(table[:, 16:], owners, {n: s for n, s in who.items() if s in known})
    found = {}
    for g, n in zip(groups, owners):
        found.setdefault(n, set()).update(s for s, p in person.items() if p == g)
    return found


def load(film):
    path = film.folder / "known.json"
    saved = read_json(path) if path.is_file() else {}
    return saved if saved.get("key") == film.analysis["key"] else {}


def recognize(film, printer=speakers.voices, tick=lambda: None, progress=lambda done, total: None):
    """Once per recognition, and never in a film that was already checked by hand or spoken. Returns notes."""
    key, notes, moved, like = film.analysis["key"], [], {}, {}
    if load(film) or casting.load_choices(film)["asked"].get("original") == key or any(film.takes.glob("*/take.json")):
        return notes
    plan, rows = load_plan(film), film.analysis["segments"]
    label = {r["id"]: r["speaker"] for r in rows}
    who = {s["id"]: s["speaker"] for s in plan["lines"]}
    changed = [s for s in plan["lines"] if s["speaker"] != label.get(s["id"]) or "moved_from" in s]
    touched = {s["speaker"] for s in changed} | {label.get(s["id"]) for s in changed}       # corrected by hand, that stays
    pools = {s: casting.clean(film, rows, {n for n, p in who.items() if p == s}) for s in set(who.values())}
    seconds = {s: sum(n for n, *_ in pool) / SPEECH_RATE for s, pool in pools.items()}
    known = sorted(s for s in pools if seconds[s] >= KNOWN)
    small = sorted(s for s in pools if 0 < seconds[s] < HINT and s not in touched)
    if known and small:
        ask = {s: [r for *_, r in pools[s][:LINES]] for s in {*known, *small}}
        flat = [(s, r) for s in sorted(ask) for r in ask[s]]
        prints = printer(film.speech, [r for _, r in flat], film.folder / "known.log")
        voices = {s: speakers.average([dict(voice=v, seconds=r["end"] - r["start"]) for (p, r), v in zip(flat, prints) if p == s]) for s in ask}
        faces_in = None
        for s in small:
            others = {p: float(voices[p] @ voices[s]) for p in known if p != s and voices[p] is not None} if voices[s] is not None else {}
            if not others:
                continue
            if faces_in is None:
                faces_in = visible(film, rows, who, set(known), tick, progress)
            mine = [n for n, p in who.items() if p == s]
            share = {p: sum(p in faces_in.get(n, ()) for n in mine) / len(mine) for p in others}
            best, sure = decide(others, seconds[s], share)
            if best and sure and seconds[s] < KNOWN:
                moved[s] = best
                move_lines(plan, set(mine), best)
                notes.append(f"{s} recognized as {best}: {len(mine)} lines, voice {others[best]:.0%}, face in {share[best]:.0%} of them")
            elif best:
                like[s] = best
                notes.append(f"{s} sounds like {best}, but this is not certain")
    if moved:
        save_plan(film, plan)
    write_json(film.folder / "known.json", dict(key=key, moved=moved, like=like))
    return notes
