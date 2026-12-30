"""The same person gets the same number in every section of a long film."""
import collections
import difflib
from pathlib import Path
import subprocess

import numpy as np

from . import config
from .files import letters, write_json

VERSION = 1
SHORTEST = .5            # seconds a line needs to say anything about the voice
CLEAR = 1.5              # seconds from which a single line can be told apart reliably
ALIKE = .65              # two sections with voices at least this similar show the same person
HEARD = .25              # weight of lines that both sections contain
CLOSE = .5               # how well a single line must fit its new speaker
FEW = 3                  # lines of the same label that must want to move together
MARGIN = .12             # a line changes its speaker only if another voice fits this much better


def voices(wav, rows, log):
    """One voice print per line, from the speaker model that Confucius4-TTS brings along. None for very short lines."""
    from .voice import confucius_env, confucius_python
    base = Path(config.settings()["confucius_dir"])
    python = confucius_python(base)
    if not python:
        raise FileNotFoundError(f"Confucius4-TTS is not installed in {base}")
    jobs, out = log.with_suffix(".jobs.json"), log.with_suffix(".npy")
    wanted = [i for i, r in enumerate(rows) if r["end"] - r["start"] >= SHORTEST]
    write_json(jobs, [[rows[i]["start_sample"], rows[i]["end_sample"]] for i in wanted])
    try:
        with log.open("wb") as stream:
            subprocess.run([str(python), str(config.PACKAGE / "scripts/speaker_worker.py"), str(base), str(wav), str(jobs), str(out)],
                           cwd=str(base), env=confucius_env(base), stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=600 + 2 * len(wanted))
        found = np.load(out, allow_pickle=False)
    finally:
        jobs.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
    if found.shape != (len(wanted), 192) or not np.isfinite(found).all():
        raise ValueError("The speaker model returned invalid values")
    result = [None] * len(rows)
    for i, v in zip(wanted, found):
        result[i] = v
    return result


def same_text(a, b):
    return difflib.SequenceMatcher(None, letters(a), letters(b), autojunk=False).ratio() >= .8


def unit(v):
    return v / max(1e-9, float(np.linalg.norm(v)))


def average(lines):
    """Mean voice of some lines. Longer lines count more, very short ones only if there is nothing else."""
    lines = [x for x in lines if x["voice"] is not None]
    lines = [x for x in lines if x["seconds"] >= 1] or lines
    return unit(sum(x["voice"] * x["seconds"] for x in lines)) if lines else None


def shared(sections):
    """Seconds in which two neighboring sections give the same words to a pair of speakers."""
    votes = collections.Counter()
    for k in range(len(sections) - 1):
        for a in sections[k]:
            for b in sections[k + 1]:
                both = min(a["end"], b["end"]) - max(a["start"], b["start"])
                if both > 0 and same_text(a["text"], b["text"]):
                    votes[(k, a["speaker"]), (k + 1, b["speaker"])] += both
    return votes


def group(lines, votes):
    """Merge the speakers of all sections step by step, the most similar pair first."""
    members = collections.defaultdict(list)
    for x in lines:
        members[x["label"]].append(x)
    total = collections.Counter()
    for (a, b), s in votes.items():
        total[a, b[0]] += s
        total[b, a[0]] += s
    groups = [dict(labels=[k], voice=average(v)) for k, v in sorted(members.items())]

    def evidence(a, b):
        """1: always the same person in the shared lines, -1: never, 0: no shared lines"""
        found = []
        for x in a["labels"]:
            for y in b["labels"]:
                both, most = votes[x, y] + votes[y, x], min(total[x, y[0]], total[y, x[0]])
                if most >= 1:
                    found.append(2 * both / most - 1)
        return sum(found) / len(found) if found else 0.

    def score(a, b):
        if {k for k, _ in a["labels"]} & {k for k, _ in b["labels"]}:
            return -1.       # the recognition heard two people here
        if a["voice"] is None or b["voice"] is None:
            return ALIKE - .01 + HEARD * evidence(a, b)
        return float(a["voice"] @ b["voice"]) + HEARD * evidence(a, b)

    while len(groups) > 1:
        best, i, j = max((score(a, b), i, j) for i, a in enumerate(groups) for j, b in enumerate(groups[:i]))
        if best < ALIKE:
            break
        labels = groups[i]["labels"] + groups[j]["labels"]
        groups[j] = dict(labels=labels, voice=average([x for k in labels for x in members[k]]))
        del groups[i]
    return {k: n for n, g in enumerate(groups) for k in g["labels"]}


def sort_out(lines):
    """A label can hide two people. Lines that clearly have the voice of someone else move there."""
    before = [x["person"] for x in lines]
    for _ in range(4):
        people = collections.defaultdict(list)
        for x in lines:
            people[x["person"]].append(x)
        mean = {p: average(v) for p, v in people.items() if sum(x["seconds"] for x in v if x["voice"] is not None) >= 3}
        moves = collections.defaultdict(list)
        for x in lines:
            if x["voice"] is None or x["seconds"] < CLEAR or not mean:
                continue
            fit = {p: float(m @ x["voice"]) for p, m in mean.items()}
            best = max(fit, key=fit.get)
            if best != x["person"] and fit[best] >= CLOSE and fit[best] - fit.get(x["person"], 0.) >= MARGIN:
                moves[x["label"], best].append(x)
        # A single line may be shouted or whispered. A hidden person shows up more than once.
        moves = {k: v for k, v in moves.items() if len(v) >= FEW}
        if not moves:
            break
        for (_, p), found in moves.items():
            for x in found:
                x["person"] = p
    # A short line says little about the voice. It stays with the nearest clear line of its label.
    clear = collections.defaultdict(list)
    for x, old in zip(lines, before):
        if x["voice"] is not None and x["seconds"] >= CLEAR:
            clear[x["label"]].append((x["start"], x["person"], x["person"] != old))
    for x in lines:
        near = clear[x["label"]]
        if (x["voice"] is None or x["seconds"] < CLEAR) and any(moved for *_, moved in near):
            x["person"] = min(near, key=lambda n: abs(n[0] - x["start"]))[1]
    return sum(x["person"] != old for x, old in zip(lines, before))


def unite(sections, prints):
    """Give every row of every section a "person". Returns how many lines left the speaker of the recognition."""
    lines = [dict(row=r, label=(k, r["speaker"]), voice=v, seconds=r["end"] - r["start"], start=r["start"])
             for k, (rows, found) in enumerate(zip(sections, prints)) for r, v in zip(rows, found)]
    person = group(lines, shared(sections))
    for x in lines:
        x["person"] = person[x["label"]]
    moved = sort_out(lines)
    for x in lines:
        x["row"]["person"] = x["person"]
    return moved
