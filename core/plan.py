"""The editable plan: one German line per original line, plus corrections and decisions."""
import re
import time

from .files import read_json, write_json

SCHEMA = "movie-translator/plan/1"


def key(rows):
    return [[r["id"], r["start"], r["end"], r["speaker"], r["text"]] for r in rows]


def new_plan(analysis):
    lines = [dict(id=r["id"], start=r["start"], end=r["end"], speaker=r["speaker"], original=r["text"], german="",
                  by_hand=False, status="open", round=0, approved=None) for r in analysis["segments"]]
    return dict(schema=SCHEMA, transcript=key(analysis["segments"]), translator=None, lines=lines)


def load_plan(film):
    """Continue an existing plan. If the transcript has changed, keep the old plan as a backup and start over."""
    analysis = film.analysis
    if film.plan.is_file():
        plan = read_json(film.plan)
        if plan.get("schema") == SCHEMA and plan["transcript"] == key(analysis["segments"]):
            return plan
        backup = film.folder / f"plan-{time.strftime('%Y%m%d-%H%M%S')}.old.json"
        film.plan.replace(backup)
        print(f"[Movie Translator] The transcript has changed. Previous plan kept as {backup.name}", flush=True)
    return new_plan(analysis)


def save_plan(film, plan):
    write_json(film.plan, plan)


def set_line(line, german=None, speaker=None):
    """An approval only covers what was heard. Any change opens the line again."""
    new = dict(german=german, speaker=speaker)
    changed = {k: v.strip() for k, v in new.items() if v and v.strip() and v.strip() != line[k]}
    if changed:
        line.update(changed)
        if line["status"] == "approved":
            line.update(status="open", approved=None)
    if "german" in changed:
        line.pop("stale", None)
    return bool(changed)


def move_lines(plan, ids, speaker):
    """Give lines to another person on the voice page. This overrules what corrections said until then."""
    for line in plan["lines"]:
        if line["id"] in ids and line["speaker"] != speaker:
            before = line.setdefault("moved_from", line["speaker"])
            set_line(line, speaker=speaker)
            if before == speaker:
                del line["moved_from"]


# ---------- Texts changed on the page ----------
# original_from and german_from hold what was there before the first change, so a line can always go back.
# stale: the original text has changed since the translation. The old translation stays until there is a new one.
def edit_original(line, text):
    """Correct what was recognized. None goes back to the recognized text and its translation."""
    first = line.get("original_from")
    if text is None or first and text == first["original"]:
        if not first:
            return
        del line["original_from"]
        line["original"] = first["original"]
        if line.pop("stale", False) and first["german"]:
            return                          # not translated since, so the translation still belongs to this text
        if not first["german"]:
            line["stale"] = bool(line["german"])
        elif "german_from" in line:
            line["german_from"]["german"] = first["german"]
        elif not line["by_hand"]:
            set_line(line, first["german"])
    elif text != line["original"]:
        line.setdefault("original_from", dict(original=line["original"], german=line["german"]))
        line["original"] = text
        if line["german"]:
            line["stale"] = True
            if line["status"] == "approved" and not line["by_hand"]:
                line.update(status="open", approved=None)


def edit_german(line, text):
    """Correct the translation. None goes back to the text before."""
    first = line.get("german_from")
    if text is None or first and text == first["german"]:
        if first:
            stale = line.get("stale")
            set_line(line, first["german"])
            line["german"] = first["german"]      # also if there was no text yet
            line["by_hand"] = first["by_hand"]
            del line["german_from"]
            if stale:
                line["stale"] = True
    elif text != line["german"]:
        line.setdefault("german_from", dict(german=line["german"], by_hand=line["by_hand"]))
        set_line(line, text)
        line["by_hand"] = True


def _entries(text):
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip() and not line.strip().startswith("#"):
            yield number, line.strip()


# ---------- Two people in one line ----------
def split_line(plan, rows, number, halves):
    """The recognition took two people for one. Both halves are translated again, because no German text belongs to one of them."""
    i = next(i for i, s in enumerate(plan["lines"]) if s["id"] == number)
    whole = plan["lines"][i]
    fresh = {k: v for k, v in whole.items() if k not in ("original_from", "german_from", "stale", "whole")}
    plan["lines"][i:i + 1] = [dict(fresh, id=r["id"], start=r["start"], end=r["end"], original=r["text"], german="", by_hand=False, status="open",
                                   round=0, approved=None, **(dict(whole=whole) if r is halves[0] else {})) for r in halves]
    plan["transcript"] = key(rows)


def join_line(plan, rows, number, gone):
    """Undo split_line, with the text and the speaker from before."""
    i = next(i for i, s in enumerate(plan["lines"]) if s["id"] == number)
    plan["lines"][i] = plan["lines"][i]["whole"]
    plan["lines"] = [s for s in plan["lines"] if s["id"] not in gone]
    plan["transcript"] = key(rows)


def apply_corrections(plan, text):
    """One correction per row: ID | German text | speaker. A dash keeps a field."""
    index, count = {s["id"]: s for s in plan["lines"]}, 0
    for number, row in _entries(text):
        parts = [p.strip() for p in row.split("|")]
        if not parts[0].isdigit() or int(parts[0]) not in index or not 2 <= len(parts) <= 3:
            raise ValueError(f"corrections, row {number}: write only '5 | German text' or '5 | German text | S02', found: {row}")
        german, speaker = ([None if p in ("", "-") else p for p in parts[1:]] + [None])[:2]
        if german and len(german) > 400:
            raise ValueError(f"corrections, row {number}: text is longer than 400 characters")
        line = index[int(parts[0])]
        if german and german == line.get("whole", {}).get("german"):
            german = None                   # this old row was written before the line was split
        moved = line.get("moved_from")
        if speaker and moved:
            if speaker == moved:
                speaker = None              # this old row was already overruled on the voice page
            else:
                del line["moved_from"]
        edited = line.get("german_from")
        if german and edited:
            if german == edited["german"]:
                german = None               # likewise for a text
            else:
                del line["german_from"]
        count += set_line(line, german, speaker)
        if german:
            line["by_hand"] = True      # never shortened or translated again automatically
    return count


def apply_decisions(plan, text, numbers):
    """4 T2 approves a take, 2 original keeps the original sound, 3 redo1 records again, 4 open withdraws."""
    index = {s["id"]: s for s in plan["lines"]}
    for number, row in _entries(text):
        m = re.fullmatch(r"(\d+)\s*[:=]?\s*(?:T(\d+)|(original|open|redo(\d*)))", row, re.I)
        if not m or int(m[1]) not in index:
            raise ValueError(f"decisions, row {number}: write for example '4 T2', '2 original', '3 redo1' or '4 open', found: {row}")
        line = index[int(m[1])]
        if m[2]:
            table = numbers(line)
            if int(m[2]) not in table:
                raise ValueError(f"Line {line['id']}: there is no T{m[2]} for the current text. Remove the old decision after changing a text.")
            line.update(status="approved", approved=table[int(m[2])]["id"])
        elif m[3].lower() == "original":
            line.update(status="original", approved=None)
        elif m[3].lower() == "open":
            line.update(status="open", approved=None)
        else:
            # The number sets the round, so running again with the same text changes nothing.
            line.update(status="open", approved=None, round=int(m[4] or 1))


def report(plan, corrected, translated):
    return "\n".join([f"Corrected: {corrected}, newly translated: {translated}",
                      *(f"{s['id']} [{s['speaker']}] {s['original']} -> {s['german'] or '(missing)'}" for s in plan["lines"])])
