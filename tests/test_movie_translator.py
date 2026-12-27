"""Offline test without GPU or models: real FFmpeg, synthetic film, simulated speech recognition, voice and translation.
Run: python -B -m unittest discover -s tests -v     (ffmpeg and ffprobe in PATH)
"""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("movie_translator", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
mt = importlib.util.module_from_spec(spec)
sys.modules["movie_translator"] = mt
spec.loader.exec_module(mt)
from movie_translator.core import analysis, checker, config, export, film as films, files, numbers, plan, review, timing, translation, voice  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="movie-translator-"))
FF, PROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
SETTINGS = dict(ffmpeg=FF, ffprobe=PROBE, ollama_url="http://127.0.0.1:9", device="cuda", confucius_dir=str(TMP / "none"))
for name in ("audiocpp_cli", "moss_model", "aligner_model", "checker_model"):
    (TMP / name).write_bytes(b"x")
    SETTINGS[name] = str(TMP / name)
config.settings = lambda: dict(SETTINGS)
config.output_root = lambda: TMP / "output"

LINES = [(5.12, 6.24, "S01", "Something has awakened."), (13.52, 14.24, "S02", "Captain!"),
         (20.16, 21.12, "S01", "Hold the ship!"), (27.92, 29.44, "S01", "She's not taking us alive!")]
TEXTS = "1 | Etwas ist erwacht.\n2 | Kapitän!\n3 | Haltet das Schiff!\n4 | Sie kriegt uns nicht lebend!"
LONG = "Haltet sofort dieses verdammte riesige Schiff fest, ihr elenden faulen Hunde!"


def speech(seconds, hz, rate, phase=0):
    """A voiced sound with a syllable rhythm."""
    t = np.arange(round(seconds * rate)) / rate
    p = 2 * np.pi * np.cumsum(hz * (1 + .08 * np.sin(2 * np.pi * 1.3 * t + phase))) / rate
    return (.12 * sum(np.sin(k * p) / k for k in range(1, 9)) * (.25 + .75 * np.abs(np.sin(np.pi * 3.5 * t)))).astype("float32")


def make_clip():
    rate, n = 44100, 32 * 44100
    vocals, noise = np.zeros(n, "float32"), (.02 * np.random.default_rng(1).standard_normal(n)).astype("float32")
    for i, (a, b, s, _) in enumerate(LINES):
        y = speech(b - a, 215 if s == "S01" else 120, rate, i)
        vocals[round(a * rate):round(a * rate) + len(y)] = y
    sf.write(TMP / "sound.wav", np.stack([vocals + noise] * 2, 1), rate, subtype="PCM_24")
    subprocess.run([FF, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=32", "-i", TMP / "sound.wav", "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "alac", "-shortest", TMP / "my clip.mp4"], check=True)
    return np.stack([vocals] * 2)


class Tensor(np.ndarray):
    """Just enough of a torch tensor for the vocals input."""
    detach = cpu = float = lambda self: self
    numpy = lambda self: np.asarray(self)


VOCALS = make_clip()
CLIP = TMP / "my clip.mp4"


def audio(samples):
    y = np.zeros((2, samples), "float32")
    n = min(samples, VOCALS.shape[1])
    y[:, :n] = VOCALS[:, :n]
    return dict(waveform=y[None].view(Tensor), sample_rate=44100)


class Base(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(TMP / "output", ignore_errors=True)
        self.recognized = self.batches = 0
        self.wrong, self.drawled, self.broken, self.ask = (), (), False, None
        self.film = self.analyzed()

    def transcriber(self, wav, frames, cli, model, device, log):
        self.recognized += 1
        rows = [dict(start_sample=round(a * 16000), end_sample=round(b * 16000), text=t) for a, b, _, t in LINES]
        return analysis.merge_turns(rows, [dict(r, speaker_id=s[2]) for r, s in zip(rows, LINES)], frames)

    def analyzed(self, aligner=lambda *a: []):
        film = films.import_film(CLIP)
        self.result, self.reused = analysis.analyze(film, audio(film.project["media"]["samples"]), "English", self.transcriber, aligner)
        return film

    def plan(self, texts=TEXTS, decisions=""):
        p, takes = plan.load_plan(self.film), voice.load_takes(self.film)
        plan.apply_corrections(p, texts)
        plan.apply_decisions(p, decisions, lambda line: voice.numbered(self.film, line, takes))
        plan.save_plan(self.film, p)
        return p

    def synth(self, jobs, film, tick, progress):
        self.batches += 1
        out = {}
        for job in jobs:
            self.assertTrue(Path(job["reference"]).is_file())
            if self.broken and "Schiff" in job["text"]:
                out[job["id"]] = dict(ok=False, error="broken")
                continue
            slow = 5 if job["text"] in self.drawled and job["seed"] == 42 else 1
            sf.write(job["out"], speech(.05 * len(job["text"]) * slow, 215, 22050), 22050, subtype="PCM_16")
            out[job["id"]] = dict(ok=True)
        return out

    def checker(self):
        test = self

        class Listen:
            __enter__ = lambda s: s
            __exit__ = lambda s, *_: None
            __call__ = lambda s, path, text: ("falsch", []) if text in test.wrong else (text, [text])
        return Listen()

    def record(self, takes=2):
        return voice.record(self.film, takes, 42, checker=self.checker, synth=self.synth, ask=self.ask)


class Import(Base):
    def test_same_film_same_folder(self):
        again = self.analyzed()
        self.assertEqual(again.folder, self.film.folder)
        self.assertTrue(self.reused)
        self.assertEqual(self.recognized, 1)
        self.assertTrue(again.folder.name.startswith("my_clip-"))

    def test_moved_source(self):
        other = TMP / "moved.mp4"
        shutil.copy(CLIP, other)
        try:
            film = films.import_film(other)
            self.assertEqual(film.folder, self.film.folder)
            self.assertEqual(film.project["source"]["path"], str(other.resolve()))
        finally:
            other.unlink()

    def test_unsupported_media(self):
        good = dict(format=dict(format_name="mov,mp4", start_time="0"), streams=[
            dict(index=0, codec_type="video", duration="10", start_time="0"), dict(index=1, codec_type="audio", duration="10", start_time="0", channels=2)])
        self.assertEqual(films.check_media(good)["samples"], 441000)
        for change, message in ((lambda p: p["format"].update(format_name="matroska"), "MP4"), (lambda p: p["streams"].append(p["streams"][1]), "1 and 2"),
                                (lambda p: p["streams"][0].update(duration="6000"), "limit is 90 minutes"), (lambda p: p["streams"][1].update(channels=0), "channels"),
                                (lambda p: p["streams"][1].update(start_time="9"), "differ"), (lambda p: p["streams"][1].update(duration="4"), "differ")):
            bad = json.loads(json.dumps(good))
            change(bad)
            with self.assertRaisesRegex(ValueError, message):
                films.check_media(bad)

    def test_wrong_vocals(self):
        with self.assertRaisesRegex(ValueError, "length"):
            analysis.analyze(self.film, audio(1000), "English", self.transcriber, lambda *a: [])

    def test_word_times(self):
        row = dict(text="Hold the ship!", start=10., end=11.)
        item = lambda t, a, b: types.SimpleNamespace(text=t, start_time=a, end_time=b)
        got = analysis.usable_words([item("Hold", .1, .3), item("the", .2, .2), item("ship", .4, 1.05)], row)
        self.assertEqual([(w["word"], w["start"], w["end"]) for w in got], [("Hold", 10.1, 10.3), ("ship", 10.4, 11.)])
        with self.assertRaisesRegex(ValueError, "match"):
            analysis.usable_words([item("Hold", .1, .3)], row)

    def test_broken_transcript(self):
        a = dict(start_sample=0, end_sample=16000, text="x")
        for segments, turns in (([a], []), ([a], [dict(a, text="y")]), ([dict(a, end_sample=1.5)], [dict(a, end_sample=1.5)])):
            with self.assertRaises(ValueError):
                analysis.merge_turns(segments, turns, 100000)

    def merge(self, *spans, frames=160000):
        rows = [dict(start_sample=round(a * 16000), end_sample=round(b * 16000), text=t) for a, b, t in spans]
        got, notes = analysis.merge_turns(rows, [dict(x, speaker_id=f"S{i}") for i, x in enumerate(rows)], frames)
        self.assertEqual([x["id"] for x in got], list(range(1, len(got) + 1)))
        return [(x["start"], x["end"], x["text"]) for x in got], notes

    def test_people_interrupt_each_other(self):
        self.assertEqual(self.merge((0, 2, "a"), (1.5, 3, "b"))[0], [(0, 1.5, "a"), (1.5, 3, "b")])
        self.assertEqual(self.merge((0, 2, "a"), (.5, 3, "b"))[0], [(0, 2, "a"), (2, 3, "b")])
        rows, notes = self.merge((0, 4, "a"), (1, 1.5, "yes"), (5, 5, "zero"), (6, 7, " "), (9, 12, "end"))
        self.assertEqual(rows, [(0, 4, "a"), (9, 10, "end")])
        self.assertEqual(len(notes), 2)
        self.assertIn("yes", notes[0])

    def test_late_sound_or_picture_stays_in_sync(self):
        """A click at a known moment must be at the same moment of the picture in the dubbed video."""
        def click(path):
            streams = json.loads(subprocess.check_output([PROBE, "-v", "error", "-show_streams", "-of", "json", path]))["streams"]
            start = {s["codec_type"]: float(s["start_time"]) for s in streams}
            subprocess.run([FF, "-v", "error", "-y", "-i", path, "-map", "0:a", "-ac", "1", "-c:a", "pcm_s16le", TMP / "click.wav"], check=True)
            x, rate = sf.read(TMP / "click.wav")
            return start["audio"] + np.argmax(np.abs(x)) / rate - start["video"]

        rate = 44100
        x = np.zeros((8 * rate, 2), "float32")
        x[round(6.5 * rate):round(6.5 * rate) + 40] = .8
        x[rate:3 * rate] += speech(2, 200, rate)[:, None]
        sf.write(TMP / "x.wav", x, rate, subtype="PCM_16")
        for name, offsets in (("sound", ["0", "0.7"]), ("picture", ["0.4", "0"])):
            clip = TMP / f"late_{name}.mp4"
            subprocess.run([FF, "-v", "error", "-y", "-itsoffset", offsets[0], "-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=8", "-itsoffset", offsets[1], "-i", TMP / "x.wav",
                "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-c:a", "aac", clip], check=True)
            film = films.import_film(clip)
            only = lambda *a: analysis.merge_turns([dict(start_sample=16000, end_sample=48000, text="Hold it!")], [dict(start_sample=16000, end_sample=48000, text="Hold it!", speaker_id="S01")], a[1])
            heard, _ = sf.read(film.audio, dtype="float32", always_2d=True)
            analysis.analyze(film, dict(waveform=heard.T[None].view(Tensor), sample_rate=rate), "English", only, lambda *a: [])
            self.film = film
            self.plan("1 | Halt es fest!")
            self.record(1)
            video, report = export.export(film)
            self.assertIn("1 of 1", report)
            self.assertAlmostEqual(click(video), click(clip), delta=.012, msg=name)

    def test_surround_sound_is_mixed_down(self):
        clip = TMP / "surround.mp4"
        subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=3", "-f", "lavfi", "-i", "sine=f=300:d=2.5", "-filter_complex",
            "[1:a]pan=5.1|FL=c0|FR=c0|FC=c0|LFE=0*c0|BL=0*c0|BR=0*c0[a]", "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", clip], check=True)
        film = films.import_film(clip)
        self.assertEqual(film.project["media"]["channels"], 6)
        info = sf.info(film.audio)
        self.assertEqual((info.channels, info.frames), (2, 3 * 44100))      # short sound is filled with silence


class Plan(Base):
    def test_corrections_and_mistakes(self):
        p = self.plan("5 is no row number\n".replace("5 is no row number\n", "") + "# comment\n1 | Hallo. | S09\n2 | - | S01")
        self.assertEqual((p["lines"][0]["german"], p["lines"][0]["speaker"], p["lines"][0]["by_hand"]), ("Hallo.", "S09", True))
        self.assertEqual((p["lines"][1]["speaker"], p["lines"][1]["by_hand"]), ("S01", False))
        for bad in ("9 | x", "1", "corrections => 1 | x", "Nur Text"):
            with self.assertRaisesRegex(ValueError, "corrections, row 1"):
                self.plan(bad)
        for bad in ("9 T1", "1 T7", "1 maybe"):
            with self.assertRaises(ValueError):
                self.plan("", bad)

    def test_text_change_withdraws_approval(self):
        self.plan()
        self.record(1)
        self.assertEqual(self.plan("", "4 T1")["lines"][3]["status"], "approved")
        self.assertEqual(self.plan("4 | Sie kriegt uns nur tot!")["lines"][3]["status"], "open")
        with self.assertRaisesRegex(ValueError, "current text"):
            self.plan("", "4 T1")

    def test_new_transcript_keeps_backup(self):
        self.plan()
        a = self.film.analysis
        a["segments"][0]["text"] = "Different."
        files.write_json(self.film.folder / "analysis.json", a)
        self.assertEqual(plan.load_plan(self.film)["lines"][0]["german"], "")
        self.assertEqual(len(list(self.film.folder.glob("plan-*.old.json"))), 1)


class Translate(Base):
    def answer(self, **fields):
        def ask(body):
            self.body = body
            content = json.loads(body["messages"][1]["content"])
            ids = next(v for k, v in content.items() if k != "scene")
            return dict(done_reason="stop", message=dict(content=json.dumps({k: fields for k in ids})))
        return ask

    def test_fills_only_empty_lines(self):
        p = self.plan("1 | Bleibt.")
        self.assertEqual(translation.translate(p, "m", "", "Komödie", "Spanish", ask=self.answer(meaning="x", de="Hallo.")), 3)
        self.assertEqual([s["german"] for s in p["lines"]], ["Bleibt."] + ["Hallo."] * 3)
        system = self.body["messages"][0]["content"]
        self.assertIn("The Spanish dialogue", system)
        self.assertIn("Komödie", system)

    def test_new_style_translates_again(self):
        p = self.plan("1 | Von Hand.")
        translation.translate(p, "m", "", "", ask=self.answer(meaning="x", de="Hallo."))
        p["lines"][1].update(status="approved", approved="x")
        self.assertEqual(translation.forget_automatic_texts(p, "m", ""), 0)
        self.assertEqual(translation.forget_automatic_texts(p, "m", "Drama"), 2)
        self.assertEqual([bool(s["german"]) for s in p["lines"]], [True, True, False, False])

    def test_progress_is_kept_after_a_stop(self):
        p, answer, calls = self.plan(""), self.answer(meaning="x", de="Hallo."), []

        def ask(body):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("stopped")
            return answer(body)
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            translation.translate(p, "m", "", "", chunk=3, ask=ask, progress=lambda done, total: plan.save_plan(self.film, p))
        p = plan.load_plan(self.film)
        self.assertEqual([bool(s["german"]) for s in p["lines"]], [True, True, True, False])
        self.assertEqual(translation.forget_automatic_texts(p, "m", ""), 0)
        self.assertEqual(translation.translate(p, "m", "", "", ask=answer), 1)

    def test_ollama_missing(self):
        with self.assertRaisesRegex(RuntimeError, "Ollama is not reachable"):
            translation.translate(self.plan(""), "m", "http://127.0.0.1:9", "")

    def test_shortens_automatic_text(self):
        p = self.plan()
        p["lines"][2].update(german=LONG, by_hand=False)
        p["translator"] = dict(model="m", url="", style="")
        plan.save_plan(self.film, p)
        self.ask = self.answer(v1=LONG[:-1], v2="Haltet das Schiff!", v3="Halt!")
        self.assertIn("Line 3 shortened", self.record(1))
        self.assertEqual(plan.load_plan(self.film)["lines"][2]["german"], "Haltet das Schiff!")

    def test_manual_text_is_never_shortened(self):
        self.plan(TEXTS + "\n3 | " + LONG)
        self.ask = lambda body: self.fail("manual text was shortened")
        self.record(1)
        _, report = export.export(self.film)
        self.assertIn("Line 3 stays original: too long", report)


class Numbers(unittest.TestCase):
    def test_spoken(self):
        for text, want in (("in 1.948 Jahren.", "in eintausendneunhundertachtundvierzig Jahren."), ("in 1,948 Jahren", "in eintausendneunhundertachtundvierzig Jahren"),
                ("Im Jahr 1948.", "Im Jahr neunzehnhundertachtundvierzig."), ("Um 15:30 Uhr", "Um fünfzehn Uhr dreißig"), ("am 3. Mai", "am dritten Mai"),
                ("am 24. Dezember", "am vierundzwanzigsten Dezember"), ("3,5 Liter", "drei Komma fünf Liter"), ("5 %", "fünf Prozent"), ("$5", "fünf Dollar"),
                ("1.948,50 Euro", "eintausendneunhundertachtundvierzig Komma fünf null Euro"), ("Agent 007", "Agent null null sieben"), ("R2D2", "R2D2"),
                ("Nur 1 Tag", "Nur ein Tag"), ("Er hat 21 von 1.", "Er hat einundzwanzig von eins."), ("2.500.000", "zwei Millionen fünfhunderttausend"), ("2024", "zweitausendvierundzwanzig")):
            self.assertEqual(numbers.spoken(text), want)

    def test_comparison(self):
        for a, b in (("in 1.948 Jahren.", "In 1948 Jahren."), ("Wir suchen nur die Orks.", "Wir suchen nur die Orcs."), ("Dumme, fette Hobbits.", "Dumme Fetterhobbits.")):
            self.assertTrue(checker.similar(a, b), (a, b))
        for a, b in (("in 1.948 Jahren.", "In 1,988 Jahren"), ("Halt!", "Hallo!"), ("Hey, Elb, warte auf mich!", "Payel, warte auf mich.")):
            self.assertFalse(checker.similar(a, b), (a, b))

    def test_judge(self):
        self.assertEqual(checker.judge("Haltet!", "Haltet!", [], .7), "ok")
        self.assertEqual(checker.judge("Haltet das Schiff!", "Haltet das Schiff.", [], 2), "ending_unchecked")
        self.assertEqual(checker.judge("Haltet das Schiff!", "Haltet das Schiff.", ["das"], 2), "ending_unclear")
        self.assertEqual(checker.judge("in 1.948 Jahren.", "In 1948 Jahren.", ["Jahren"], 2), "ok")
        self.assertEqual(checker.judge("Stopp!", "Haltet!", [], .7), "mismatch")
        self.assertTrue(checker.same_words("Wie bist du hierhergekommen?", "Wie bist du hierher gekommen"))


class Speak(Base):
    def test_one_process_and_reuse(self):
        self.plan()
        self.assertIn("New: 8", self.record())
        self.assertIn("unchanged: 8", self.record())
        self.assertEqual(self.batches, 1)
        for t in voice.load_takes(self.film).values():
            self.assertEqual((t["status"], t["check"]), ("ready", "ok"))
            self.assertLessEqual(t["tempo"], timing.MAX_TEMPO)

    def test_failed_take_is_repeated(self):
        self.plan()
        self.broken = True
        self.assertIn("failed: 2", self.record())
        self.assertIn("3 of 4", export.export(self.film)[1])
        self.broken = False
        self.assertIn("New: 2, only adjusted: 0, unchanged: 6", self.record())

    def test_stopped_run_keeps_spoken_takes(self):
        self.plan()
        normal = self.synth

        def stopped(jobs, film, tick, progress):
            normal(jobs[:5], film, tick, progress)
            raise KeyboardInterrupt
        self.synth = stopped
        with self.assertRaises(KeyboardInterrupt):
            self.record()
        self.synth = normal
        self.assertIn("New: 3, only adjusted: 5", self.record())
        self.assertIn("4 of 4", export.export(self.film)[1])

    def test_all_failed(self):
        self.plan("3 | Haltet das Schiff!", "1 original\n2 original\n4 original")
        self.broken = True
        with self.assertRaisesRegex(RuntimeError, "All 2 takes failed.*broken"):
            self.record()

    def test_new_timing_keeps_voice(self):
        self.plan()
        self.record(1)
        old = timing.VERSION
        try:
            timing.VERSION = 99
            self.assertIn("New: 0, only adjusted: 4", self.record(1))
        finally:
            timing.VERSION = old
        self.assertEqual(self.batches, 1)

    def test_unclear_line_gets_more_takes(self):
        self.plan()
        self.wrong = ("Haltet das Schiff!",)
        self.assertIn("Unclear lines spoken again: 1, now understood: none", self.record())
        self.assertEqual(len([t for t in voice.load_takes(self.film).values() if t["spec"]["line"] == 3]), 5)
        batches = self.batches
        self.record()
        self.assertEqual(self.batches, batches)     # not endlessly on every run

    def test_very_short_line_overlaps_its_neighbors(self):
        a = self.film.analysis
        a["segments"][1].update(start=21.2, end=21.6, start_sample=round(21.2 * 16000), end_sample=round(21.6 * 16000))     # "Doctor" between two others
        rows = [a["segments"][i] for i in (0, 2, 1, 3)]
        for n, r in enumerate(rows, 1):
            r["id"] = n
        for r, speaker in zip(rows, ("S01", "S02", "S01", "S02")):
            r["speaker"] = speaker
        rows[3].update(start=21.65, end=23.2, start_sample=round(21.65 * 16000), end_sample=round(23.2 * 16000))
        a["segments"] = rows
        files.write_json(self.film.folder / "analysis.json", a)
        self.plan("1 | Etwas ist da.\n2 | Haltet das Schiff!\n3 | Lächerlicher Kram!\n4 | Sie kriegt uns nicht!")
        report = self.record(1)
        self.assertIn("Very short lines: 1, fitted with a slight overlap: 3", report)
        video, text = export.export(self.film)
        self.assertIn("German: 4 of 4", text)
        t = {x["id"]: x for x in files.read_json(video.with_suffix(".json"))["timeline"]}
        self.assertGreaterEqual(t[3]["start"], 21.2 - timing.BORROW)
        self.assertLessEqual(t[3]["end"], 21.65 + timing.BORROW)
        batches = self.batches
        self.assertIn("only adjusted: 0", self.record(1))
        self.assertEqual(self.batches, batches)

    def test_drawled_word_is_spoken_again(self):
        self.plan()
        self.drawled = ("Haltet das Schiff!",)
        self.assertIn("Slowly spoken lines tried again: 1, now fitting: 3", self.record(1))
        self.assertIn("4 of 4", export.export(self.film)[1])
        batches = self.batches
        self.assertNotIn("Slowly", self.record(1))
        self.assertEqual(self.batches, batches)

    def test_single_word_is_spoken_again_before_it_is_replaced(self):
        word = "Unwahrscheinlicherweise!"
        self.plan()
        p = plan.load_plan(self.film)
        p["translator"] = dict(url="", model="m", style="")
        p["lines"][2].update(german=word, by_hand=False)
        plan.save_plan(self.film, p)
        self.drawled = (word,)
        self.ask = lambda body: self.fail("must not be shortened")
        self.assertIn("Single words spoken again: 1, now fitting: 3", self.record(1))
        self.assertEqual(plan.load_plan(self.film)["lines"][2]["german"], word)

    def test_overlap_limits(self):
        row = lambda a, b, s: dict(start=a, end=b, speaker=s)
        rows = [row(0, 1, "A"), row(1.05, 1.5, "B"), row(1.55, 2, "B"), row(5, 6, "B")]
        self.assertEqual(timing.borrow(rows, 0), (0, timing.BORROW))
        self.assertEqual(timing.borrow(rows, 1), (timing.BORROW, timing.BORROW_SELF))
        self.assertEqual(timing.borrow(rows, 2), (timing.BORROW_SELF, timing.BORROW_SELF))
        self.assertEqual(timing.borrow(rows, 3), (timing.BORROW, 0.))

    def test_transcript_fits_the_model(self):
        for seconds in (300, 2700, 5400):
            self.assertGreater(analysis.token_limit(seconds), 5 * seconds)
            self.assertLess(14 * seconds + analysis.token_limit(seconds), 131072)

    def test_number_reaches_the_voice_as_words(self):
        self.plan("1 | In 1.948 Jahren.\n2 | Ja.\n3 | Ja.\n4 | Nein.")
        self.record(1)
        t = next(t for t in voice.load_takes(self.film).values() if t["spec"]["line"] == 1)
        self.assertEqual(t["spec"]["say"], "In eintausendneunhundertachtundvierzig Jahren.")

    def test_missing_confucius(self):
        self.plan()
        with self.assertRaisesRegex(FileNotFoundError, "Install-Confucius4"):
            voice.record(self.film)

    def test_missing_text(self):
        self.plan("1 | Hallo.")
        with self.assertRaisesRegex(ValueError, "2, 3, 4"):
            self.record()

    def test_redo_and_stable_numbers(self):
        self.plan()
        self.record(1)
        self.plan("", "4 redo1")
        self.assertIn("New: 1", self.record(1))
        review.review(self.film)
        first = (self.film.review / "overview.txt").read_text(encoding="utf-8")
        self.assertIn("T2", first)
        review.review(self.film)
        self.assertEqual(first, (self.film.review / "overview.txt").read_text(encoding="utf-8"))


class Timing(Base):
    def test_starts_with_the_mouth(self):
        row = dict(self.film.analysis["segments"][3], words=[dict(word="a", start=28.16, end=28.5), dict(word="b", start=28.5, end=29.4)])
        lead, span = timing.mouth(self.film, row)
        self.assertTrue(0 < lead < .24)
        self.assertAlmostEqual(lead + .055 + span, 29.4 - 27.92, 2)
        self.assertIsNone(timing.mouth(self.film, dict(row, words=[])))

    def test_fit(self):
        r, d = timing.RATE, self.film.folder
        y, tempo = timing.fit(speech(1., 215, r), 3 * r, 3 * r, 1.1, FF, d)
        self.assertLess(tempo, 1)
        self.assertAlmostEqual(len(y) / r, 1.18, 1)
        self.assertEqual(timing.fit(speech(1., 215, r), 3 * r, 3 * r, 2.5, FF, d)[1], timing.MIN_TEMPO)
        y, tempo = timing.fit(speech(2., 215, r), round(1.5 * r), round(1.5 * r), 1.4, FF, d)
        self.assertLessEqual(len(y), 1.5 * r)
        self.assertIsNone(timing.fit(speech(4., 215, r), r, r, None, FF, d)[0])

    def test_overrun_ends_before_next_line(self):
        rows = self.film.analysis["segments"]
        rows[1]["start"] = rows[0]["end"] + .3
        self.assertLessEqual(timing.slot(self.film, rows, 0)[1] / timing.RATE, 1.12 + .3 - 2 * timing.MARGIN + 1e-6)


class Export(Base):
    def test_only_the_voice_changes(self):
        self.plan("", "2 original")
        self.plan(TEXTS)
        self.record()
        self.assertIn("4 of 4 lines look fine", review.review(self.film))
        self.plan("", "1 T1\n3 T2\n4 T1")
        before = {p.name for p in self.film.folder.glob("*.mp4")}
        video, report = export.export(self.film, approved_only=True)
        self.assertIn("German: 3 of 4", report)
        self.assertNotIn(video.name, before)
        stream = lambda f: subprocess.check_output([FF, "-v", "error", "-i", f, "-map", "0:v", "-c", "copy", "-f", "md5", "-"])
        self.assertEqual(stream(video), stream(CLIP))
        subprocess.run([FF, "-v", "error", "-y", "-i", video, "-map", "0:a", "-c:a", "pcm_s24le", TMP / "out.wav"], check=True)
        mix, rate = sf.read(TMP / "out.wav", always_2d=True)
        original, _ = sf.read(self.film.audio, always_2d=True)
        n = min(len(mix), len(original))
        outside, inside = slice(round(7.5 * rate), round(13 * rate)), slice(round(5.3 * rate), round(6 * rate))
        self.assertLess(abs(n - len(original)), 2048)
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
        self.assertLess(rms(mix[outside] - original[outside]) / rms(original[outside]), .25)     # AAC loss only
        self.assertGreater(rms(mix[inside] - original[inside]), .02)
        self.assertFalse(list(self.film.folder.glob("*.tmp*")))

    def test_report_lists_only_problems(self):
        self.wrong = ("Haltet das Schiff!",)
        self.plan()
        self.record()
        report = review.review(self.film)
        self.assertIn("3 of 4 lines look fine", report)
        self.assertIn("3 T", report)
        self.assertLess(len(report.splitlines()), 8)

    def test_mixing_in_pieces_changes_nothing(self):
        n = sf.info(self.film.audio).frames
        rng = np.random.default_rng(2)
        spoken, mask = (.4 * rng.standard_normal(n)).astype("float32"), rng.random(n).astype("float32")
        whole = export.mixed(self.film, spoken, mask, 0, n)
        old = export.BLOCK
        try:
            export.BLOCK = 10 ** 9
            curve = export.level(self.film, spoken, mask)
            export.BLOCK = 100003
            self.assertLess(np.max(np.abs(export.level(self.film, spoken, mask) - curve)), 1e-6)
            parts = [export.mixed(self.film, spoken, mask, i, min(n, i + export.BLOCK)) for i in range(0, n, export.BLOCK)]
            self.assertTrue(np.array_equal(np.concatenate(parts), whole))
        finally:
            export.BLOCK = old

    def test_one_loud_moment_does_not_lower_the_film(self):
        n = sf.info(self.film.audio).frames
        spoken, mask = np.zeros(n, "float32"), np.zeros(n, "float32")
        spoken[500000:504000] = 1.4
        curve = export.level(self.film, spoken, mask)
        self.assertLess(np.max(np.abs(export.mixed(self.film, spoken, mask, 0, n) * curve[:, None])), 1.)
        self.assertLess(curve[502000], .75)
        far = np.ones(n, bool)
        far[500000 - 3 * export.REACH:504000 + 3 * export.REACH] = False
        self.assertTrue(np.all(curve[far] == 1))
        self.assertLess(np.max(np.abs(np.diff(curve))), .001)       # no audible jump

    def test_voice_reaches_the_wanted_level(self):
        rate, quiet = export.RATE, 1e-4 * np.random.default_rng(3).standard_normal(3 * export.RATE)
        spoken = quiet.copy()
        spoken[rate:round(1.4 * rate)] += speech(.4, 200, rate)             # one short word, long pauses
        self.assertAlmostEqual(export.loudness(spoken), export.loudness(speech(.4, 200, rate)), delta=2.5)
        take = .5 * speech(.5, 180, rate).astype("float64")
        take[::9000] = .9                                                   # single peaks
        out, _ = export.level_voice(take, export.loudness(spoken))
        self.assertAlmostEqual(export.loudness(out), export.loudness(spoken), delta=.5)
        self.assertLessEqual(np.max(np.abs(out)), export.VOICE_CEILING + 1e-9)

    def test_one_stressed_word_does_not_decide(self):
        rate = export.RATE
        whisper = .1 * speech(1.5, 150, rate).astype("float64")
        stressed = whisper.copy()
        stressed[:round(.2 * rate)] *= 6                                    # 15 dB louder
        self.assertLess(export.loudness(stressed) - export.loudness(whisper), 5)

    def test_speaker_does_not_jump(self):
        got = export.targets([("A", 0, -24, -60), ("A", 2, -15, -60), ("A", 4, -30, -60), ("B", 5, -10, -60), ("A", 300, -10, -60), ("A", 303, -30, -28)])
        self.assertLess(got[1] - got[0], 6)
        self.assertLess(got[1] - got[2], 9)
        self.assertGreater(got[1], got[0])                                  # the stress remains
        self.assertEqual(got[3], -10)                                       # other speakers do not count
        self.assertAlmostEqual(export.targets([("A", 0, -20, -60)])[0], -20)
        quiet = export.targets([("A", 0, -20, -60), ("B", 100, -20, -60), ("C", 200, -36, -60)])
        self.assertAlmostEqual(quiet[2], -31)                               # halfway up to six below the usual level
        self.assertGreaterEqual(got[5], -24)                                # above the background

    def test_modified_take(self):
        self.plan()
        self.record(1)
        t = next(iter(voice.load_takes(self.film)))
        with (self.film.takes / t / "take.wav").open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "modified"):
            export.export(self.film)

    def test_nothing_german(self):
        self.plan("", "1 original\n2 original\n3 original\n4 original")
        video, report = export.export(self.film)
        self.assertIsNone(video)
        self.assertIn("No video", report)


class Package(Base):
    def test_folder_can_be_moved(self):
        self.plan()
        self.record(1)
        target = TMP / "output/elsewhere"
        self.film.folder.rename(target)
        self.film = films.Film(target)
        self.assertIn("unchanged: 4", self.record(1))
        self.assertIn("4 of 4", export.export(self.film)[1])

    def test_nodes_run_in_order(self):
        old = voice.record
        voice.record = lambda film, takes, seed, tick, progress: old(film, takes, seed, checker=self.checker, synth=self.synth, tick=tick, progress=progress)
        try:
            nodes = {k: v() for k, v in mt.NODE_CLASS_MAPPINGS.items()}
            p, _ = nodes["MovieTranslatorTranslate"].run(str(self.film.folder), False, "m", "", TEXTS, "")
            p, _ = nodes["MovieTranslatorSpeak"].run(p, 1, 42)
            p, _ = nodes["MovieTranslatorReview"].run(p)
            result = nodes["MovieTranslatorExport"].run(p, False)
        finally:
            voice.record = old
        self.assertTrue(Path(result["result"][0]).is_file())
        self.assertEqual(result["ui"]["images"][0]["subfolder"], f"MovieTranslator/{self.film.folder.name}")

    def test_workflow_matches_nodes(self):
        path = ROOT / "workflows/Movie_Translator.json"
        graph = json.loads(path.read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in graph["nodes"]}
        own = [n for n in graph["nodes"] if n["type"] in mt.NODE_CLASS_MAPPINGS]
        self.assertEqual(len(own), 6)
        for n in own:
            cls = mt.NODE_CLASS_MAPPINGS[n["type"]]
            inputs = cls.INPUT_TYPES()["required"]
            widgets = [k for k, v in inputs.items() if v[0] in ("STRING", "INT", "BOOLEAN")]
            self.assertEqual(len(n.get("widgets_values", [])), len(widgets), n["type"])
            for name, value in zip(widgets, n.get("widgets_values", [])):
                self.assertIsInstance(value, {"STRING": str, "INT": int, "BOOLEAN": bool}[inputs[name][0]], (n["type"], name))
            self.assertEqual([o["type"] for o in n["outputs"]], list(cls.RETURN_TYPES))
        for link, a, slot, b, target, kind in graph["links"]:
            self.assertIn(link, nodes[a]["outputs"][slot]["links"])
            self.assertEqual(nodes[b]["inputs"][target]["link"], link)
            self.assertIn(kind, (nodes[a]["outputs"][slot]["type"],))

    def test_no_private_paths(self):
        for path in ROOT.rglob("*"):
            if path.suffix in (".py", ".md", ".json", ".ps1", ".toml", ".txt") and path.name != "config.json" and ".git" not in path.parts and path != Path(__file__):
                text = path.read_text(encoding="utf-8-sig")
                for private in ("VoiceBridge", "VOICEBRIDGE", "Users\\", "D:\\AI", "D:/AI"):
                    self.assertNotIn(private, text, path)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
