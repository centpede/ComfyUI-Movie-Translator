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
from unittest import mock

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("movie_translator", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
mt = importlib.util.module_from_spec(spec)
sys.modules["movie_translator"] = mt
spec.loader.exec_module(mt)
from movie_translator.core import analysis, base, casting, known, checker, config, export, film as films, files, group, numbers, plan, review, speakers, timing, translation, voice  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="movie-translator-"))
FF, PROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
SETTINGS = dict(ffmpeg=FF, ffprobe=PROBE, ollama_url="http://127.0.0.1:9", device="cuda", confucius_dir=str(TMP / "none"), original_voice_seconds=0)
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
        self.foreign = ()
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

            def german(s, path):
                spec = files.read_json(path.parent / "take.json")["spec"]
                return -5. if spec["speaker"] in test.foreign and not spec.get("way") else 8.
        return Listen()

    def record(self, takes=2):
        return voice.record(self.film, takes, 42, checker=self.checker, synth=self.synth, ask=self.ask)


class Sections(Base):
    """A film of 50 minutes, in numbers only: the sound is silent and the recognition simulated."""
    TALK = [(20 * i + 3., 20 * i + 6., "ABC"[i % 3] if i < 100 or i % 3 else "D", f"This is sentence number {i} here") for i in range(150)]
    VOICES = {s: np.eye(192, dtype="float32")[i] for i, s in enumerate("ABCD")}

    def setUp(self):
        super().setUp()
        self.long, self.parts, self.sloppy, self.mixed = TMP / "long.wav", [], (), {}
        if not self.long.is_file():
            sf.write(self.long, np.zeros(3000 * 16000, "int16"), 16000, subtype="PCM_16")
        self.film.speech = self.long

    def listen(self, wav, frames, cli, model, device, log):
        length = frames / 16000
        start = next(a for a, b in self.spans if abs(b - a - length) < .01 and (a, b) not in self.parts)
        self.parts.append((start, start + length))
        rows, order = [], {}
        for a, b, who, text in self.TALK:
            if start <= a and b <= start + length:
                who = self.mixed.get((start, who), who)
                rows.append(dict(start_sample=round((a - start) * 16000), end_sample=round((b - start) * 16000), text=text,
                                 speaker_id=order.setdefault(who, f"S{9 - len(order):02d}")))
        return analysis.merge_turns(rows, rows, frames)

    def times(self, wav, rows, model, language, device):
        for r in rows:
            if self.parts[-1] not in self.sloppy or r["start"] < 600:
                r["words"] = [dict(word=w, start=r["start"] + .4 * i, end=r["start"] + .4 * i + .3) for i, w in enumerate(r["text"].split())]
        return []

    def prints(self, wav, rows, log):
        who = {round(a, 2): s for a, _, s, _ in self.TALK}
        return [self.VOICES[who[round(r["start"], 2)]] for r in rows]

    def run_long(self, printer=None):
        self.spans = analysis.split(3000.)
        self.spans += [p for a, b in self.sloppy for p in ((a, (a + b) / 2 + 90), ((a + b) / 2 - 90, b))]
        with mock.patch.object(analysis, "save_vocals"), mock.patch.object(analysis.subprocess, "run"):
            result, reused = analysis.analyze(self.film, None, "English", self.listen, self.times, printer or self.prints)
        return result, reused

    def check(self, result):
        rows = result["segments"]
        self.assertEqual([(r["start"], r["text"]) for r in rows], [(a, t) for a, _, _, t in self.TALK])
        self.assertEqual([r["id"] for r in rows], list(range(1, 151)))
        self.assertEqual(len({(r["speaker"], t[2]) for r, t in zip(rows, self.TALK)}), 4)
        self.assertTrue(all(abs(r["words"][0]["start"] - r["start"]) < .01 for r in rows))

    def test_sections_cover_the_film(self):
        for seconds in (1501., 2241.7, 3000., 4483.3, 5400.):
            parts = analysis.split(seconds)
            self.assertEqual((parts[0][0], parts[-1][1]), (0, seconds))
            self.assertLessEqual(max(b - a for a, b in parts), analysis.SECTION + .01)
            for (_, end), (start, _) in zip(parts, parts[1:]):
                self.assertAlmostEqual(end - start, analysis.OVERLAP, delta=.01)

    def test_every_line_once_and_same_speakers(self):
        result, reused = self.run_long()
        self.check(result)
        self.assertEqual((len(self.parts), reused, result["problems"]), (3, False, []))
        self.assertTrue(self.run_long()[1])
        self.assertEqual(len(self.parts), 3)

    def test_without_voices_the_shared_lines_decide(self):
        def broken(*_):
            raise FileNotFoundError("no model")
        result, _ = self.run_long(broken)
        rows = result["segments"]
        self.assertIn("no model", result["problems"][0])
        self.assertEqual(len({(r["speaker"], t[2]) for r, t in zip(rows, self.TALK)}), 4)

    def test_two_people_under_one_number(self):
        start = analysis.split(3000.)[1][0]
        self.mixed = {(start, "B"): "A"}
        self.check(self.run_long()[0])

    def test_slipped_section_is_repeated_in_halves(self):
        self.sloppy = (tuple(analysis.split(3000.)[1]),)
        result, _ = self.run_long()
        self.check(result)
        self.assertEqual(len(self.parts), 5)

    def test_older_result_in_one_piece(self):
        """Many hours of takes may depend on it, so it stays unless its times are wrong."""
        first, _ = self.run_long()
        path = self.film.folder / "analysis.json"
        with mock.patch.object(analysis, "WHOLE", 9999), mock.patch.object(analysis, "save_vocals"), mock.patch.object(analysis.subprocess, "run"):
            self.spans, self.parts = [(0., 3000.)], []
            whole, _ = analysis.analyze(self.film, None, "English", self.listen, self.times)
        self.assertNotEqual(whole["key"], first["key"])
        self.assertTrue(self.run_long()[1])
        for r in whole["segments"][-20:]:
            r["words"] = []
        files.write_json(path, whole)
        self.parts = []
        self.assertFalse(self.run_long()[1])

    def test_nobody_pauses(self):
        row = lambda a, b, who: dict(start=a, end=b, start_sample=round(a * 16000), end_sample=round(b * 16000), speaker=who, text="x", words=[])
        left, right = [row(i, i + 1, "a") for i in range(300)], [row(120 + i * 1.1, 121.1 + i * 1.1, "b") for i in range(300)]
        rows = analysis.join([(0, 300, left), (120, 450, right)])
        self.assertTrue(all(a["end"] <= b["start"] + 1e-6 for a, b in zip(rows, rows[1:])))
        self.assertLess(max(b["start"] - a["end"] for a, b in zip(rows, rows[1:])), 1.2)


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


class QwenModels(unittest.TestCase):
    def test_only_the_transformers_format_is_accepted(self):
        folder = Path(tempfile.mkdtemp(dir=TMP))
        with self.assertRaisesRegex(ValueError, "-hf"):
            config.native_model("checker_model", folder)
        (folder / "config.json").write_text('{"thinker_config": {}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "-hf"):
            config.native_model("checker_model", folder)
        (folder / "config.json").write_text('{"model_type": "qwen3_asr"}', encoding="utf-8")
        config.native_model("checker_model", folder)

    def test_sound_reaches_the_model_at_16_khz_without_clipping(self):
        heard = []

        class Stop(Exception):
            pass

        def request(audio, language):
            heard.append((audio, language))
            raise Stop

        c = checker.Checker("unused", "cpu")
        c.processor = type("P", (), {"apply_transcription_request": staticmethod(request)})
        with self.assertRaises(Stop):
            c._hear(np.full(48000, 2., dtype="float32"), 48000)
        audio, language = heard[0]
        self.assertEqual((len(audio), audio.dtype, language), (16000, np.float32, "German"))
        self.assertLessEqual(float(np.abs(audio).max()), 1.)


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

    def test_word_with_its_own_pronunciation(self):
        self.assertEqual(numbers.spoken("Nur ein Gag, keine Gage."), "Nur ein Geck, keine Gage.")
        self.assertEqual(checker.judge("Nur ein Gag.", "Nur ein Geck.", ["Geck."], 2), "ok")
        self.assertEqual(checker.judge("Nur ein Gag.", "Nur ein Gag.", ["Gag."], 2), "ok")

    def test_speaker_does_not_jump(self):
        got = export.targets([("A", 0, -24, -60), ("A", 2, -15, -60), ("A", 4, -30, -60), ("B", 5, -20, -60), ("A", 300, -10, -60), ("A", 303, -30, -28)])
        self.assertLess(got[1] - got[0], 6)
        self.assertLess(got[1] - got[2], 9)
        self.assertGreater(got[1], got[0])                                  # the stress remains
        self.assertAlmostEqual(export.targets([("A", 0, -20, -60)])[0], -20)
        quiet = export.targets([("A", 0, -20, -60), ("B", 100, -20, -60), ("C", 200, -36, -60)])
        self.assertAlmostEqual(quiet[2], -27)                               # a whispered scene comes closer to the usual level
        self.assertGreaterEqual(got[5], -28 + export.CLEAR - export.SWELL)  # above the background

    def test_a_shout_stays_a_shout(self):
        """Measured in a real film: a scream 9 dB above the calm voice was only 5 dB above it in German."""
        scene = [("A", 0, -30, -60), ("B", 4, -31, -60), ("A", 8, None, -60), ("B", 12, -31, -60), ("B", 16, -30, -60)]
        level = lambda v, high=6: export.targets([(s, t, v if x is None else x, b) for s, t, x, b in scene], [0, 0, high, 0, 0])
        shout, calm = level(-23), level(-30)
        self.assertGreater(shout[2] - shout[1], 4.5)
        self.assertLess(shout[2] - shout[1], 7)
        self.assertLess(max(abs(a - b) for a, b in zip(shout[3:], calm[3:])), 1)       # the lines around it stay as they were
        self.assertLess(level(-28)[2] - level(-28)[1], 2)                              # a little louder is not a shout
        self.assertEqual(level(-23, 0), level(-23, None))                              # louder but not higher is not a shout either
        self.assertLess(level(-23, 0)[2] - level(-23, 0)[1], 3.5)
        self.assertAlmostEqual(level(-5)[2] - level(-5, 0)[2], .6 * 5)                 # mismeasured lines do not explode

    def test_scene_does_not_jump_between_speakers(self):
        """Measured in a real film: 12 dB between lines a few seconds apart, and 11 dB from one speaker to the next."""
        voices = [("A", 0, -18), ("A", 3, -29), ("A", 5, -39), ("A", 9, -40), ("B", 27, -29), ("B", 35, -27), ("A", 38, -40), ("B", 39, -27)]
        rest = [("A", 100 + 5 * i, -34, -60) for i in range(20)]
        got = export.targets([(s, t, v, -50) for s, t, v in voices] + rest)[:len(voices)]
        self.assertLess(max(abs(a - b) for a, b in zip(got, got[1:])), 6)
        self.assertGreater(got[0], got[1])

    def test_one_swell_of_music_lifts_the_scene(self):
        got = export.targets([("A", 3 * i, -30, -26 if i == 5 else -34) for i in range(11)])
        self.assertGreaterEqual(got[5], -26 + export.CLEAR - export.SWELL - .01)
        self.assertGreater(got[4], -30)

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


class Ranking(unittest.TestCase):
    """Takes without a score, as they came out of a real clip with very short voice samples."""

    def best(self, text, *takes):
        line = dict(id=3, speaker="S02", german=text)
        spec = dict(line=3, speaker="S02", text=text, say=voice.spoken(text), model=voice.MODEL)
        found = {t: dict(id=t, spec=spec, status="ready", check=check, heard=heard, score=points) for t, check, heard, points in takes}
        return voice.ranked(line, found)[0]["id"]

    def test_best_understood_take_wins_without_a_score(self):
        text = "Hey, frohe Weihnachten."
        unclear = "9", "ending_unclear", "Hey, frohe Weihnachten.", None
        self.assertEqual(self.best(text, ("0", "mismatch", "Hey froh am Inhalten", None), unclear), "9")
        self.assertEqual(self.best(text, ("0", "mismatch", "Hey, Froevine Ochsen.", None), ("5", "mismatch", "Hey, froh erweiteren", None)), "5")
        self.assertEqual(self.best(text, unclear, ("z", "ok", "Hey frohe Weihnachten.", 9.)), "z")


class Own(Base):
    """A sound file of one's own for a line."""

    def test_own_recording_wins_until_it_is_removed(self):
        self.plan()
        self.record(1)
        line = plan.load_plan(self.film)["lines"][2]
        best = lambda: voice.ranked(line, voice.load_takes(self.film))[0]
        usual, path = best()["id"], self.film.folder / "own/0h00m20s.wav"
        path.parent.mkdir()
        sf.write(path, np.stack([speech(.7, 400, 22050)] * 2, 1), 22050)         # stereo, another rate, another pitch
        self.batches = 0
        report = self.record(1)
        self.assertEqual(self.batches, 0)                                        # nothing else is spoken again
        self.assertIn("Line 3: own recording used", report)
        mine = best()
        self.assertEqual(mine["spec"]["model"], voice.OWN)
        self.assertAlmostEqual(mine["seconds"], .7, delta=.1)
        self.assertEqual(sum(t["used"] == "german" for t in files.read_json(export.export(self.film)[0].with_suffix(".json"))["timeline"]), 4)
        self.assertIn("unchanged: 5", self.record(1))
        table = voice.numbered(self.film, line, voice.load_takes(self.film))
        number = next(n for n, t in table.items() if t["id"] == usual)
        self.assertEqual(self.plan(decisions=f"3 T{number}")["lines"][2]["approved"], usual)      # a decision counts more
        self.plan(decisions="3 open")
        path.unlink()
        self.assertEqual(best()["id"], usual)

    def test_wrong_time_or_too_long_is_reported(self):
        self.plan()
        (self.film.folder / "own").mkdir()
        sf.write(self.film.folder / "own/0h00m09s.wav", speech(1, 215, 22050), 22050)
        sf.write(self.film.folder / "own/0h00m20s.wav", speech(12, 215, 22050), 22050)
        report = self.record(1)
        self.assertIn("0h00m09s.wav: no single line", report)
        self.assertIn("Line 3: the own recording does not fit", report)
        self.assertNotEqual(voice.ranked(plan.load_plan(self.film)["lines"][2], voice.load_takes(self.film))[0]["spec"]["model"], voice.OWN)


class Page(Base):
    """What the page does."""

    def page(self, find=None):
        with mock.patch.object(casting.faces, "Finder", find or mock.Mock(side_effect=ImportError("cv2"))):
            return casting.cast(self.film)

    def person(self, data, speaker):
        return next(p for p in data["people"] if p["speaker"] == speaker)

    def keys(self, data, speaker):
        return [s["key"] for s in data["lines"] if s["speaker"] == speaker and s["offered"]]

    def save(self, done=None, **change):
        """What the page does: send its whole state. change replaces parts of it, None as a value removes one."""
        lines, chosen = plan.load_plan(self.film)["lines"], casting.confirmed(self.film, self.film.analysis["segments"], plan.load_plan(self.film)["lines"])
        data = dict(state=casting.state(self.film), done=done, who={str(s["id"]): s["speaker"] for s in lines if "moved_from" in s},
                    original={str(s["id"]): s["original"] for s in lines if "original_from" in s},
                    german={str(s["id"]): s["german"] for s in lines if "german_from" in s},
                    voices={n: [f"{a}-{b}" for a, b in c["spans"]] for n, c in chosen.items()}, names=casting.names_of(self.film, chosen), modes=casting.modes_of(self.film))
        for field, values in change.items():
            data[field] = {k: v for k, v in {**data[field], **{str(k): v for k, v in values.items()}}.items() if v is not None}
        return casting.save(self.film, data)

    def line(self, n):
        return plan.load_plan(self.film)["lines"][n - 1]


class Voices(Page):
    """Confirmed samples, moved lines, and pictures of the people."""

    def sample(self, speaker="S01"):
        p = plan.load_plan(self.film)
        return voice.reference(self.film, self.film.analysis["segments"], p["lines"], speaker, casting.confirmed(self.film, self.film.analysis["segments"], p["lines"]))

    def clip(self, line, values):
        """Clipped values in the separated speech of a line, as in a film with loud sound."""
        x, rate = sf.read(self.film.speech, dtype="float32")
        start = self.film.analysis["segments"][line - 1]["start_sample"]
        x[start + 1000:start + 1000 + values] = 1
        sf.write(self.film.speech, x, rate, subtype="FLOAT")

    def test_a_few_clipped_values_do_not_silence_a_person(self):
        """A single clipped value kept the original sound of everybody with only one line."""
        self.plan()
        self.clip(2, 4)
        self.assertAlmostEqual(self.sample("S02")["seconds"], .72, places=2)
        line = self.page()[0]["lines"][1]
        self.assertEqual((line["clean"], line["slight"], line["offered"]), (False, True, True))
        self.record(1)
        self.assertTrue(voice.ranked(self.line(2), voice.load_takes(self.film)))

    def test_heavily_clipped_lines_are_no_sample(self):
        self.plan()
        self.clip(2, 400)
        self.assertIsNone(self.sample("S02"))

    def test_clipped_lines_only_count_if_there_is_too_little_else(self):
        rows, lines = self.film.analysis["segments"], self.plan()["lines"]
        self.clip(1, 1)
        ids = lambda: [r["id"] for *_, r in casting.own(self.film, rows, lines, "S01")]
        self.assertEqual(ids(), [4, 1, 3])
        with mock.patch.object(casting, "LEAST", 2):           # lines 3 and 4 are enough, the voice stays as it was
            self.assertEqual(ids(), [4, 3])

    def test_a_slightly_clipped_own_line_comes_before_moved_ones(self):
        """Otherwise a person would speak with the voice of whoever said the moved lines."""
        rows, lines = self.film.analysis["segments"], self.plan()["lines"]
        self.clip(2, 1)
        plan.move_lines(dict(lines=lines), {3}, "S02")
        self.assertEqual([r["id"] for *_, r in casting.own(self.film, rows, lines, "S02")], [2])

    def test_without_choice_nothing_changes(self):
        """The sample must be the same bytes as in 1.4.0, or every film would be spoken again."""
        x, rows = files.read_speech(self.film.speech), self.film.analysis["segments"]
        parts = []
        for r in rows:
            if r["speaker"] == "S01":
                y = x[r["start_sample"]:r["end_sample"]].copy()
                y[:80] *= np.linspace(0, 1, 80)
                y[-80:] *= np.linspace(1, 0, 80)
                parts += [y, np.zeros(1920, "float32")]
        files.write_mono(TMP / "old.wav", np.concatenate(parts[:-1]), 16000)
        self.assertEqual(self.sample()["sha256"], files.sha(TMP / "old.wav"))

    def test_confirming_the_automatic_sample_reuses_all_takes(self):
        self.plan()
        self.record(1)
        data, problem = self.page()
        self.assertIn("cv2", problem)
        self.assertTrue(casting.waiting(self.film))
        self.assertFalse(self.person(data, "S01")["selected"])
        self.save("german", voices=dict(S01=self.keys(data, "S01")), names=dict(S01="Ann"))
        self.assertFalse(casting.waiting(self.film))
        report = self.record(1)
        self.assertIn("unchanged: 4", report)
        self.assertIn("confirmed by you", report)
        self.assertEqual((self.person(self.page()[0], "S01")["name"], self.person(self.page()[0], "S01")["selected"]), ("Ann", self.keys(data, "S01")))

    def test_other_sample_speaks_only_this_person_again(self):
        self.plan()
        self.record(1)
        self.save(voices=dict(S01=self.keys(self.page()[0], "S01")[-1:]))
        self.assertIn("New: 3, only adjusted: 0, unchanged: 1", self.record(1))
        self.save(voices=dict(S01=None))
        self.assertIn("unchanged: 4", self.record(1))

    def test_no_mix_of_old_and_new_voice(self):
        """Seen in a real film: 45 of 125 lines of one person had the new voice, the others the old one."""
        self.plan()
        self.record(1)
        old = {t["id"] for t in voice.load_takes(self.film).values()}
        for path in self.film.takes.glob("*/take.json"):       # the old takes would win by score
            files.write_json(path, dict(files.read_json(path), score=-1))
        self.save(voices=dict(S01=self.keys(self.page()[0], "S01")[-1:]))
        self.record(1)
        new, lines = voice.load_takes(self.film), plan.load_plan(self.film)["lines"]
        sha = self.sample()["sha256"]
        for s in lines:
            best = voice.ranked(s, new)[0]
            self.assertEqual(best["id"] in old, s["speaker"] != "S01")
            if s["speaker"] == "S01":
                self.assertEqual(best["spec"]["voice"], sha)
        self.assertTrue(all("old_voice" not in files.read_json(f) for f in self.film.takes.glob("*/take.json")))
        self.assertIn("4 of 4", export.export(self.film)[1])
        self.save(voices=dict(S01=None))
        self.assertIn("unchanged: 4", self.record(1))          # back to the old sample without speaking again
        self.assertTrue(all(voice.ranked(s, voice.load_takes(self.film))[0]["id"] in old for s in lines))

    def test_merging_keeps_the_voice(self):
        before = self.sample("S02")["sha256"]
        self.save(who={1: "S02", 3: "S02"})
        self.assertEqual(self.sample("S02")["sha256"], before)
        self.save(who={1: "S03", 3: "S03"})                    # a new person has only moved lines
        self.assertIsNotNone(self.sample("S03"))

    def test_choice_survives_new_numbers(self):
        self.save("german", voices=dict(S01=self.keys(self.page()[0], "S01")[:1]), names=dict(S01="Ann", S02="Bob"))
        before = self.sample()["sha256"]
        a = self.film.analysis
        for r in a["segments"]:
            r["speaker"] = {"S01": "S07", "S02": "S01"}[r["speaker"]]
            r["id"] += 10
        files.write_json(self.film.folder / "analysis.json", dict(a, key="new"))
        self.assertEqual(self.sample("S07")["sha256"], before)
        self.assertTrue(casting.waiting(self.film))
        self.assertFalse(self.sample("S01")["confirmed"])
        people = {p["speaker"]: p["name"] for p in self.page()[0]["people"]}
        self.assertEqual(people, dict(S07="Ann", S01=""))      # Bob's number now means somebody else

    def test_choices_of_older_versions_stay(self):
        key = self.keys(self.page()[0], "S01")[0]
        files.write_json(self.film.folder / "voices.json", dict(done=self.film.analysis["key"], choices=[
            dict(speaker="S01", name="Ann", spans=[[int(n) for n in key.split("-")]])]))
        p = self.person(self.page()[0], "S01")
        self.assertEqual((p["name"], p["selected"]), ("Ann", [key]))
        before = self.sample()["sha256"]
        self.save("original")
        self.assertEqual(self.sample()["sha256"], before)
        self.assertEqual((casting.waiting(self.film, "original"), casting.waiting(self.film, "german")), (False, True))

    def test_wrong_data_is_refused(self):
        self.plan()
        before = files.sha(self.film.plan)
        for bad in (dict(voices=dict(S01=["0-9"])), dict(voices=dict(S01=[])), dict(who={99: "S01"}), dict(who={1: "X"}), dict(who={1: 5}),
                    dict(german={1: "x" * 399}), dict(german={1: " "}), dict(original={1: " "}), dict(original={1: "x" * 401})):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.save(**bad)
        for bad in ([], {}, dict(state=casting.state(self.film))):
            with self.assertRaises(ValueError):
                casting.save(self.film, bad)
        with self.assertRaises(ValueError):
            self.save("other")
        with self.assertRaises(casting.Outdated):
            casting.save(self.film, dict(state="old", who={}, original={}, german={}, voices={}, names={}, modes={}))
        self.assertEqual(files.sha(self.film.plan), before)
        self.assertFalse((self.film.folder / "voices.json").exists())

    def who(self):
        return [s["speaker"] for s in plan.load_plan(self.film)["lines"]]

    def test_moved_lines_and_old_corrections(self):
        self.plan("1 | - | S02")
        self.assertEqual(self.who(), ["S02", "S02", "S01", "S01"])
        self.save(who={1: "S01"})
        self.plan("1 | - | S02")            # the old row is still in the field
        self.assertEqual(self.who()[0], "S01")
        self.save(who={1: "S03", 2: "S03"})
        self.plan("1 | - | S02")
        self.assertEqual(self.who(), ["S03", "S03", "S01", "S01"])
        self.plan("1 | - | S01")            # a new row counts
        self.assertEqual(self.who()[0], "S01")
        self.plan("1 | - | S02")
        self.assertEqual(self.who()[0], "S02")
        self.save(who={2: None})
        self.assertNotIn("moved_from", plan.load_plan(self.film)["lines"][1])

    def test_moved_line_is_no_sample_anymore(self):
        self.save(voices=dict(S01=self.keys(self.page()[0], "S01")))
        self.save(who={1: "S02"})
        self.assertEqual(len(casting.confirmed(self.film, self.film.analysis["segments"], plan.load_plan(self.film)["lines"])["S01"]["spans"]), 2)

    def test_pictures_show_the_right_moment(self):
        """A film that is dark before second 10 and bright afterwards."""
        clip = TMP / "steps.mp4"
        subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:s=160x90:r=25:d=10", "-f", "lavfi", "-i", "color=white:s=160x90:r=25:d=10",
                        "-filter_complex", "[0][1]concat=n=2", "-c:v", "libx264", str(clip)], check=True)
        self.film.project["source"]["path"] = str(clip)
        self.film.project["media"]["video_stream"] = 0
        light = {n: p.mean() for n, p in casting.pictures(self.film, {n: 1 for n in range(12, 30)}, lambda: None)}
        self.assertEqual(sorted(light), list(range(12, 30)))
        self.assertLess(max(light[n] for n in range(12, 20)), 30)
        self.assertGreater(min(light[n] for n in range(20, 30)), 200)

    def test_faces_find_their_voices(self):
        rng = np.random.default_rng(3)
        people = rng.standard_normal((3, 128))
        speakers = {n: f"S{n % 3 + 1:02d}" for n in range(60)}
        features, owners = [], []
        for n in range(60):
            shown = {n % 3} if n % 4 else {n % 3, (n + 1) % 3}
            if n % 7 == 0:
                shown = {(n + 1) % 3}       # only the listener can be seen
            for k in shown:
                v = people[k] + .45 * rng.standard_normal(128)
                features.append(v / np.linalg.norm(v))
                owners.append(n)
        groups, person = casting.faces.assign(np.array(features), owners, speakers)
        self.assertEqual(sorted(person), ["S01", "S02", "S03"])
        self.assertEqual(len(set(person.values())), 3)
        self.assertEqual(casting.faces.assign(np.zeros((0, 128)), [], speakers)[1], {})

    def test_node_stops_once(self):
        node = mt.NODE_CLASS_MAPPINGS["MovieTranslatorVoices"]()
        graph = types.ModuleType("comfy_execution.graph")
        graph.ExecutionBlocker = lambda message: ("stopped", message)
        with mock.patch.dict(sys.modules, {"comfy_execution": types.ModuleType("comfy_execution"), "comfy_execution.graph": graph}), \
                mock.patch.object(casting.faces, "Finder", side_effect=ImportError("cv2")):
            folder = str(self.film.folder)
            self.assertEqual(node.run(plan=folder, confirm=False)[0], folder)
            result = node.run(plan=folder, confirm=True)
            self.assertEqual(result["result"][0], ("stopped", None))
            self.assertTrue(result["ui"]["movie_translator_voices"][0]["waiting"])
            self.save("german")
            self.assertEqual(node.run(plan=folder, confirm=True)["result"][0], folder)
            first = mt.NODE_CLASS_MAPPINGS["MovieTranslatorOriginal"]()        # both stops are independent
            self.assertEqual(first.run(analysis=folder, confirm=True)["result"][0], ("stopped", None))
            self.save("original")
            self.assertEqual(first.run(analysis=folder, confirm=True)["result"][0], folder)
            answer = Translate.answer(self, meaning="x", de="Hallo.")
            with mock.patch.object(translation, "_ollama", lambda url, body: answer(body)):
                translate = mt.NODE_CLASS_MAPPINGS["MovieTranslatorTranslate"]()
                translate.run(folder, True, "m", "", "", "")
                self.assertTrue(casting.waiting(self.film))                    # new texts are shown again
                self.save("german")
                translate.run(folder, True, "m", "", "", "")
                self.assertFalse(casting.waiting(self.film))

    def test_corrected_original_is_translated_again(self):
        p, ask = self.plan("2 | Von Hand."), Translate.answer(self, meaning="x", de="Hallo.")
        translation.translate(p, "m", "", "", ask=ask)
        plan.save_plan(self.film, p)
        was = self.line(1)["original"]
        self.save(original={1: "New words.", 2: "Other words."})
        self.assertEqual((self.line(1)["original"], self.line(1)["german"], self.line(1)["stale"]), ("New words.", "Hallo.", True))
        p = plan.load_plan(self.film)
        self.assertEqual(translation.translate(p, "m", "", "", ask=Translate.answer(self, meaning="x", de="Neu.")), 1)
        self.assertEqual([s["german"] for s in p["lines"]], ["Neu.", "Von Hand.", "Hallo.", "Hallo."])
        self.assertIn("New words.", self.body["messages"][1]["content"])
        plan.save_plan(self.film, p)
        self.save(original={1: None})                          # the old translation returns with the old text
        self.assertEqual((self.line(1)["original"], self.line(1)["german"]), (was, "Hallo."))
        self.assertFalse({"original_from", "stale"} & set(self.line(1)))
        self.save(original={1: "New words."})
        self.save(original={1: None})                          # undone before it was translated
        self.assertEqual(self.line(1)["german"], "Hallo.")
        self.assertEqual(translation.translate(plan.load_plan(self.film), "m", "", "", ask=ask), 0)

    def test_original_corrected_before_the_first_translation(self):
        self.save(original={1: "New words."})
        p = plan.load_plan(self.film)
        translation.translate(p, "m", "", "", ask=Translate.answer(self, meaning="x", de="Neu."))
        plan.save_plan(self.film, p)
        self.save(original={1: None})
        self.assertEqual(translation.translate(plan.load_plan(self.film), "m", "", "", ask=Translate.answer(self, meaning="x", de="Alt.")), 1)

    def test_changed_german_text(self):
        self.plan()
        self.record(1)
        first = self.line(1)["german"]
        text = first[:-1] + "!"
        self.save(german={1: f"  {text}\n"})
        self.assertEqual((self.line(1)["german"], self.line(1)["by_hand"]), (text, True))
        self.plan()                                            # the old row is still in corrections
        self.assertEqual(self.line(1)["german"], text)
        self.assertIn("New: 1, only adjusted: 0, unchanged: 3", self.record(1))
        self.save(german={1: None})
        self.assertEqual(self.line(1)["german"], first)
        self.assertNotIn("german_from", self.line(1))
        self.assertIn("New: 0, only adjusted: 0, unchanged: 4", self.record(1))
        self.save(german={1: text})
        self.plan("1 | Ganz neu.")                             # a new row counts
        self.assertEqual(self.line(1)["german"], "Ganz neu.")

    def test_page_and_program_choose_the_same_sample(self):
        """The page works out the automatic sample itself. Both must follow the same rules."""
        self.plan()
        data = self.page()[0]
        rows, lines = self.film.analysis["segments"], plan.load_plan(self.film)["lines"]
        for field, pool in zip(("clean", "slight"), casting.sound(self.film, rows, {s["id"] for s in lines})):
            self.assertEqual({s["id"] for s in data["lines"] if s[field]}, {n for _, n, _ in pool})
        for s in data["lines"]:
            least, easy, most = s["limits"]
            self.assertTrue(1 <= least <= easy <= most <= 400, s)
        self.assertEqual(data["state"], casting.state(self.film))

    def test_button_finds_the_film(self):
        server = sys.modules["movie_translator.server"]
        source = Path(self.film.project["source"]["path"])
        with mock.patch.object(config, "output_root", return_value=self.film.folder.parent):
            with self.assertRaises(FileNotFoundError):         # recognized, but the page was never made
                server.find(source)
            self.page()
            self.assertEqual(server.find(source), self.film.folder.name)
            spare = self.film.folder.with_name(self.film.folder.name + "_old")
            shutil.copytree(self.film.folder, spare)
            other = TMP / "same_size.mp4"
            other.write_bytes(b"x" * source.stat().st_size)
            renamed = TMP / "renamed.mp4"
            shutil.copy(source, renamed)
            try:
                self.assertEqual(server.find(renamed), self.film.folder.name)
                with self.assertRaises(FileNotFoundError):
                    server.find(other)
                with self.assertRaises(FileNotFoundError):
                    server.find(TMP / "missing.mp4")
            finally:
                shutil.rmtree(spare)


class BaseVoices(Page):
    """People with too little original speech speak after a German base voice."""

    def setUp(self):
        super().setUp()
        folder = TMP / "base"
        folder.mkdir(exist_ok=True)
        known = []
        for name, hz in (("low", 120), ("middle", 200), ("high", 300)):
            sf.write(folder / f"{name}.flac", speech(2, hz, 24000), 24000)
            known.append(dict(name=name, who="man" if hz < 150 else "girl", phrases=[dict(span=[0, 32000], manner=timing.manner(speech(2, hz, 16000), 16000)),
                                                  dict(span=[0, 16000], manner=(20, 5, 0))]))
        files.write_json(folder / "voices.json", dict(voices=known))
        self.enough(3)              # S01 has 3.6 s, S02 has 0.7 s
        self.foreign = ("S01", "S02")
        for change in (mock.patch.object(base, "FOLDER", folder), mock.patch.dict(SETTINGS)):
            change.start()
            self.addCleanup(change.stop)
        self.jobs, plain = [], self.synth

        def synth(jobs, *rest):
            self.jobs += jobs
            return plain(jobs, *rest)
        self.synth = synth

    def enough(self, seconds):
        SETTINGS["original_voice_seconds"] = seconds
        self.addCleanup(SETTINGS.update, original_voice_seconds=0)

    def best(self, n):
        return voice.ranked(self.line(n), voice.load_takes(self.film))[0]

    def test_only_people_with_little_speech_get_a_base_voice(self):
        self.enough(0)
        self.plan()
        self.record()
        before = {t["id"] for t in voice.load_takes(self.film).values()}
        self.enough(3)
        self.jobs.clear()
        report = self.record()
        self.assertIn("unchanged: 6", report)                                     # finished takes of S01 stay valid
        self.assertRegex(report, "Speaker S02: .*German base voice")
        self.assertNotRegex(report, "Speaker S01: .*German base voice")
        self.assertEqual([bool(j.get("pattern")) for j in self.jobs], [True] * 3)
        self.assertTrue(all(Path(j["pattern"]).is_file() for j in self.jobs))
        self.assertNotIn(self.best(2)["id"], before)
        self.assertIn(self.best(1)["id"], before)
        self.assertIn("4 of 4", export.export(self.film)[1])
        self.jobs.clear()
        self.assertIn("unchanged: 9", self.record())
        self.save(modes=dict(S02="original"))                                     # by hand, and back to the takes from before
        self.assertIn("unchanged: 8", self.record())
        self.assertIn(self.best(2)["id"], before)
        self.assertFalse(self.jobs)

    def test_little_speech_without_an_accent_keeps_the_original_voice(self):
        self.enough(0)
        self.plan()
        self.record()
        before = {t["id"]: (t["check"], t["score"]) for t in voice.load_takes(self.film).values()}
        self.enough(3)
        self.foreign = ("S01",)                                                   # S01 speaks enough, so nobody measures that
        self.jobs.clear()
        report = self.record()
        self.assertFalse(self.jobs)
        self.assertRegex(report, "unchanged: 8(.|\n)*Speaker S02: .*no accent found")
        takes = voice.load_takes(self.film)
        self.assertEqual({t["id"]: (t["check"], t["score"]) for t in takes.values()}, before)
        self.assertEqual({t["spec"]["speaker"] for t in takes.values() if "german" in t}, {"S02"})
        self.wrong = ("Kapitän!",)                                                # not understood counts like an accent
        for t in takes.values():
            t.pop("old_voice")
            if t["spec"]["speaker"] == "S02":
                t.pop("check")
                files.write_json(self.film.takes / t["id"] / "take.json", t)
        self.assertIn("Accent with the original voice: S02 100%", self.record())
        self.assertTrue(any(j.get("pattern") for j in self.jobs))

    def test_choice_by_hand_and_short_selection(self):
        kinds = lambda: [casting.voice_of(self.film, self.film.analysis["segments"], (p := plan.load_plan(self.film))["lines"], s,
                         casting.confirmed(self.film, self.film.analysis["segments"], p["lines"]).get(s), casting.modes_of(self.film).get(s)) for s in ("S01", "S02")]
        self.assertEqual(kinds(), ["original", "try"])
        data = self.page()[0]
        self.assertEqual((data["enough"], data["least"], data["base"]), (3, 3, True))
        self.save(voices=dict(S01=self.keys(data, "S01")[:1]))
        self.assertEqual(kinds(), ["try", "try"])
        self.save(modes=dict(S01="original", S02="original"))
        self.assertEqual(kinds(), ["original", "original"])
        self.assertEqual(self.person(self.page()[0], "S01")["mode"], "original")
        with self.assertRaises(ValueError):
            self.save(modes=dict(S01="other"))
        self.save(modes=dict(S01=None, S02=None), voices=dict(S01=None))
        self.enough(0)
        self.assertEqual(kinds(), ["original", "original"])

    def test_without_the_folder_everybody_keeps_the_original_voice(self):
        with mock.patch.object(base, "FOLDER", TMP / "nowhere"):
            self.plan()
            self.save(modes=dict(S02="base"))
            self.assertIn("New: 8", self.record())
        self.assertFalse(any("pattern" in j for j in self.jobs))

    def test_unclear_lines_try_other_ways(self):
        self.plan()
        self.wrong = ("Kapitän!",)
        self.record()
        ways = [t["spec"]["way"] for t in voice.load_takes(self.film).values() if t["spec"]["line"] == 2 and "way" in t["spec"]]
        self.assertEqual(len(ways), 6)
        self.assertEqual(ways.count(None), 1)                                     # the original voice alone is the last resort
        self.assertEqual(sum(w is not None and w[-1] is None for w in ways), 2)

    def test_the_take_closest_to_the_original_line_wins(self):
        take = lambda pitch, effort, way=[2, "low", [0, 1], 0, None]: voice.score(dict(status="ready", check="ok", tempo=1, clipped=0, height=pitch, effort=effort,
                                                                               speaker_pitch=80, aim=[90, -10], spec=dict(way=way)))
        self.assertLess(take(90, -10), take(85, -10))
        self.assertLess(take(90, -10), take(90, -20))
        self.assertLess(take(85, -14), take(90, -10, None))

    def test_mumbled_words_and_the_right_kind_of_voice(self):
        row, own = self.film.analysis["segments"][1], timing.manner(speech(1, 120, 16000), 16000)[0]       # Captain!
        height = lambda usual, short: base.target(self.film, row, usual, short)[0]
        self.assertAlmostEqual(height(own + 6, False), own, delta=1)
        self.assertEqual(height(own + 6, True), own + 6)          # never lower than usual
        self.assertAlmostEqual(height(own - 6, True), own, delta=1)
        self.assertEqual([n for n, *_ in base.fitting((99, 5, 0), 82.)], ["low"])
        self.assertEqual({n for n, *_ in base.fitting((82, 5, 0), 99.)}, {"middle", "high"})
        self.assertEqual(len(base.fitting((99, 5, 0), 90.)), 3)

    def test_pitch_of_children_and_shouts(self):
        for hz in (100, 200, 300, 400, 520, 600):
            self.assertAlmostEqual(timing.manner(speech(2, hz, 16000), 16000)[0], 12 * np.log2(hz), delta=.8, msg=hz)

    def test_base_voice_is_moved_only_a_little(self):
        names = {name: move for name, _, move in base.fitting((timing.pitch(speech(2, 500, 16000), 16000) or 107., 5., -10.))}
        self.assertEqual(len(names), 3)
        self.assertTrue(all(abs(v) <= base.SHIFT for v in names.values()))
        path = base.pattern(self.film, ("low", [0, 32000], 3.), None, FF)
        self.assertAlmostEqual(timing.pitch(files.read_mono(path, 16000), 16000) - timing.pitch(speech(2, 120, 16000), 16000), 3, delta=.6)


class Group(Page):
    """Several voices say one line together."""

    def setUp(self):
        super().setUp()
        self.jobs, self.silent, plain = [], (), self.synth

        def synth(jobs, *rest):
            self.jobs += jobs
            out = plain(jobs, *rest)
            for job in jobs:
                if any(job["id"].endswith(name) for name in self.silent):
                    Path(job["out"]).unlink()
                    out[job["id"]] = dict(ok=False, error="no voice")
            return out
        self.synth = synth
        self.plan()

    def takes(self, n):
        return [t for t in voice.load_takes(self.film).values() if voice.fresh(self.line(n), t)]

    def test_a_group_has_several_voices_and_a_mixed_take(self):
        self.record(1)
        others = {t["id"] for n in (1, 3, 4) for t in self.takes(n)}
        self.jobs.clear()
        self.save(modes=dict(S02="group"))
        report = self.record(1)
        self.assertRegex(report, "New: 1, .*unchanged: 3(.|\n)*Speaker S02: a group of 6 German base voices")
        self.assertEqual(len({j["reference"] for j in self.jobs}), 6)
        self.assertEqual({j["text"] for j in self.jobs}, {"Kapitän!"})
        take, = self.takes(2)
        self.assertEqual((take["status"], [n for n, _ in take["spec"]["group"]]), ("ready", group.members("group")))
        self.assertEqual({p.name for p in (self.film.takes / take["id"]).glob("[mfbg][0-9]*.wav")}, set())       # the single voices are cleaned up
        self.assertEqual({t["id"] for n in (1, 3, 4) for t in self.takes(n)}, others)
        self.assertIn("4 of 4", export.export(self.film)[1])
        self.jobs.clear()
        self.assertIn("unchanged: 4", self.record(1))
        self.save(modes=dict(S02="group_men"))                 # another group, so the old take does not count anymore
        self.record(1)
        self.assertEqual(len(self.jobs), 6)
        self.assertNotEqual(self.takes(2)[0]["id"], take["id"])
        self.jobs.clear()
        self.save(modes=dict(S02=None))
        self.assertIn("unchanged: 4", self.record(1))
        self.assertFalse(self.jobs)

    def test_a_group_needs_no_sample(self):
        self.save(modes=dict(S02="group_children"))
        with mock.patch.object(voice, "reference", side_effect=lambda film, rows, lines, name, choices, real=voice.reference: self.fail("sample") if name == "S02" else real(film, rows, lines, name, choices)):
            self.record(1)
        self.assertEqual(len(self.takes(2)), 1)

    def test_missing_voices(self):
        self.save(modes=dict(S02="group"))
        self.silent = ("m40", "f60")
        self.record(1)
        self.assertEqual(self.takes(2)[0]["status"], "ready")
        self.silent = group.MEMBERS["group_men"][:4]
        self.save(modes=dict(S02="group_men"))
        with self.assertRaisesRegex(RuntimeError, "no voice"):
            self.record(1)
        with mock.patch.object(base, "FOLDER", TMP / "nowhere"):
            self.assertNotIn("a group of", self.record(1))

    def test_every_kind_is_complete(self):
        who = {name: kind for name, *_, kind in base.voices()}
        for kind, allowed in dict(group={"man", "woman"}, group_men={"man"}, group_women={"woman"}, group_children={"boy", "girl"}).items():
            self.assertEqual((len(group.members(kind)), {who[n] for n in group.members(kind)}), (6, allowed), kind)

    def test_voices_follow_the_same_rhythm(self):
        """Three sounds with different pauses must meet, and the pitch must not change."""
        def words(gaps, hz):
            tones = [np.diff(speech(.35, hz, 44100), prepend=0) * 9, speech(.35, hz, 44100), speech(.35, hz, 44100) * np.linspace(1, .2, 15435)]
            return np.concatenate([np.concatenate([t.astype("float32"), np.zeros(round(g * 44100), "float32")]) for t, g in zip(tones, gaps)])
        lead, other = words((.1, .3, 0), 200), words((.35, .05, 0), 150)
        out = group.follow(other, group.times(lead, other))
        self.assertLess(abs(len(out) - len(lead)), 1500)
        loud = lambda x: np.array([np.sqrt(np.mean(x[i:i + 882] ** 2)) > .02 for i in range(0, 50000, 882)])
        self.assertGreater(np.mean(loud(out) == loud(lead)), np.mean(loud(other) == loud(lead)) + .1)
        self.assertAlmostEqual(timing.pitch(out, 44100), timing.pitch(other, 44100), delta=.5)
        mixed = group.together([lead, other])
        self.assertAlmostEqual(float(np.max(np.abs(mixed))), .9, places=3)


class Known(Page):
    """Short passages of people who are known from longer ones."""
    PRINTS = np.eye(192, dtype="float32")

    def recognize(self, alike, seen=None, limit=3):
        """alike: how much S02 (0.7 s) sounds like S01 (3.6 s), seen: lines that show the face of S01"""
        first, other = self.PRINTS[:2]
        mixed = alike * first + (1 - alike ** 2) ** .5 * other
        printer = lambda wav, rows, log: [first if r["speaker"] == "S01" else mixed for r in rows]
        (self.film.folder / "known.json").unlink(missing_ok=True)
        with mock.patch.object(known, "KNOWN", limit), mock.patch.object(known, "visible", lambda *a: {n: {"S01"} for n in seen or ()}):
            return known.recognize(self.film, printer)

    def test_rules(self):
        d = known.decide
        self.assertEqual(d({"S01": .85, "S02": .6}, 2, {}), ("S01", True))
        self.assertEqual(d({"S01": .85, "S02": .8}, 2, {}), ("S01", False))                # two people sound alike
        self.assertEqual(d({"S01": .85, "S02": .8}, 2, {"S01": .5}), ("S01", True))        # the face decides
        self.assertEqual(d({"S01": .85, "S02": .6}, .5, {}), ("S01", False))               # a single word
        self.assertEqual(d({"S01": .5, "S02": .3}, .5, {"S01": 1}), ("S01", True))
        self.assertEqual(d({"S01": .5, "S02": .3}, 2, {"S02": 1}), (None, False))          # somebody else can be seen
        self.assertEqual(d({"S01": .3}, 2, {"S01": 1}), (None, False))
        self.assertEqual(d({}, 2, {}), (None, False))

    def test_joined_shown_and_taken_back(self):
        self.assertEqual(self.line(2)["speaker"], "S02")
        self.assertRegex(self.recognize(.6, [2])[0], "S02 recognized as S01: 1 lines")
        self.assertEqual((self.line(2)["speaker"], self.line(2)["moved_from"]), ("S01", "S02"))
        data = self.page()[0]
        self.assertEqual((data["lines"][1]["speaker"], data["lines"][1]["speaker_from"]), ("S01", "S02"))
        self.save(who={2: None})
        self.assertEqual(self.line(2)["speaker"], "S02")
        self.assertEqual(known.recognize(self.film, None), [])                             # asked only once per recognition
        self.assertEqual(self.line(2)["speaker"], "S02")

    def test_uncertain_and_strange_voices_stay(self):
        self.assertIn("not certain", self.recognize(.7)[0])
        self.assertEqual(self.line(2)["speaker"], "S02")
        self.assertEqual([self.person(self.page()[0], s)["like"] for s in ("S01", "S02")], [None, "S01"])
        self.assertEqual(self.recognize(.3, [2]), [])
        self.assertEqual(self.recognize(.9, [2], 100), [])                                 # nobody is known

    def test_finished_and_corrected_films_stay(self):
        p = plan.load_plan(self.film)
        plan.apply_corrections(p, "2 | - | S05")
        plan.save_plan(self.film, p)
        self.recognize(1, [2])
        self.assertEqual(self.line(2)["speaker"], "S05")
        self.plan("2 | - | S02")
        self.page()
        self.save(done="original")
        self.assertEqual(self.recognize(1, [2]), [])
        (self.film.folder / "voices.json").unlink()
        self.plan()
        self.record()
        self.assertEqual(self.recognize(1, [2]), [])
        self.assertEqual(self.line(2)["speaker"], "S02")


class Split(Page):
    """The recognition took two people for one."""

    def setUp(self):
        super().setUp()
        a = self.film.analysis
        r = a["segments"][3]            # She's not | taking us alive!
        r["words"] = [dict(word=w, start=r["start"] + s, end=r["start"] + e) for w, s, e in (("She's", 0, .3), ("not", .3, .5), ("taking", .7, 1), ("us", 1, 1.1), ("alive", 1.1, 1.4))]
        files.write_json(self.film.folder / "analysis.json", a)

    def divide(self, line, word):
        return casting.divide(self.film, dict(state=casting.state(self.film), line=line, word=word))

    def test_split_translate_speak_and_join(self):
        self.plan()
        self.record(1)
        first = files.read_json(self.film.plan)["lines"]
        self.page()
        self.divide(4, 2)
        rows, lines = self.film.analysis["segments"], plan.load_plan(self.film)["lines"]
        self.assertEqual([(r["id"], r["text"]) for r in rows[3:]], [(4, "She's not"), (5, "taking us alive!")])
        self.assertAlmostEqual(rows[3]["end"], rows[3]["start"] + .6, places=3)
        self.assertEqual((rows[3]["end_sample"], rows[4]["end_sample"]), (rows[4]["start_sample"], round(LINES[3][1] * 16000)))
        self.assertEqual([s["german"] for s in lines[3:]], ["", ""])
        self.assertFalse(list(self.film.folder.glob("plan-*.old.json")))
        self.save(who={5: "S02"})
        data = self.page()[0]
        self.assertEqual([(s["speaker"], s["split"]) for s in data["lines"][3:]], [("S01", True), ("S02", False)])
        self.plan(TEXTS + "\n5 | Lebend!")                                        # the old row for the whole line is still in the field
        self.assertEqual([s["german"] for s in plan.load_plan(self.film)["lines"][3:]], ["", "Lebend!"])
        self.plan("4 | Sie kriegt")
        self.assertIn("New: 4, only adjusted: 0, unchanged: 1", self.record(1))   # the sample of S01 contained the other person
        self.assertIn("5 of 5", export.export(self.film)[1])
        self.assertTrue(analysis.analyze(self.film, audio(self.film.project["media"]["samples"]), "English", self.transcriber, lambda *a: [])[1])
        self.assertEqual(len(self.film.analysis["segments"]), 5)                  # a new run keeps the split
        self.divide(4, None)
        self.assertEqual(plan.load_plan(self.film)["lines"], first)
        self.assertIn("unchanged: 4", self.record(1))

    def test_three_people(self):
        self.divide(4, 2)
        self.divide(5, 2)
        self.assertEqual([r["text"] for r in self.film.analysis["segments"][3:]], ["She's not", "taking us", "alive!"])
        self.divide(4, None)
        self.assertEqual([r["text"] for r in self.film.analysis["segments"][3:]], [LINES[3][3]])

    def test_wrong_requests(self):
        before = files.sha(self.film.folder / "analysis.json")
        for line, word in ((4, 0), (4, 5), (4, "1"), (4, True), (9, 1), (1, 1), (4, None)):
            with self.assertRaises(ValueError, msg=(line, word)):
                self.divide(line, word)
        with self.assertRaises(casting.Outdated):
            casting.divide(self.film, dict(state="old", line=4, word=2))
        self.assertEqual(files.sha(self.film.folder / "analysis.json"), before)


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
        places = ROOT / "workflows", ROOT.parents[1] / "user/default/workflows/Movie-Translator"
        path = next((p / "Movie_Translator.json" for p in places if (p / "Movie_Translator.json").is_file()), None)
        if path is None:
            self.skipTest("Movie_Translator.json is kept elsewhere")
        graph = json.loads(path.read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in graph["nodes"]}
        own = [n for n in graph["nodes"] if n["type"] in mt.NODE_CLASS_MAPPINGS]
        self.assertEqual(len(own), 8)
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
            if path.suffix in (".py", ".md", ".js", ".html", ".json", ".ps1", ".toml", ".txt") and path.name != "config.json" and ".git" not in path.parts and path != Path(__file__):
                text = path.read_text(encoding="utf-8-sig")
                for private in ("VoiceBridge", "VOICEBRIDGE", "Users\\", "D:\\AI", "D:/AI"):
                    self.assertNotIn(private, text, path)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
