"""Movie Translator for ComfyUI: dub films into German with the original voices."""
from pathlib import Path

from .core import analysis as _analysis
from .core import config, export as _export, plan as _plan, review as _review, translation as _translation, voice as _voice
from .core.film import TESTED_SECONDS, Film, import_film

__version__ = "1.3.0"

PROJECT, ANALYSIS, PLAN = "MOVIE_TRANSLATOR_PROJECT", "MOVIE_TRANSLATOR_ANALYSIS", "MOVIE_TRANSLATOR_PLAN"


class _Node:
    CATEGORY = "Movie Translator"
    FUNCTION = "run"


class _Always(_Node):
    """Texts, decisions and takes live in the project folder, so these nodes must look at it on every run."""

    @classmethod
    def IS_CHANGED(cls, **_):
        return float("nan")


class MovieTranslatorImport(_Node):
    RETURN_TYPES = (PROJECT, "AUDIO", "STRING")
    RETURN_NAMES = ("project", "audio", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",)}}

    def run(self, video):
        import soundfile as sf
        import torch
        source = video.get_stream_source()
        if not isinstance(source, (str, Path)):
            raise ValueError("Connect a Load Video node. The film must be a file.")
        film = import_film(source)
        if abs(float(video.get_duration()) - film.seconds) > .5:
            raise ValueError("The video is trimmed in ComfyUI. Export the shorter clip as a file first.")
        note = ""
        if film.seconds > TESTED_SECONDS:
            note = (f"\nNote: clips over {TESTED_SECONDS // 60} minutes have not been tested yet. "
                    "The speech recognition may need more than 12 GB of graphics memory and become very slow.")
            print("[Movie Translator]" + note.replace("\n", " "), flush=True)
        x, rate = sf.read(str(film.audio), dtype="float32", always_2d=True)
        return str(film.folder), {"waveform": torch.from_numpy(x.T.copy()).unsqueeze(0), "sample_rate": rate}, \
            f"{film.project['source']['name']}, {film.seconds:.1f} s\nProject folder: {film.folder}{note}"


class MovieTranslatorAnalyze(_Node):
    RETURN_TYPES = (ANALYSIS, "STRING")
    RETURN_NAMES = ("analysis", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"project": (PROJECT,), "vocals": ("AUDIO",),
                             "film_language": ("STRING", {"default": "English", "tooltip": "Language spoken in the film, in English"})}}

    def run(self, project, vocals, film_language):
        _free()
        result, reused = _analysis.analyze(Film(project), vocals, film_language)
        if not result["segments"]:
            raise ValueError("No speech was found in this film")
        return project, _analysis.report(result, reused)


class MovieTranslatorTranslate(_Always):
    RETURN_TYPES = (PLAN, "STRING")
    RETURN_NAMES = ("plan", "report")

    @classmethod
    def INPUT_TYPES(cls):
        text = lambda tip: ("STRING", {"default": "", "multiline": True, "placeholder": tip})
        return {"required": {
            "analysis": (ANALYSIS,),
            "translate": ("BOOLEAN", {"default": True, "tooltip": "Off: use only texts from corrections"}),
            "ollama_model": ("STRING", {"default": "gemma4:12b"}),
            "style": text("style (optional), e.g. Quiet drama. The brothers use du."),
            "corrections": text("corrections (optional), one per row:\n5 | Dürfen wir uns vorstellen?"),
            "decisions": text("decisions (optional), one per row:\n4 T2\n2 original\n3 redo1"),
        }}

    def run(self, analysis, translate, ollama_model, style, corrections, decisions):
        film = Film(analysis)
        plan = _plan.load_plan(film)
        corrected = _plan.apply_corrections(plan, corrections)
        takes = _voice.load_takes(film)
        _plan.apply_decisions(plan, decisions, lambda line: _voice.numbered(film, line, takes))
        _plan.save_plan(film, plan)
        translated = 0
        if translate:
            _free()
            show = _progress("Translating line")

            def saved(done, total):
                _plan.save_plan(film, plan)     # a stopped run continues here
                show(done, total)
                _tick()

            _translation.forget_automatic_texts(plan, ollama_model.strip(), style)
            translated = _translation.translate(plan, ollama_model.strip(), config.settings()["ollama_url"], style,
                                                film.analysis["language"], progress=saved)
            _plan.save_plan(film, plan)
        return str(film.folder), _plan.report(plan, corrected, translated)


class MovieTranslatorSpeak(_Always):
    RETURN_TYPES = (PLAN, "STRING")
    RETURN_NAMES = ("plan", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plan": (PLAN,),
                             "takes_per_line": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "The best take is chosen automatically"}),
                             "start_seed": ("INT", {"default": 42, "min": 0, "max": 900})}}

    def run(self, plan, takes_per_line, start_seed):
        _free()
        return plan, _voice.record(Film(plan), takes_per_line, start_seed, tick=_tick, progress=_progress("Take"))


class MovieTranslatorReview(_Always):
    RETURN_TYPES = (PLAN, "STRING")
    RETURN_NAMES = ("plan", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plan": (PLAN,)}}

    def run(self, plan):
        return plan, _review.review(Film(plan))


class MovieTranslatorExport(_Always):
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plan": (PLAN,),
                             "approved_only": ("BOOLEAN", {"default": False, "tooltip": "On: use only takes approved in decisions"})}}

    def run(self, plan, approved_only):
        film = Film(plan)
        video, report = _export.export(film, approved_only)
        shown = [] if video is None else [dict(filename=video.name, subfolder=f"MovieTranslator/{film.folder.name}", type="output")]
        return {"ui": {"images": shown, "animated": (True,)}, "result": (str(video or ""), report)}


def _tick():
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except ImportError:
        return
    throw_exception_if_processing_interrupted()


def _progress(label):
    """Progress bar in the node, and a line in the console every tenth step."""
    state = dict(bar=None, total=None, shown=-1)

    def show(done, total):
        if state["total"] != total:
            try:
                from comfy.utils import ProgressBar
                state["bar"] = ProgressBar(total)
            except ImportError:
                state["bar"] = None
            state.update(total=total, shown=-1)
        if done != state["shown"]:
            if state["bar"]:
                state["bar"].update_absolute(done, total)
            if done // 10 > max(0, state["shown"]) // 10 or done == total:
                print(f"[Movie Translator] {label} {done} of {total}", flush=True)
            state["shown"] = done
    return show


def _free():
    """Make room on the graphics card for the external models."""
    try:
        from comfy import model_management
    except ImportError:
        return
    model_management.unload_all_models()
    model_management.soft_empty_cache()


_NAMES = {MovieTranslatorImport: "1 · Import Film", MovieTranslatorAnalyze: "2 · Recognize Speech and Speakers",
          MovieTranslatorTranslate: "3 · Translate", MovieTranslatorSpeak: "4 · Speak", MovieTranslatorReview: "5 · Review",
          MovieTranslatorExport: "6 · Export Video"}
NODE_CLASS_MAPPINGS = {k.__name__: k for k in _NAMES}
NODE_DISPLAY_NAME_MAPPINGS = {k.__name__: f"Movie Translator | {v}" for k, v in _NAMES.items()}
