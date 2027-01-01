"""Listen to every take with a second model and compare what it hears with the German text."""
import difflib
import gc
import re
import unicodedata

import numpy as np
import soundfile as sf
import soxr

from . import config
from .film import SPEECH_RATE
from .numbers import comparable

TAILS = (.9, 1.2)        # seconds at the end that are heard separately, because ASR likes to guess cut-off last words


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", comparable(text)).casefold())


def same_words(expected, heard):
    """Exact letters. The recognizer may split one expected word into several."""
    a, b = words(expected), words(heard)
    if not a or not b:
        return False
    k = 0
    for word in a:
        current = ""
        while k < len(b) and len(current) < len(word):
            current += b[k]
            k += 1
        if current != word:
            return False
    return k == len(b)


def same_last_word(expected, heard):
    a, b = words(expected), words(heard)
    if not a or not b:
        return False
    current = ""
    for token in reversed(b):
        current = token + current
        if len(current) >= len(a[-1]):
            break
    return current == a[-1]


def fold(text):
    """Treat spellings that sound alike as equal."""
    t = re.sub(r"[^a-zäöü]", "", comparable(text).lower().replace("ß", "ss"))
    for a, b in (("ph", "f"), ("ck", "k"), ("ch", "x"), ("c", "k"), ("ie", "i"), ("th", "t"), ("dt", "t"), ("y", "i"), ("v", "f"), ("z", "s")):
        t = t.replace(a, b)
    return re.sub(r"(.)\1", r"\1", t)


def similar(expected, heard):
    """The limit of .90 was calibrated on 53 real takes. Numbers must match exactly."""
    digits = [{re.sub(r"[.,]", "", n) for n in re.findall(r"\d+(?:[.,]\d{3})*", t)} for t in (expected, heard)]
    if all(digits) and digits[0] != digits[1]:
        return False
    return difflib.SequenceMatcher(None, fold(expected), fold(heard), autojunk=False).ratio() >= .90


def judge(expected, heard, tails, seconds):
    """ok, similar, mismatch, ending_unclear or ending_unchecked"""
    if not same_words(expected, heard) and fold(expected) != fold(heard):
        return "similar" if similar(expected, heard) else "mismatch"
    if not tails:
        return "ok" if seconds < 1.05 else "ending_unchecked"
    return "ok" if any(same_last_word(expected, t) for t in tails) else "ending_unclear"


class Checker:
    """Local Qwen3-ASR, loaded with transformers. The expected text is never shown to the model."""

    def __init__(self, model, device):
        self.path, self.gpu, self.model, self.processor = model, device == "cuda", None, None

    def __enter__(self):
        import torch
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
        config.native_model("checker_model", self.path)
        self.processor = AutoProcessor.from_pretrained(str(self.path), local_files_only=True)
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(str(self.path), dtype=torch.bfloat16 if self.gpu else torch.float32,
            local_files_only=True).to("cuda:0" if self.gpu else "cpu").eval()
        return self

    def __exit__(self, *_):
        self.model = self.processor = None
        gc.collect()
        if self.gpu:
            import torch
            torch.cuda.empty_cache()

    def _request(self, x, rate, language=None):
        if rate != SPEECH_RATE:
            # The judging limits were calibrated with this resampler. Another one changes what is heard in unclear takes.
            x = soxr.resample(x, rate, SPEECH_RATE, quality="HQ")
        x = (x / max(1., float(np.abs(x).max(initial=0.)))).astype(np.float32)
        return self.processor.apply_transcription_request(audio=x, **(dict(language=language) if language else {})).to(self.model.device, self.model.dtype)

    def _hear(self, x, rate):
        import torch
        inputs = self._request(x, rate, "German")
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        return self.processor.batch_decode(tokens[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def german(self, path):
        """How German a take sounds: log odds of German against the next best language the model would name. An accent makes it negative."""
        import torch
        x, rate = sf.read(str(path), dtype="float32")
        inputs = self._request(x, rate)
        # The model starts its answer with "language German". The first word is given, the second one is what it thinks.
        start, name = (self.processor.tokenizer(t, add_special_tokens=False)["input_ids"] for t in ("language", "language German"))
        more = torch.tensor([start], device=self.model.device)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], more], 1)
        if "attention_mask" in inputs:
            inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(more, dtype=inputs["attention_mask"].dtype)], 1)
        with torch.inference_mode():
            odds = self.model(**inputs).logits[0, -1].float().cpu().numpy().copy()
        german = float(odds[name[len(start)]])
        odds[name[len(start)]] = -np.inf
        return round(german - float(odds.max()), 1)

    def __call__(self, path, expected):
        """What was heard, and what was heard in the last moments alone."""
        x, rate = sf.read(str(path), dtype="float32")
        heard, tails = self._hear(x, rate), []
        if same_words(expected, heard) or fold(expected) == fold(heard):
            for seconds in TAILS:
                start = len(x) - round(seconds * rate)
                if start >= round(.1 * rate) and np.any(x[start:]):
                    tails.append(self._hear(x[start:].copy(), rate))
        return heard, tails
