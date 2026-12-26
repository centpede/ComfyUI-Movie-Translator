"""Listen to every take with a second model and compare what it hears with the German text."""
import difflib
import gc
import re
import unicodedata

import numpy as np
import soundfile as sf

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
    """Local Qwen3-ASR. The expected text is never shown to the model."""

    def __init__(self, model, device):
        self.path, self.gpu, self.model = model, device == "cuda", None

    def __enter__(self):
        import torch
        from qwen_asr import Qwen3ASRModel
        self.model = Qwen3ASRModel.from_pretrained(str(self.path), dtype=torch.bfloat16 if self.gpu else torch.float32,
            device_map="cuda:0" if self.gpu else "cpu", max_inference_batch_size=1, max_new_tokens=128, local_files_only=True)
        return self

    def __exit__(self, *_):
        self.model = None
        gc.collect()
        if self.gpu:
            import torch
            torch.cuda.empty_cache()

    def _hear(self, x, rate):
        import torch
        with torch.inference_mode():
            return self.model.transcribe(audio=(x, rate), language="German", context=None, return_time_stamps=False)[0].text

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
