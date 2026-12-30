"""JSON, hashes and mono audio."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import unicodedata
import uuid

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

RATE = 48000            # working rate of all German takes


def letters(text):
    """Text without case, spaces and punctuation, to compare what was said."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_mono(path, rate=RATE):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-3:
        raise ValueError(f"Empty, silent or invalid audio: {path}")
    if sr != rate:
        g = math.gcd(sr, rate)
        x = resample_poly(x, rate // g, sr // g).astype("float32")
    return x


@lru_cache(maxsize=1)
def _load(path, *_):
    x, _ = sf.read(path, dtype="float32")
    x.setflags(write=False)
    return x


def read_speech(path):
    """The 16 kHz speech of the whole film. It is needed for every line, so it stays in memory until the file changes."""
    info = Path(path).stat()
    return _load(str(path), info.st_mtime_ns, info.st_size)


def write_mono(path, x, rate=RATE):
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp.wav")
    sf.write(str(tmp), np.clip(x, -1, 32767 / 32768), rate, subtype="PCM_16")
    os.replace(tmp, path)
