"""Load both Qwen models once with the Python that starts ComfyUI, on the graphics card if there is one."""
import importlib
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))


def main():
    import numpy as np
    import rotary_embedding_torch  # noqa: F401  needed by ComfyUI-MelBandRoFormer
    import soundfile as sf
    import tempfile
    import torch
    import torchaudio
    import transformers
    core = {name: importlib.import_module(f"core.{name}") for name in ("analysis", "checker", "config", "faces", "speakers")}
    device = core["config"].settings()["device"]
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, torchaudio {torchaudio.__version__}, "
          f"transformers {transformers.__version__}, device {device}")
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("This Python has no access to the graphics card")
    rate = core["analysis"].SPEECH_RATE
    noise = (np.random.default_rng(1).standard_normal(2 * rate) * .01).astype("float32")
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "check.wav"
        sf.write(str(wav), noise, rate)
        row = dict(id=1, start=0., end=2., start_sample=0, end_sample=2 * rate, text="Hello there", words=[])
        problems = core["analysis"].align(wav, [row], core["config"].tool("aligner_model"), "English", device)
        # Noise has no words, so only errors of the program matter here
        bad = [p for p in problems if "do not match" not in p]
        if bad:
            raise SystemExit("\n".join(bad))
        print("Word times: ok")
        with core["checker"].Checker(core["config"].tool("checker_model"), device) as check:
            check(wav, "Hallo")
        print("Take checking: ok")
        core["speakers"].voices(wav, [row], Path(folder) / "speakers.log")
        print("Speaker recognition: ok")
        core["faces"].Finder()(np.zeros((360, 640, 3), "uint8"))
        print("Pictures of the people: ok")


if __name__ == "__main__":
    main()
