"""Voice prints for speaker recognition. Runs inside the separate environment of Confucius4-TTS, on the processor.

python speaker_worker.py <Confucius4-TTS folder> <16 kHz mono wav> <jobs.json> <result.npy>
jobs.json holds [first sample, last sample] per line. The model is the one Confucius4-TTS uses itself.
"""
import json
import os
from pathlib import Path
import sys


def main():
    repo, wav, jobs, out = (Path(p).resolve() for p in sys.argv[1:5])
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from external.campplus import CAMPPlus
    from huggingface_hub import hf_hub_download
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))      # more threads only get in each other's way
    model = CAMPPlus(feat_dim=80, embedding_size=192)
    model.load_state_dict(torch.load(hf_hub_download("funasr/campplus", "campplus_cn_common.bin"), map_location="cpu", weights_only=True))
    model.eval()
    x, rate = sf.read(str(wav), dtype="float32")
    if rate != 16000 or x.ndim != 1:
        raise SystemExit("16 kHz mono sound is required")
    spans = json.loads(jobs.read_text(encoding="utf-8"))
    result = np.zeros((len(spans), 192), "float32")
    with torch.inference_mode():
        for i, (a, b) in enumerate(spans):
            fbank = torchaudio.compliance.kaldi.fbank(torch.from_numpy(x[a:b].copy())[None], num_mel_bins=80, dither=0, sample_frequency=16000)
            v = model((fbank - fbank.mean(0, keepdim=True))[None])[0].numpy()
            result[i] = v / max(1e-9, float(np.linalg.norm(v)))
    np.save(str(out), result)
    print(f"{len(spans)} voice prints", flush=True)


if __name__ == "__main__":
    main()
