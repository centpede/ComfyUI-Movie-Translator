"""Runs inside the separate Python 3.10 environment of Confucius4-TTS, not inside ComfyUI.

python confucius_worker.py <Confucius4-TTS folder> <jobs.json> [--device cuda]
Loads the model once and writes one WAV per job plus <jobs>.result.json.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path


def build(repo, device):
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import torch
    import confuciustts.cli.inference as inf
    full = inf.Wav2Vec2BertModel.from_pretrained

    def shortened(path, **kw):
        # Only hidden_states[17] is used. Layers 18 to 24 would just cost memory.
        model = full(path, low_cpu_mem_usage=True, **kw)
        model.encoder.layers = model.encoder.layers[:17]
        gc.collect()
        return model

    inf.Wav2Vec2BertModel.from_pretrained = shortened
    load = torch.load
    # Load weights without executable pickle code.
    torch.load = lambda *a, **k: load(*a, **{**k, "weights_only": True})
    try:
        return torch, inf.ConfuciusTTS(config_path="config/inference_config.yaml", device=device)
    finally:
        inf.Wav2Vec2BertModel.from_pretrained = full
        torch.load = load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("jobs", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.jobs = a.jobs.resolve()
    jobs = json.loads(a.jobs.read_text(encoding="utf-8"))
    start = time.perf_counter()
    torch, model = build(a.repo.resolve(), a.device)
    import soundfile as sf
    print(f"Model loaded in {time.perf_counter() - start:.1f} s on {a.device}", flush=True)
    done = {}
    pattern, extract = [None], model._extract_semantic
    # Pronunciation and mood come from here, the sound of the voice comes from two other places. So they can have different sources.
    model._extract_semantic = lambda wave: extract(model._load_prompt(pattern[0])[0] if pattern[0] else wave)
    result = a.jobs.with_suffix(".result.json")
    for i, job in enumerate(jobs, 1):
        t = time.perf_counter()
        try:
            pattern[0] = job.get("pattern")
            torch.manual_seed(job["seed"])
            audio = model.generate(job["text"], "de", job["reference"], raw=True)
            y = audio.squeeze().float().cpu().numpy()
            tmp = job["out"] + ".tmp.wav"
            sf.write(tmp, y, model.sample_rate, subtype="PCM_16")
            os.replace(tmp, job["out"])
            done[job["id"]] = dict(ok=True, seconds=len(y) / model.sample_rate, elapsed=round(time.perf_counter() - t, 2))
        except Exception as exc:
            traceback.print_exc()
            done[job["id"]] = dict(ok=False, error=f"{type(exc).__name__}: {exc}"[:500])
        print(f"{i}/{len(jobs)} {job['id']} {done[job['id']]}", flush=True)
        result.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
