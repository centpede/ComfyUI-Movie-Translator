"""Download only the files the voice model needs, into HF_HOME."""
from huggingface_hub import hf_hub_download, snapshot_download

for repo, name in (("netease-youdao/Confucius4-TTS", "t2s_model.safetensors"), ("netease-youdao/Confucius4-TTS", "s2a_model.pt"),
                   ("funasr/campplus", "campplus_cn_common.bin")):
    print(hf_hub_download(repo, name), flush=True)
print(snapshot_download("facebook/w2v-bert-2.0", allow_patterns=["*.json", "model.safetensors"]), flush=True)
print(snapshot_download("nvidia/bigvgan_v2_22khz_80band_256x", allow_patterns=["config.json", "bigvgan_generator.pt"]), flush=True)
