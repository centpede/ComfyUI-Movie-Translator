# Models

No weights are included. Paths are relative to ComfyUI unless you set others in `config.json`.

| Model | Role | Location | Source and declared license |
| --- | --- | --- | --- |
| `MelBandRoformer_fp16.safetensors` | Separates voice from music and noise | `models/diffusion_models/` | [Kijai/MelBandRoFormer_comfy](https://huggingface.co/Kijai/MelBandRoFormer_comfy) names no license. The [original model](https://huggingface.co/KimberleyJSN/melbandroformer) declares MIT. |
| MOSS-Transcribe-Diarize, BF16 GGUF | Text and speakers | `moss_model` | [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf), folder `MOSS-Transcribe-Diarize-GGUF` · Apache-2.0 |
| `Qwen3-ForcedAligner-0.6B` | Word times | `models/Qwen3-ASR/` | [Qwen](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) · Apache-2.0 |
| `Qwen3-ASR-0.6B` | Listens to the German takes | `models/Qwen3-ASR/` | [Qwen](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) · Apache-2.0 |
| `gemma4:12b` | Translation | Ollama | [Ollama](https://ollama.com/library/gemma4:12b) · Apache-2.0 |
| Confucius4-TTS | German speech with the original voice | `confucius_dir` | [netease-youdao/Confucius4-TTS](https://huggingface.co/netease-youdao/Confucius4-TTS) · Apache-2.0. The script also loads w2v-BERT 2.0, BigVGAN v2 and CAM++. |

Download a Qwen model as a complete folder:

```sh
hf download Qwen/Qwen3-ForcedAligner-0.6B --local-dir models/Qwen3-ASR/Qwen3-ForcedAligner-0.6B
hf download Qwen/Qwen3-ASR-0.6B --local-dir models/Qwen3-ASR/Qwen3-ASR-0.6B
```

License labels reflect the publishers' pages. Check the revision you download before you redistribute anything.

## Another translation model

Any Ollama model with structured output works in `ollama_model`. Small models follow the text too literally. In a test with four difficult lines, Gemma 4 wrote clearly more natural German than an 8B alternative.
