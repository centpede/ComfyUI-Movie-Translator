# Installation

You need a working ComfyUI with an NVIDIA card, [FFmpeg](https://ffmpeg.org/download.html) with the `rubberband` filter, and [Ollama](https://ollama.com/download). Plan for about 25 GB of downloads.

## 1. The nodes

From the ComfyUI folder:

```sh
cd custom_nodes
git clone https://github.com/centpede/ComfyUI-Movie-Translator.git
git clone https://github.com/kijai/ComfyUI-MelBandRoFormer.git
```

Then install the Python packages with the **same Python that starts ComfyUI**:

```sh
python -m pip install -r ComfyUI-Movie-Translator/requirements.txt
python -m pip install -r ComfyUI-MelBandRoFormer/requirements.txt
```

`qwen-asr` brings its own version of `transformers`. If other extensions depend on a different version, use a separate ComfyUI environment.

## 2. Speech recognition

1. Download [audio.cpp](https://github.com/0xShug0/audio.cpp/releases) and unpack it.
2. Download the three models from [Models](MODELS.md): MOSS-Transcribe-Diarize, Qwen3-ForcedAligner and Qwen3-ASR.
3. Put the voice separation model into `models/diffusion_models/`.

## 3. The German voice

Confucius4-TTS runs in its own Python 3.10 environment, so it cannot disturb ComfyUI. The script downloads about 11 GB and is safe to repeat:

```powershell
powershell -ExecutionPolicy Bypass -File ComfyUI-Movie-Translator\scripts\Install-Confucius4.ps1 -Target C:\Tools\Confucius4-TTS
```

## 4. The translation model

```sh
ollama pull gemma4:12b
```

## 5. The paths

Copy `config.example.json` to `config.json` in the same folder and enter your paths. Write them with `/`. Entries left empty use these defaults:

| Entry | Default |
| --- | --- |
| `ffmpeg`, `ffprobe`, `audiocpp_cli` | found through PATH |
| `moss_model` | `models/MOSS/moss-transcribe-diarize-bf16.gguf` |
| `aligner_model` | `models/Qwen3-ASR/Qwen3-ForcedAligner-0.6B` |
| `checker_model` | `models/Qwen3-ASR/Qwen3-ASR-0.6B` |
| `confucius_dir` | `tools/Confucius4-TTS` in the ComfyUI folder |
| `ollama_url` | `http://127.0.0.1:11434` |

## 6. Start

If you start with `--disable-all-custom-nodes`, add `ComfyUI-Movie-Translator` and `ComfyUI-MelBandRoFormer` to `--whitelist-custom-nodes`. Restart ComfyUI, refresh the browser and open `workflows/Movie_Translator.json`.

To uninstall, remove the two node folders, the Confucius4-TTS folder and the models you no longer need. Finished films stay in `output/MovieTranslator`.
