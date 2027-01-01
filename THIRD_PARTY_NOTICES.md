# Third-party components

This repository contains only the nodes, the workflow, helper scripts and documentation. It ships no models and no third-party program code. It does contain forty short German recordings in `base_voices/de`. They are synthetic, made from written descriptions with [Qwen3-TTS VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign), Apache-2.0, and copy no real person. The components below are installed separately and keep their own terms.

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) · host application, GPL-3.0
- [ComfyUI-MelBandRoFormer](https://github.com/kijai/ComfyUI-MelBandRoFormer) · voice separation nodes. The repository contains no license file at the time of writing.
- [audio.cpp](https://github.com/0xShug0/audio.cpp) · runs the speech recognition, Apache-2.0
- [Transformers](https://github.com/huggingface/transformers) · runs Qwen3-ASR for word times and take checking, Apache-2.0
- [Confucius4-TTS](https://github.com/netease-youdao/Confucius4-TTS) · German speech, Apache-2.0
- [Ollama](https://github.com/ollama/ollama) · local language model service, MIT
- [FFmpeg](https://ffmpeg.org/legal.html) · decoding, tempo and export. Builds with `rubberband` are GPL.
- [OpenCV](https://github.com/opencv/opencv) · finds and compares faces, Apache-2.0
- NumPy, SciPy, SoundFile, soxr and PyTorch · see the licenses shipped with each package

[Model sources and terms](docs/MODELS.md) are listed separately. The license of this project does not relicense any model.
