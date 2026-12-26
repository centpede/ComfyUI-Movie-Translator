"""Paths of external tools and models. Defaults can be overridden in config.json next to __init__.py."""
import json
from pathlib import Path
import shutil

PACKAGE = Path(__file__).resolve().parents[1]
COMFY = PACKAGE.parents[1]
MODELS = COMFY / "models"
KEYS = ("ffmpeg", "ffprobe", "audiocpp_cli", "moss_model", "aligner_model", "checker_model", "confucius_dir",
        "ollama_url", "device")


def output_root():
    try:
        import folder_paths
        base = Path(folder_paths.get_output_directory())
    except ImportError:
        base = COMFY / "output"
    return base / "MovieTranslator"


def settings():
    values = dict(
        ffmpeg=shutil.which("ffmpeg") or "ffmpeg",
        ffprobe=shutil.which("ffprobe") or "ffprobe",
        audiocpp_cli=shutil.which("audiocpp_cli") or str(COMFY / "tools/audio_cpp/audiocpp_cli.exe"),
        moss_model=str(MODELS / "MOSS/moss-transcribe-diarize-bf16.gguf"),
        aligner_model=str(MODELS / "Qwen3-ASR/Qwen3-ForcedAligner-0.6B"),
        checker_model=str(MODELS / "Qwen3-ASR/Qwen3-ASR-0.6B"),
        confucius_dir=str(COMFY / "tools/Confucius4-TTS"),
        ollama_url="http://127.0.0.1:11434",
        device="cuda",
    )
    path = PACKAGE / "config.json"
    if path.exists():
        try:
            own = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"config.json is not valid JSON ({exc}). Write Windows paths with / or \\\\.") from exc
        unknown = set(own) - set(KEYS)
        if unknown:
            raise ValueError(f"Unknown entries in config.json: {', '.join(sorted(unknown))}")
        values.update({k: v for k, v in own.items() if v})
    return values


def tool(name):
    """An existing file or folder from the settings, or a clear message about what is missing."""
    path = Path(settings()[name])
    if not path.is_absolute() or not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}. Set it in {PACKAGE / 'config.json'}, see docs/INSTALLATION.md")
    return path
