import os
from pathlib import Path
import tempfile
import threading


_MODEL = None
_MODEL_CONFIG = None
_MODEL_LOCK = threading.Lock()
_LANGUAGES = {
    "en-IN": "en",
    "hi-IN": "hi",
    "ta-IN": "ta",
    "te-IN": "te",
    "kn-IN": "kn",
    "bn-IN": "bn",
}
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".webm", ".flac"}


def whisper_configuration():
    enabled = os.getenv("AI_ENABLE_WHISPER", "").strip().lower() in {"1", "true", "yes", "on"}
    model = os.getenv("WHISPER_MODEL", "small").strip()
    try:
        import importlib.util
        installed = importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        installed = False
    return {
        "enabled": enabled,
        "installed": installed,
        "model": model,
        "available": enabled and installed and bool(model),
        "status": "configured" if enabled and installed and model else (
            "package_missing" if enabled and not installed else
            "disabled" if not enabled else "model_missing"
        ),
    }


def transcribe_audio(audio_bytes, extension, locale):
    global _MODEL, _MODEL_CONFIG
    configuration = whisper_configuration()
    if not configuration["available"]:
        if not configuration["enabled"]:
            raise RuntimeError("Local Whisper is disabled. Set AI_ENABLE_WHISPER=true to enable it.")
        if not configuration["installed"]:
            raise RuntimeError("Faster Whisper is not installed. Install it from requirements-models.txt.")
        raise RuntimeError("Set a non-empty WHISPER_MODEL.")
    if extension.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError("Use a WAV, MP3, M4A, OGG, WebM, or FLAC audio file.")
    if not audio_bytes:
        raise ValueError("The uploaded audio file is empty.")

    model_config = (
        configuration["model"],
        os.getenv("WHISPER_DEVICE", "cpu"),
        os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
    )
    with _MODEL_LOCK:
        if _MODEL is None or _MODEL_CONFIG != model_config:
            try:
                from faster_whisper import WhisperModel
            except ImportError as error:
                raise RuntimeError("Faster Whisper is not installed. Install it from requirements-models.txt.") from error
            _MODEL = WhisperModel(
                model_config[0],
                device=model_config[1],
                compute_type=model_config[2],
            )
            _MODEL_CONFIG = model_config
        model = _MODEL

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=extension.lower(), delete=False) as audio_file:
            temporary_path = Path(audio_file.name)
            audio_file.write(audio_bytes)
        segments, info = model.transcribe(
            str(temporary_path),
            language=_LANGUAGES.get(locale),
            beam_size=5,
            vad_filter=True,
        )
        transcript = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
        return {
            "transcript": transcript,
            "model": configuration["model"],
            "language": info.language,
            "language_probability": round(float(info.language_probability), 4),
        }
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
