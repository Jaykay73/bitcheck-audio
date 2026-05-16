import os
from pathlib import Path

APP_NAME = os.getenv("APP_NAME", "BitCheck Audio Verification API")
VERSION = os.getenv("VERSION", "1.0.0")

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / os.getenv("UPLOAD_DIR", "uploads")
OUTPUT_DIR = BASE_DIR / os.getenv("OUTPUT_DIR", "outputs")
MODEL_DIR = BASE_DIR / os.getenv("MODEL_DIR", "models")

AUDIO_MODEL_PATH = os.getenv(
    "AUDIO_MODEL_PATH",
    str(MODEL_DIR / "BitcheckDeepfake.joblib"),
)

MODEL_FALLBACK_PATHS = [
    str(MODEL_DIR / "BitcheckDeepfake.joblib"),
    str(MODEL_DIR / "BitcheckDeepFake"),
    str(MODEL_DIR / "BitcheckDeepFake.joblib"),
    str(MODEL_DIR / "BitcheckDeepfake"),
]

MAX_AUDIO_DURATION_SECONDS = int(os.getenv("MAX_AUDIO_DURATION_SECONDS", "30"))
MAX_AUDIO_SIZE_MB = int(os.getenv("MAX_AUDIO_SIZE_MB", "25"))
TARGET_SAMPLE_RATE = int(os.getenv("TARGET_SAMPLE_RATE", "22050"))
MONO_AUDIO = True
STRICT_DURATION_LIMIT = os.getenv("STRICT_DURATION_LIMIT", "false").lower() == "true"

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
    ".webm",
}

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
}

SUPPORTED_EXTENSIONS = SUPPORTED_AUDIO_EXTENSIONS | SUPPORTED_VIDEO_EXTENSIONS

MAX_UPLOAD_SIZE_BYTES = MAX_AUDIO_SIZE_MB * 1024 * 1024
