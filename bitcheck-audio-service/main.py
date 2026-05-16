import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import (
    APP_NAME,
    VERSION,
    UPLOAD_DIR,
    OUTPUT_DIR,
    MODEL_DIR,
    MAX_AUDIO_DURATION_SECONDS,
    TARGET_SAMPLE_RATE,
    LOG_LEVEL,
)
from app.routes.verify_audio import router as verify_audio_router

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title=APP_NAME,
    version=VERSION,
    description="BitCheck Audio Verification — detect AI-generated speech in uploaded audio files.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(verify_audio_router)


def _check_ffmpeg() -> bool:
    import shutil
    return shutil.which("ffmpeg") is not None


def _check_model() -> bool:
    from pathlib import Path
    from app.config import MODEL_FALLBACK_PATHS
    for path in MODEL_FALLBACK_PATHS:
        if Path(path).exists():
            return True
    return False


@app.get("/")
async def root():
    return {
        "service": "BitCheck Audio Verification API",
        "status": "running",
        "version": VERSION,
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "BitCheck Audio Verification API",
        "version": VERSION,
        "audio_model_found": _check_model(),
        "ffmpeg_available": _check_ffmpeg(),
        "max_audio_duration_seconds": MAX_AUDIO_DURATION_SECONDS,
        "target_sample_rate": TARGET_SAMPLE_RATE,
    }
