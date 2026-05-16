import logging
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import TARGET_SAMPLE_RATE, MAX_AUDIO_DURATION_SECONDS, OUTPUT_DIR

logger = logging.getLogger(__name__)


@dataclass
class AudioPreprocessResult:
    checked: bool = True
    status: str = ""
    target_sample_rate: int = TARGET_SAMPLE_RATE
    mono: bool = True
    duration_used_seconds: float = 0.0
    normalized_audio_path: str = ""
    rms_energy: float = 0.0
    warnings: list = field(default_factory=list)
    error: str = ""


def preprocess_audio(
    filepath: str,
    max_duration: float = MAX_AUDIO_DURATION_SECONDS,
    target_sr: int = TARGET_SAMPLE_RATE,
    is_video: bool = False,
    output_dir: Optional[Path] = None,
) -> AudioPreprocessResult:
    """Normalize audio to mono WAV at target sample rate, truncated to max duration."""
    warnings: list = []
    out_dir = output_dir or OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Resolve input path for video files via ffmpeg ---
    load_path = filepath

    if is_video:
        extracted = _extract_audio_with_ffmpeg(filepath, out_dir)
        if extracted is None:
            return AudioPreprocessResult(
                checked=True,
                status="failed",
                error="Could not extract audio from video file.",
                warnings=["ffmpeg audio extraction failed."],
            )
        load_path = extracted
        warnings.append("Audio extracted from video container.")

    # --- Load with librosa ---
    try:
        import librosa
        y, sr = librosa.load(
            load_path,
            sr=target_sr,
            mono=True,
            duration=max_duration,
        )
    except Exception:
        # Fallback: try converting to WAV with ffmpeg first, then load
        converted = _convert_to_wav_ffmpeg(filepath, out_dir)
        if converted is None:
            return AudioPreprocessResult(
                checked=True,
                status="failed",
                error="Could not load or convert audio file.",
                warnings=["librosa load failed and ffmpeg conversion also failed."],
            )
        try:
            import librosa
            y, sr = librosa.load(
                converted,
                sr=target_sr,
                mono=True,
                duration=max_duration,
            )
            warnings.append("Audio required ffmpeg conversion before loading.")
        except Exception:
            return AudioPreprocessResult(
                checked=True,
                status="failed",
                error="Could not load audio even after conversion.",
                warnings=["All loading methods failed."],
            )

    duration_used = len(y) / sr if sr > 0 else 0.0

    if duration_used < 0.05:
        warnings.append("Audio is extremely short after preprocessing.")

    # --- Compute RMS energy ---
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) > 0 else 0.0

    if rms < 1e-6:
        warnings.append("Audio appears to be silent or nearly silent after preprocessing.")

    # --- Save normalized WAV ---
    output_name = f"{uuid.uuid4().hex}_normalized.wav"
    output_path = out_dir / output_name

    try:
        import soundfile as sf
        sf.write(str(output_path), y, target_sr, subtype="PCM_16")
    except Exception:
        return AudioPreprocessResult(
            checked=True,
            status="failed",
            error="Could not write normalized WAV file.",
            warnings=warnings + ["WAV write failed."],
        )

    logger.info(
        "Preprocessed: path=%s duration=%.2fs sr=%d rms=%.6f",
        output_name, duration_used, target_sr, rms,
    )

    return AudioPreprocessResult(
        checked=True,
        status="normalized",
        target_sample_rate=target_sr,
        mono=True,
        duration_used_seconds=round(duration_used, 4),
        normalized_audio_path=str(output_path),
        rms_energy=round(rms, 6),
        warnings=warnings,
    )


def _extract_audio_with_ffmpeg(filepath: str, out_dir: Path) -> Optional[str]:
    """Extract audio track from video using ffmpeg. Returns path or None."""
    import shutil
    if not shutil.which("ffmpeg"):
        logger.warning("ffmpeg not available for video audio extraction")
        return None
    output_name = f"{uuid.uuid4().hex}_extracted.wav"
    output_path = out_dir / output_name
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", filepath,
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                str(output_path),
            ],
            capture_output=True,
            timeout=60,
            check=True,
        )
        if output_path.exists() and output_path.stat().st_size > 44:
            return str(output_path)
        return None
    except Exception as e:
        logger.warning("ffmpeg audio extraction failed: %s", e)
        return None


def _convert_to_wav_ffmpeg(filepath: str, out_dir: Path) -> Optional[str]:
    """Convert any audio file to WAV using ffmpeg. Returns path or None."""
    import shutil
    if not shutil.which("ffmpeg"):
        return None
    output_name = f"{uuid.uuid4().hex}_converted.wav"
    output_path = out_dir / output_name
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", filepath,
                "-acodec", "pcm_s16le",
                str(output_path),
            ],
            capture_output=True,
            timeout=60,
            check=True,
        )
        if output_path.exists() and output_path.stat().st_size > 44:
            return str(output_path)
        return None
    except Exception as e:
        logger.warning("ffmpeg conversion failed: %s", e)
        return None
