import json
import logging
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import SUPPORTED_VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)

KNOWN_AI_TOOL_KEYWORDS = [
    "elevenlabs",
    "eleven labs",
    "play.ht",
    "murf",
    "descript",
    "resemble",
    "voice.ai",
    "synthesia",
    "heygen",
    "deepfake",
    "ai voice",
    "tts",
    "text-to-speech",
    "openai",
    "eleven",
]


def has_ffprobe() -> bool:
    import shutil
    return shutil.which("ffprobe") is not None


def run_ffprobe(filepath: str) -> Optional[dict]:
    """Run ffprobe and return parsed metadata dict, or None on failure."""
    if not has_ffprobe():
        return None
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                filepath,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.warning("ffprobe returned nonzero for %s: %s", filepath, result.stderr.strip())
            return None
        return json.loads(result.stdout)
    except Exception as e:
        logger.warning("ffprobe failed for %s: %s", filepath, e)
        return None


def get_audio_info_librosa(filepath: str) -> Optional[dict]:
    """Fallback: extract basic audio info via librosa / soundfile."""
    try:
        import soundfile as sf
        info = sf.info(filepath)
        return {
            "duration_seconds": info.duration,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "audio_stream_found": True,
        }
    except Exception:
        pass
    try:
        import librosa
        y, sr = librosa.load(filepath, sr=None, mono=False)
        duration = librosa.get_duration(y=y, sr=sr)
        channels = 1 if y.ndim == 1 else y.shape[0]
        return {
            "duration_seconds": duration,
            "sample_rate": sr,
            "channels": channels,
            "audio_stream_found": True,
        }
    except Exception as e:
        logger.warning("librosa fallback failed for %s: %s", filepath, e)
        return None


def extract_metadata_from_ffprobe(data: dict, is_video: bool = False) -> dict:
    """Extract relevant audio metadata fields from raw ffprobe output."""
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio_stream_found = len(audio_streams) > 0

    if audio_stream_found:
        audio = audio_streams[0]
        codec = audio.get("codec_name", "unknown")
        sample_rate = int(audio.get("sample_rate", 0) or 0)
        channels = int(audio.get("channels", 0) or 0)
        stream_bitrate = int(audio.get("bit_rate", 0) or 0)
    else:
        codec = "none"
        sample_rate = 0
        channels = 0
        stream_bitrate = 0

    # Bitrate: prefer format-level, fall back to stream
    bitrate = int(fmt.get("bit_rate", 0) or 0)
    if bitrate == 0:
        bitrate = stream_bitrate

    duration = float(fmt.get("duration", 0) or 0)
    if duration == 0 and audio_stream_found and audio_streams:
        dur_tag = audio_streams[0].get("duration")
        if dur_tag:
            duration = float(dur_tag)

    format_name = fmt.get("format_name", "unknown")

    tags = fmt.get("tags", {})
    creation_time = tags.get("creation_time", "")
    encoder = tags.get("encoder", "") or tags.get("encoded_by", "") or tags.get("software", "")

    return {
        "duration_seconds": duration,
        "sample_rate": sample_rate,
        "channels": channels,
        "codec": codec,
        "bitrate": bitrate,
        "format": format_name,
        "audio_stream_found": audio_stream_found,
        "creation_time": creation_time,
        "encoder": encoder,
        "is_video": is_video or _has_video_stream(streams),
    }


def _has_video_stream(streams: list) -> bool:
    return any(s.get("codec_type") == "video" for s in streams)


def scan_metadata_for_ai_markers(tags: dict) -> list:
    """Scan metadata tags for known AI tool keywords. Returns list of found markers."""
    found = []
    if not tags:
        return found
    combined = " ".join(str(v).lower() for v in tags.values())
    for keyword in KNOWN_AI_TOOL_KEYWORDS:
        if keyword.lower() in combined:
            found.append(keyword)
    return found


def compute_metadata_risk_score(
    metadata_complete: bool,
    ai_markers_found: int,
    bitrate: int,
    codec: str,
    is_video: bool,
) -> float:
    """Compute a metadata-based risk score (0.0 to 1.0)."""
    score = 0.0

    if ai_markers_found > 0:
        score += 0.3 * min(ai_markers_found, 3)

    if not metadata_complete:
        score += 0.05

    # Very low bitrate for audio might indicate synthetic origin
    if not is_video and bitrate > 0 and bitrate < 16000:
        score += 0.1

    # Suspicious codec patterns
    if codec in ("none", "unknown"):
        score += 0.05

    return min(score, 1.0)
