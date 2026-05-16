import logging
from dataclasses import dataclass, field
from typing import Optional

from app.config import MAX_AUDIO_DURATION_SECONDS
from app.utils.audio_utils import (
    run_ffprobe,
    get_audio_info_librosa,
    extract_metadata_from_ffprobe,
    scan_metadata_for_ai_markers,
    compute_metadata_risk_score,
)

logger = logging.getLogger(__name__)


@dataclass
class AudioMetadataResult:
    checked: bool = True
    duration_seconds: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    codec: str = ""
    bitrate: int = 0
    format: str = ""
    audio_stream_found: bool = False
    creation_time: str = ""
    encoder: str = ""
    is_video: bool = False
    metadata_risk_score: float = 0.0
    flags: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    error: str = ""
    # Duration after applying policy
    effective_duration_seconds: float = 0.0


def analyze_audio_metadata(
    filepath: str,
    is_video: bool = False,
    max_duration: float = MAX_AUDIO_DURATION_SECONDS,
    strict_duration: bool = False,
) -> AudioMetadataResult:
    """Extract audio metadata and apply duration policy."""
    warnings: list = []
    flags: list = []

    # --- Try ffprobe first, fall back to librosa ---
    ffprobe_data = run_ffprobe(filepath)

    if ffprobe_data:
        info = extract_metadata_from_ffprobe(ffprobe_data, is_video=is_video)
        info["_source"] = "ffprobe"
        metadata_complete = True
    else:
        librosa_info = get_audio_info_librosa(filepath)
        if librosa_info:
            info = {
                "duration_seconds": librosa_info["duration_seconds"],
                "sample_rate": librosa_info["sample_rate"],
                "channels": librosa_info["channels"],
                "codec": "unknown",
                "bitrate": 0,
                "format": "unknown",
                "audio_stream_found": True,
                "creation_time": "",
                "encoder": "",
                "is_video": is_video,
            }
            info["_source"] = "librosa"
            metadata_complete = False
        else:
            return AudioMetadataResult(
                checked=True,
                audio_stream_found=False,
                error="Could not read audio metadata. File may be corrupt or unsupported.",
                warnings=["Unable to extract audio metadata with ffprobe or librosa."],
            )

    # --- AI tool marker scan ---
    tags = {}
    if ffprobe_data:
        tags = ffprobe_data.get("format", {}).get("tags", {})
    ai_markers = scan_metadata_for_ai_markers(tags)
    for marker in ai_markers:
        flags.append(f"AI tool marker in metadata: {marker}")

    # --- Duration policy ---
    duration = info.get("duration_seconds", 0.0)

    if duration <= 0:
        warnings.append("Could not determine audio duration. File may be invalid or very short.")
        effective_duration = 0.0
    elif duration > max_duration:
        if strict_duration:
            return AudioMetadataResult(
                checked=True,
                duration_seconds=duration,
                effective_duration_seconds=duration,
                sample_rate=info.get("sample_rate", 0),
                channels=info.get("channels", 0),
                codec=info.get("codec", ""),
                bitrate=info.get("bitrate", 0),
                format=info.get("format", ""),
                audio_stream_found=info.get("audio_stream_found", False),
                creation_time=info.get("creation_time", ""),
                encoder=info.get("encoder", ""),
                is_video=info.get("is_video", is_video),
                error="audio_too_long",
                warnings=[f"Audio duration {duration:.1f}s exceeds max {max_duration}s with strict limit."],
            )
        else:
            warnings.append(
                f"Audio duration {duration:.1f}s exceeds max {max_duration}s. "
                f"Only the first {max_duration}s will be analyzed."
            )
            effective_duration = max_duration
    else:
        effective_duration = duration

    if duration > 0 and duration < 1.0:
        warnings.append(f"Audio is very short ({duration:.2f}s). Verification may be less reliable.")

    # --- Risk score ---
    risk_score = compute_metadata_risk_score(
        metadata_complete=metadata_complete,
        ai_markers_found=len(ai_markers),
        bitrate=info.get("bitrate", 0),
        codec=info.get("codec", ""),
        is_video=info.get("is_video", is_video),
    )

    if not info.get("audio_stream_found", False):
        warnings.append("No audio stream found in file.")

    return AudioMetadataResult(
        checked=True,
        duration_seconds=round(duration, 4),
        effective_duration_seconds=round(effective_duration, 4),
        sample_rate=info.get("sample_rate", 0),
        channels=info.get("channels", 0),
        codec=info.get("codec", ""),
        bitrate=info.get("bitrate", 0),
        format=info.get("format", ""),
        audio_stream_found=info.get("audio_stream_found", False),
        creation_time=info.get("creation_time", ""),
        encoder=info.get("encoder", ""),
        is_video=info.get("is_video", is_video),
        metadata_risk_score=round(risk_score, 4),
        flags=flags,
        warnings=warnings,
    )
