import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

# Silence threshold: frames with RMS below this are considered silent
SILENCE_RMS_THRESHOLD = 0.005
# Clipping threshold: samples at or above this fraction of max are clipped
CLIPPING_THRESHOLD = 0.99
# Frame length for silence/energy analysis in samples (100ms at 22050 Hz)
FRAME_LENGTH = 2205


@dataclass
class AudioQualityResult:
    checked: bool = True
    rms_energy: float = 0.0
    peak_amplitude: float = 0.0
    silence_ratio: float = 0.0
    clipping_ratio: float = 0.0
    zero_energy_ratio: float = 0.0
    duration_seconds: float = 0.0
    snr_proxy: float = 0.0
    quality_risk_score: float = 0.0
    flags: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def analyze_audio_quality(
    y: np.ndarray,
    sr: int,
    silence_threshold: float = SILENCE_RMS_THRESHOLD,
    clipping_threshold: float = CLIPPING_THRESHOLD,
    frame_length: int = FRAME_LENGTH,
) -> AudioQualityResult:
    """Compute audio quality signals from a normalized waveform."""
    warnings: list = []
    flags: list = []

    if len(y) == 0:
        return AudioQualityResult(
            checked=True,
            warnings=["Audio signal is empty."],
            flags=["empty_signal"],
            quality_risk_score=1.0,
        )

    y = y.astype(np.float64)
    duration = len(y) / sr if sr > 0 else 0.0

    # --- RMS energy ---
    rms = float(np.sqrt(np.mean(y ** 2)))

    # --- Peak amplitude ---
    peak = float(np.max(np.abs(y)))

    # --- Frame-based analysis ---
    num_frames = max(1, len(y) // frame_length)
    pad_len = num_frames * frame_length
    if pad_len > len(y):
        y_padded = np.pad(y, (0, pad_len - len(y)), mode="constant")
    else:
        y_padded = y[:pad_len]
    frames = y_padded.reshape(num_frames, frame_length)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))

    # Silence ratio: frames with RMS below threshold
    silent_frames = np.sum(frame_rms < silence_threshold)
    silence_ratio = float(silent_frames / num_frames)

    # Zero energy ratio: frames with exactly zero energy
    zero_frames = np.sum(frame_rms == 0.0)
    zero_energy_ratio = float(zero_frames / num_frames)

    # --- Clipping ratio ---
    # Detect clipping against absolute amplitude near 1.0 (the max for normalized floats)
    clipped_samples = np.sum(np.abs(y) >= clipping_threshold)
    clipping_ratio = float(clipped_samples / len(y))

    # --- SNR proxy ---
    snr = _estimate_snr_proxy(frame_rms)

    # --- Risk score ---
    risk, risk_flags = _compute_quality_risk(
        silence_ratio=silence_ratio,
        clipping_ratio=clipping_ratio,
        duration=duration,
        rms_energy=rms,
        snr_proxy=snr,
    )
    flags.extend(risk_flags)

    # --- Warnings ---
    if silence_ratio > 0.8:
        warnings.append("Audio is mostly silent. Verification may be unreliable.")
    elif silence_ratio > 0.5:
        warnings.append("Audio contains significant silence.")

    if clipping_ratio > 0.05:
        warnings.append(f"Audio has significant clipping ({clipping_ratio:.1%} of samples).")
    elif clipping_ratio > 0.01:
        warnings.append(f"Audio has mild clipping ({clipping_ratio:.1%} of samples).")

    if duration < 0.5:
        warnings.append("Audio duration is extremely short for reliable verification.")
    elif duration < 1.0:
        warnings.append("Audio duration is short. Verification may be less reliable.")

    if snr < 0.2:
        warnings.append("Very low estimated signal-to-noise ratio.")

    logger.info(
        "Quality: dur=%.2fs rms=%.4f pk=%.3f sil=%.2f clip=%.3f snr=%.2f risk=%.2f",
        duration, rms, peak, silence_ratio, clipping_ratio, snr, risk,
    )

    return AudioQualityResult(
        checked=True,
        rms_energy=round(rms, 6),
        peak_amplitude=round(peak, 6),
        silence_ratio=round(silence_ratio, 4),
        clipping_ratio=round(clipping_ratio, 4),
        zero_energy_ratio=round(zero_energy_ratio, 4),
        duration_seconds=round(duration, 4),
        snr_proxy=round(snr, 4),
        quality_risk_score=round(risk, 4),
        flags=flags,
        warnings=warnings,
    )


def _estimate_snr_proxy(frame_rms: np.ndarray) -> float:
    """Estimate a proxy SNR from frame energy distribution."""
    if len(frame_rms) < 4:
        return 1.0
    sorted_rms = np.sort(frame_rms)
    noise_cut = max(1, int(len(sorted_rms) * 0.1))
    signal_cut = max(1, int(len(sorted_rms) * 0.1))

    noise_floor = np.mean(sorted_rms[:noise_cut])
    signal_level = np.mean(sorted_rms[-signal_cut:])

    if signal_level < 1e-10:
        return 0.0
    snr = (signal_level - noise_floor) / signal_level
    return float(max(0.0, min(1.0, snr)))


def _compute_quality_risk(
    silence_ratio: float,
    clipping_ratio: float,
    duration: float,
    rms_energy: float,
    snr_proxy: float,
) -> tuple:
    """Compute a quality risk score and associated flags."""
    score = 0.0
    flags: list = []

    if silence_ratio > 0.8:
        score += 0.5
        flags.append("mostly_silent")
    elif silence_ratio > 0.5:
        score += 0.3
        flags.append("high_silence")
    elif silence_ratio > 0.3:
        score += 0.15

    if clipping_ratio > 0.05:
        score += 0.25
        flags.append("severe_clipping")
    elif clipping_ratio > 0.01:
        score += 0.1
        flags.append("clipping_detected")

    if duration < 0.5:
        score += 0.3
        flags.append("extremely_short")
    elif duration < 1.0:
        score += 0.15
        flags.append("very_short")
    elif duration < 2.0:
        score += 0.05

    if rms_energy < 0.001:
        score += 0.2
        flags.append("extremely_low_energy")
    elif rms_energy < 0.01:
        score += 0.1
        flags.append("low_energy")

    if snr_proxy < 0.2:
        score += 0.15
        flags.append("very_low_snr")
    elif snr_proxy < 0.4:
        score += 0.05
        flags.append("low_snr")

    return min(score, 1.0), flags
