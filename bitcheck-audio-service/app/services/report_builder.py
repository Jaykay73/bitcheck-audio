import logging
from typing import Optional

from app.config import TARGET_SAMPLE_RATE, MAX_AUDIO_DURATION_SECONDS

logger = logging.getLogger(__name__)

LIMITATIONS = [
    "BitCheck audio verification is probabilistic, not absolute proof.",
    "The Random Forest model depends on matching the exact 26-feature extraction pipeline used during training.",
    "Noisy, compressed, very short, or silent audio can reduce reliability.",
    "The model was trained on a specific dataset and may not generalize to all AI voice generators.",
    "Audio from social media apps may be compressed and harder to analyze.",
    "High-stakes decisions should involve human review.",
]

RECOMMENDED_ACTIONS = [
    "Request original uncompressed audio where possible.",
    "Compare against a known trusted recording if available.",
    "Use manual review for high-risk results.",
    "Avoid relying on audio alone for high-stakes verification.",
    "Combine with image, video, document, or identity verification where possible.",
]


def build_report(
    verification_id: str,
    processing_time_ms: int,
    file_type: str,
    file_validation,
    audio_metadata,
    audio_preprocessing,
    audio_quality,
    feature_extraction,
    model_analysis,
    trust,
    return_features: bool = False,
) -> dict:
    """Assemble the full BitCheck audio verification report."""
    all_warnings = _deduplicate(
        file_validation.warnings
        + audio_metadata.warnings
        + audio_preprocessing.warnings
        + audio_quality.warnings
        + feature_extraction.warnings
        + model_analysis.warnings
    )

    all_flags = _deduplicate(
        audio_metadata.flags
        + audio_quality.flags
        + trust.flags
    )

    # Determine overall status
    status = _determine_status(
        file_validation=file_validation,
        audio_metadata=audio_metadata,
        audio_preprocessing=audio_preprocessing,
        model_analysis=model_analysis,
    )

    return {
        "verification_id": verification_id,
        "service": "BitCheck",
        "file_type": file_type,
        "status": status,
        "processing_time_ms": processing_time_ms,
        "input": {
            "filename": file_validation.filename,
            "sha256": file_validation.sha256,
            "extension": file_validation.extension,
            "mime_type": file_validation.mime_type,
            "file_size_bytes": file_validation.file_size_bytes,
        },
        "file_validation": {
            "valid": file_validation.valid,
            "warnings": file_validation.warnings,
        },
        "audio_metadata": {
            "checked": audio_metadata.checked,
            "duration_seconds": audio_metadata.duration_seconds,
            "sample_rate": audio_metadata.sample_rate,
            "channels": audio_metadata.channels,
            "codec": audio_metadata.codec,
            "bitrate": audio_metadata.bitrate,
            "format": audio_metadata.format,
            "metadata_risk_score": audio_metadata.metadata_risk_score,
            "flags": audio_metadata.flags,
            "warnings": audio_metadata.warnings,
        },
        "audio_preprocessing": {
            "checked": audio_preprocessing.checked,
            "status": audio_preprocessing.status,
            "target_sample_rate": TARGET_SAMPLE_RATE,
            "mono": True,
            "duration_used_seconds": audio_preprocessing.duration_used_seconds,
            "normalized_audio_path": audio_preprocessing.normalized_audio_path,
            "warnings": audio_preprocessing.warnings,
        },
        "audio_quality": {
            "checked": audio_quality.checked,
            "rms_energy": audio_quality.rms_energy,
            "silence_ratio": audio_quality.silence_ratio,
            "clipping_ratio": audio_quality.clipping_ratio,
            "snr_proxy": audio_quality.snr_proxy,
            "quality_risk_score": audio_quality.quality_risk_score,
            "flags": audio_quality.flags,
            "warnings": audio_quality.warnings,
        },
        "feature_extraction": {
            "checked": feature_extraction.checked,
            "features_found": feature_extraction.features_found,
            "feature_count": feature_extraction.feature_count,
            "feature_names": feature_extraction.feature_names,
            "features": feature_extraction.features if return_features else None,
            "warnings": feature_extraction.warnings,
        },
        "model_analysis": {
            "checked": model_analysis.checked,
            "model_found": model_analysis.model_found,
            "model_type": model_analysis.model_type,
            "class_mapping": model_analysis.class_mapping,
            "predicted_label": model_analysis.predicted_label,
            "fake_probability": model_analysis.fake_probability,
            "real_probability": model_analysis.real_probability,
            "risk_score": model_analysis.risk_score,
            "feature_importance_top": model_analysis.feature_importance_top,
            "warnings": model_analysis.warnings,
        },
        "trust": {
            "trust_score": trust.trust_score,
            "risk_score": trust.risk_score,
            "risk_level": trust.risk_level,
            "decision": trust.decision,
            "summary": trust.summary,
        },
        "risk_flags": all_flags,
        "recommended_actions": RECOMMENDED_ACTIONS,
        "limitations": LIMITATIONS,
        "warnings": all_warnings,
    }


def _deduplicate(items: list) -> list:
    """Preserve order while removing duplicates."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _determine_status(
    file_validation,
    audio_metadata,
    audio_preprocessing,
    model_analysis,
) -> str:
    """Determine the overall verification status."""
    if not file_validation.valid:
        return "failed"

    if audio_metadata.error == "audio_too_long":
        return "failed"

    if audio_preprocessing.status == "failed":
        return "failed"

    if not audio_metadata.audio_stream_found:
        return "completed_with_warnings"

    all_warnings = (
        file_validation.warnings
        + audio_metadata.warnings
        + audio_preprocessing.warnings
        + model_analysis.warnings
    )

    if not model_analysis.model_found:
        return "completed_with_warnings"

    if all_warnings:
        return "completed_with_warnings"

    return "completed"
