import time
import uuid
import logging
from dataclasses import dataclass, field

from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Request

from app.config import MAX_AUDIO_DURATION_SECONDS
from app.services.file_validator import validate_upload
from app.services.audio_metadata_analyzer import analyze_audio_metadata
from app.services.audio_preprocessor import preprocess_audio
from app.services.audio_quality_analyzer import analyze_audio_quality, AudioQualityResult
from app.services.audio_feature_extractor import extract_features, AudioFeatureResult
from app.services.audio_model_loader import load_model
from app.services.audio_analyzer import analyze_audio, AudioAnalysisResult
from app.services.trust_scorer import compute_trust, TrustResult
from app.services.report_builder import build_report

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/verify/audio")
async def verify_audio(
    request: Request,
    file: UploadFile = File(...),
    max_duration_seconds: int = Form(MAX_AUDIO_DURATION_SECONDS),
    strict_duration_limit: bool = Form(False),
    return_features: bool = Form(False),
    run_quality_analysis: bool = Form(True),
):
    verification_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    # --- Validate upload ---
    if not file.filename:
        raise _error(400, "invalid_upload", "No file provided.", verification_id)

    content = await file.read()
    if not content:
        raise _error(400, "invalid_upload", "Uploaded file is empty.", verification_id)

    fv = validate_upload(content, file.filename)
    if not fv.valid:
        status_code = 413 if fv.error == "file_too_large" else 400
        detail = fv.warnings[0] if fv.warnings else "Invalid file."
        raise _error(status_code, fv.error, detail, verification_id)

    file_type = "video" if fv.is_video else "audio"

    # --- Metadata ---
    meta = analyze_audio_metadata(
        fv.saved_path,
        is_video=fv.is_video,
        max_duration=max_duration_seconds,
        strict_duration=strict_duration_limit,
    )
    if meta.error == "audio_too_long":
        elapsed = int((time.perf_counter() - start_time) * 1000)
        raise HTTPException(
            status_code=400,
            detail={
                "detail": meta.warnings[0],
                "error_type": "audio_too_long",
                "verification_id": verification_id,
                "processing_time_ms": elapsed,
            },
        )

    # --- Preprocessing ---
    pp = preprocess_audio(
        fv.saved_path,
        max_duration=meta.effective_duration_seconds or max_duration_seconds,
        is_video=fv.is_video,
    )
    if pp.status == "failed" and not pp.normalized_audio_path:
        elapsed = int((time.perf_counter() - start_time) * 1000)
        raise HTTPException(
            status_code=422,
            detail={
                "detail": pp.error or "Audio preprocessing failed.",
                "error_type": "preprocessing_failed",
                "verification_id": verification_id,
                "processing_time_ms": elapsed,
            },
        )

    normalized_path = pp.normalized_audio_path or fv.saved_path

    # --- Quality analysis ---
    if run_quality_analysis and normalized_path:
        try:
            import librosa
            import numpy as np
            y_q, sr_q = librosa.load(normalized_path, sr=22050, mono=True)
            quality = analyze_audio_quality(y_q, sr_q)
        except Exception as e:
            logger.warning("Quality analysis failed: %s", e)
            quality = AudioQualityResult(
                checked=True,
                warnings=[f"Quality analysis failed: {e}"],
            )
    else:
        quality = AudioQualityResult(checked=False)

    # --- Feature extraction ---
    if normalized_path:
        features = extract_features(normalized_path, return_features=return_features)
    else:
        features = AudioFeatureResult(
            checked=True,
            features_found=False,
            error="No audio available for feature extraction.",
        )

    # --- Model loading ---
    model_result = load_model()

    # --- Model inference ---
    if model_result.model_found and features.features_found:
        try:
            from app.services.audio_feature_extractor import features_to_dataframe
            import pandas as pd
            if features.features:
                df = pd.DataFrame([features.features], columns=features.feature_names)
            elif normalized_path:
                feats_full = extract_features(normalized_path, return_features=True)
                if feats_full.features:
                    df = pd.DataFrame([feats_full.features], columns=features.feature_names)
                else:
                    df = pd.DataFrame(columns=features.feature_names)
            else:
                df = pd.DataFrame(columns=features.feature_names)

            model = model_result._model_cache if hasattr(model_result, '_model_cache') else None
            from app.services.audio_model_loader import get_cached_model
            model = get_cached_model()
            if model is not None and df.shape[1] == 26:
                analysis = analyze_audio(
                    model,
                    df,
                    feature_names=features.feature_names,
                    feature_importances=model_result.feature_importances,
                )
            else:
                analysis = AudioAnalysisResult(
                    model_found=True,
                    warnings=["Could not run inference: feature/model mismatch."],
                )
        except Exception as e:
            logger.warning("Model inference failed: %s", e)
            analysis = AudioAnalysisResult(
                model_found=model_result.model_found,
                warnings=[f"Inference error: {e}"],
            )
    else:
        analysis = AudioAnalysisResult(
            model_found=model_result.model_found,
            warnings=model_result.warnings if not model_result.model_found else [],
        )

    # --- Trust scoring ---
    trust = compute_trust(
        model_risk=analysis.risk_score,
        quality_risk=quality.quality_risk_score if quality.checked else None,
        metadata_risk=meta.metadata_risk_score,
        fake_probability=analysis.fake_probability,
        model_found=model_result.model_found,
        is_mostly_silent="mostly_silent" in quality.flags,
        is_very_short=meta.duration_seconds < 1.0,
        quality_flags=quality.flags,
        metadata_flags=meta.flags,
        duration_seconds=meta.effective_duration_seconds,
        warnings_count=len(fv.warnings + meta.warnings + pp.warnings),
    )

    # --- Build report ---
    elapsed = int((time.perf_counter() - start_time) * 1000)

    report = build_report(
        verification_id=verification_id,
        processing_time_ms=elapsed,
        file_type=file_type,
        file_validation=fv,
        audio_metadata=meta,
        audio_preprocessing=pp,
        audio_quality=quality,
        feature_extraction=features,
        model_analysis=analysis,
        trust=trust,
        return_features=return_features,
    )

    return report


def _error(status_code: int, error_type: str, detail: str, verification_id: str):
    return HTTPException(
        status_code=status_code,
        detail={
            "detail": detail,
            "error_type": error_type,
            "verification_id": verification_id,
        },
    )
