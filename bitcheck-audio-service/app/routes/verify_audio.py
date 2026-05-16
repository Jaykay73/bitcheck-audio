import time
import uuid
import logging

from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Request

from app.services.file_validator import validate_upload
from app.schemas.audio_verification import AudioVerifyResponse, FileValidationInfo, InputInfo

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/verify/audio", response_model=AudioVerifyResponse)
async def verify_audio(
    request: Request,
    file: UploadFile = File(...),
    max_duration_seconds: int = Form(30),
    strict_duration_limit: bool = Form(False),
    return_features: bool = Form(False),
    run_quality_analysis: bool = Form(True),
):
    verification_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    if not file.filename:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        raise HTTPException(
            status_code=400,
            detail={
                "detail": "No file provided.",
                "error_type": "invalid_upload",
                "verification_id": verification_id,
            },
        )

    content = await file.read()

    if not content:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        raise HTTPException(
            status_code=400,
            detail={
                "detail": "Uploaded file is empty.",
                "error_type": "invalid_upload",
                "verification_id": verification_id,
            },
        )

    result = validate_upload(content, file.filename)

    if not result.valid:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        status_code = 413 if result.error == "file_too_large" else 400
        raise HTTPException(
            status_code=status_code,
            detail={
                "detail": result.warnings[0] if result.warnings else "Invalid file.",
                "error_type": result.error,
                "verification_id": verification_id,
            },
        )

    elapsed_ms = int((time.perf_counter() - start_time) * 1000)

    return AudioVerifyResponse(
        verification_id=verification_id,
        file_type="video" if result.is_video else "audio",
        status="completed",
        processing_time_ms=elapsed_ms,
        input=InputInfo(
            filename=result.filename,
            sha256=result.sha256,
            extension=result.extension,
            mime_type=result.mime_type,
            file_size_bytes=result.file_size_bytes,
        ),
        file_validation=FileValidationInfo(
            valid=result.valid,
            warnings=result.warnings,
        ),
        warnings=result.warnings,
    )
