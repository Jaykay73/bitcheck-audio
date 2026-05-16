from pydantic import BaseModel
from typing import Optional


class InputInfo(BaseModel):
    filename: str
    sha256: str
    extension: str
    mime_type: str
    file_size_bytes: int


class FileValidationInfo(BaseModel):
    valid: bool
    warnings: list = []


class AudioVerifyResponse(BaseModel):
    verification_id: str
    service: str = "BitCheck"
    file_type: str = "audio"
    status: str
    processing_time_ms: Optional[int] = None
    input: InputInfo
    file_validation: FileValidationInfo
    warnings: list = []


class ErrorResponse(BaseModel):
    detail: str
    error_type: str
    verification_id: Optional[str] = None
