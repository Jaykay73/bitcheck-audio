import logging
import mimetypes
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from app.config import (
    SUPPORTED_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
    UPLOAD_DIR,
)
from app.utils.file_utils import (
    sanitize_filename,
    generate_safe_stem,
    compute_sha256,
    get_extension,
)

logger = logging.getLogger(__name__)


@dataclass
class FileValidationResult:
    valid: bool
    filename: str = ""
    sha256: str = ""
    extension: str = ""
    mime_type: str = ""
    file_size_bytes: int = 0
    saved_path: Optional[str] = None
    is_video: bool = False
    error: str = ""
    warnings: list = field(default_factory=list)


def validate_upload(file_content: bytes, original_filename: str) -> FileValidationResult:
    """Validate an uploaded file's extension, size, and produce a safe saved file."""
    warnings: list = []
    safe_name = sanitize_filename(original_filename)
    ext = get_extension(safe_name)

    if not ext:
        return FileValidationResult(
            valid=False,
            filename=safe_name,
            extension="",
            error="unsupported_file_type",
            warnings=["File has no extension."],
        )

    if ext not in SUPPORTED_EXTENSIONS:
        return FileValidationResult(
            valid=False,
            filename=safe_name,
            extension=ext,
            error="unsupported_file_type",
            warnings=[f"Extension {ext} is not supported."],
        )

    file_size = len(file_content)

    if file_size > MAX_UPLOAD_SIZE_BYTES:
        return FileValidationResult(
            valid=False,
            filename=safe_name,
            extension=ext,
            file_size_bytes=file_size,
            error="file_too_large",
            warnings=[
                f"File size {file_size} bytes exceeds max {MAX_UPLOAD_SIZE_BYTES} bytes."
            ],
        )

    mime_type, _ = mimetypes.guess_type(safe_name)
    if mime_type is None:
        mime_type = "application/octet-stream"

    is_video = ext in SUPPORTED_VIDEO_EXTENSIONS
    if is_video:
        warnings.append(
            f"File extension {ext} indicates a video. Audio will be extracted for verification."
        )

    stem = generate_safe_stem()
    saved_name = f"{stem}{ext}"
    saved_path = UPLOAD_DIR / saved_name
    saved_path.write_bytes(file_content)

    sha256_hash = compute_sha256(saved_path)

    logger.info(
        "File validated: name=%s ext=%s size=%d sha256=%s video=%s",
        saved_name, ext, file_size, sha256_hash, is_video,
    )

    return FileValidationResult(
        valid=True,
        filename=safe_name,
        sha256=sha256_hash,
        extension=ext,
        mime_type=mime_type,
        file_size_bytes=file_size,
        saved_path=str(saved_path),
        is_video=is_video,
        warnings=warnings,
    )
